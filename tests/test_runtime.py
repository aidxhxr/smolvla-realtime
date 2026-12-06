import numpy as np
import pytest
import torch

from smolvla_rt.runtime import Chunk, ChunkScheduler, ControlLoop, InlineLoop, ReplayRobot, observation_to_tensors

T = 50


def chunk(request_tick, value=None):
    raw = (request_tick + torch.arange(T, dtype=torch.float32))[:, None] if value is None else torch.full((T, 1), value)
    return Chunk(raw=raw, norm=raw / 10, request_tick=request_tick, latency_s=0.01)


def test_requests_are_spaced_by_replan_and_never_overlap():
    s = ChunkScheduler(T, replan=10)
    assert s.request_due(0)
    s.on_request(0)
    assert not s.request_due(5) and not s.request_due(10)  # still in flight
    s.on_result(chunk(0), tick=2)
    assert not s.request_due(9) and s.request_due(10)


def test_command_index_matches_the_current_tick_not_the_arrival_tick():
    s = ChunkScheduler(T, replan=10)
    assert s.command(0) is None
    s.on_request(0)
    s.on_result(chunk(0), tick=3)
    assert s.command(3).item() == 3  # actions 0-2 were for ticks that already passed
    s.on_request(10)
    s.on_result(chunk(10, value=99.0), tick=14)
    assert s.switches == [14] and s.command(14).item() == 99.0


def test_leftover_is_the_unexecuted_normalized_remainder():
    s = ChunkScheduler(T, replan=10)
    s.on_request(0)
    s.on_result(chunk(0), tick=1)
    left = s.leftover(10)
    assert left.shape == (T - 10, 1) and left[0].item() == pytest.approx(1.0)


def test_running_off_the_end_holds_the_last_command_and_counts_underruns():
    s = ChunkScheduler(T, replan=10)
    s.on_request(0)
    s.on_result(chunk(0), tick=1)
    s.command(T - 1)
    assert s.command(T).item() == T - 1 and s.command(T + 1).item() == T - 1
    assert s.underruns == 2


def test_a_chunk_that_arrives_after_it_expired_is_dropped():
    s = ChunkScheduler(T, replan=10)
    s.on_request(0)
    s.on_result(chunk(0), tick=T)
    assert s.active is None and s.request_due(T)


class FakeEngine:
    chunk = T

    def __call__(self, images, state, prev=None, delay=0):
        return state[0] + torch.arange(T, dtype=torch.float32)[:, None].repeat(1, 2)

    def normalize_actions(self, raw):
        return raw


def test_control_loop_on_a_replay_robot_commands_every_tick_after_the_first_chunk():
    frames = [(torch.zeros(1, 3, 4, 4, dtype=torch.uint8), torch.tensor([float(t), 0.0])) for t in range(60)]
    robot = ReplayRobot(frames, ["cam"], ["a.pos", "b.pos"])
    loop = ControlLoop(robot, FakeEngine(), ["cam"], replan=5, fps=200, guided=False)
    log = loop.run(seconds=0.2)
    s = log.summary()
    assert s["ticks"] == 40 and s["chunks"] >= 7
    sent = np.array([[a["a.pos"], a["b.pos"]] for a in robot.sent])
    # every command continues the ramp the chunk started from its own request tick
    assert np.all(np.diff(sent[:, 1]) >= 0)


def test_observation_conversion_orders_cameras_and_motors():
    obs = {"side": np.full((4, 5, 3), 2, np.uint8), "up": np.ones((4, 5, 3), np.uint8), "b.pos": 2.0, "a.pos": 1.0}
    images, state = observation_to_tensors(obs, ["up", "side"], ["a.pos", "b.pos"])
    assert images.shape == (2, 3, 4, 5) and images[0].max() == 1 and images[1].max() == 2
    assert state.tolist() == [1.0, 2.0]


class EveryNth:
    def __init__(self, n):
        self.n, self.calls = n, 0

    def reset(self):
        self.calls = 0

    def __call__(self, images, state, tick):
        computed = tick % self.n == 0
        self.calls += computed
        return state.clone(), computed


def test_inline_loop_logs_a_latency_only_on_ticks_that_compute():
    frames = [(torch.zeros(1, 3, 4, 4, dtype=torch.uint8), torch.tensor([float(t)])) for t in range(30)]
    robot = ReplayRobot(frames, ["cam"], ["a.pos"])
    log = InlineLoop(robot, EveryNth(10), ["cam"], fps=500).run(seconds=0.04)
    assert log.summary()["ticks"] == 20 and len(log.latencies_s) == 2
    assert [a["a.pos"] for a in robot.sent] == [float(t) for t in range(20)]
