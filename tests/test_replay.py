import math

import pytest
import torch

from smolvla_rt.replay import run_async, run_sync, stream_metrics, tracking_rmse

T = 50


def consistent_policy(t, prev, delay):
    """A chunk that continues one global ramp: action i of a chunk requested at t is t + i."""
    return (t + torch.arange(T, dtype=torch.float32))[:, None]


def stale_policy(t, prev, delay):
    """Every chunk holds the value of its request tick: switching to it jumps."""
    return torch.full((T, 1), float(t))


def identity(x):
    return x


@pytest.mark.parametrize("delay", [0, 1, 4])
def test_naive_switch_is_seamless_for_a_consistent_policy(delay):
    cmds, switches = run_async(consistent_policy, 100, 10, delay, False, identity)
    assert torch.all(torch.isnan(cmds[:delay]))
    assert torch.equal(cmds[delay:, 0], torch.arange(delay, 100, dtype=torch.float32))
    assert switches == list(range(10 + delay, 100, 10))
    m = stream_metrics(cmds, switches, torch.ones(1))
    assert m["switch_step"] == pytest.approx(1.0) and m["other_step"] == pytest.approx(1.0)
    assert m["rms_jerk"] == pytest.approx(0.0)


def test_switches_land_delay_ticks_after_each_request_and_skip_stale_actions():
    cmds, switches = run_async(stale_policy, 40, 10, 3, False, identity)
    assert switches == [13, 23, 33]
    # the chunk requested at tick 10 takes over at 13 and holds value 10
    assert cmds[12, 0] == 0 and cmds[13, 0] == 10
    m = stream_metrics(cmds, switches, torch.ones(1))
    assert m["switch_step"] == pytest.approx(10.0) and m["other_step"] == pytest.approx(0.0)


def test_guided_strategy_passes_the_active_chunks_remainder():
    seen = []

    def policy(t, prev, delay):
        seen.append((t, None if prev is None else prev[:, 0].tolist()))
        return consistent_policy(t, prev, delay)

    run_async(policy, 21, 10, 2, True, identity)
    assert seen[0] == (0, None)
    t, prev = seen[1]
    assert t == 10 and prev[:3] == [10.0, 11.0, 12.0] and len(prev) == T - 10


def test_guidance_steers_toward_the_chunk_that_arrives_as_the_request_goes_out():
    seen = []

    def policy(t, prev, delay):
        seen.append(None if prev is None else float(prev[0, 0]))
        return stale_policy(t, prev, delay)

    run_async(policy, 40, 10, 10, True, identity)
    assert seen == [None, 0.0, 10.0, 20.0]  # the remainder of the chunk requested 10 ticks earlier


def test_invalid_schedules_are_rejected():
    with pytest.raises(ValueError):
        run_async(consistent_policy, 30, 2, 4, False, identity)
    with pytest.raises(ValueError):
        run_async(consistent_policy, 100, 48, 4, False, identity)


def test_sync_pauses_and_covers_the_episode_once():
    out = run_sync(consistent_policy, 35, 10, 4)
    # 4 calls, 3 pauses of 4 ticks each, 35 moving ticks
    assert len(out["wall"]) == 35 + 3 * 4
    assert out["paused_fraction"] == pytest.approx(12 / 47)
    assert torch.equal(out["executed"][:, 0], torch.arange(35, dtype=torch.float32))
    assert out["switches"] == [14, 28, 42]


def test_tracking_ignores_ticks_without_a_command():
    cmds = torch.tensor([[math.nan], [1.0], [3.0]])
    target = torch.tensor([[5.0], [1.0], [1.0]])
    assert tracking_rmse(cmds, target, torch.ones(1)) == pytest.approx(math.sqrt(2.0))
