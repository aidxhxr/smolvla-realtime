"""Asynchronous chunk execution for a fixed-rate control loop.

The control loop never waits for the policy. Every ``replan`` ticks it hands the newest observation
to an inference thread and keeps commanding the current chunk; when the new chunk arrives it takes
over at the index that matches the current tick (the actions it computed for ticks that have already
passed are skipped). With guidance, the request carries the unexecuted remainder of the current
chunk and the expected delay in ticks, so the new chunk is steered to continue it (RTC).

``ChunkScheduler`` holds the timing logic and has no I/O, so it is unit-tested on CPU.
``ControlLoop`` runs it against anything with ``get_observation`` / ``send_action`` and a list of
motor names: the SO-101 follower, or ``ReplayRobot`` for dry runs on recorded frames.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Chunk:
    raw: torch.Tensor  # (T, D) commands in robot units, CPU
    norm: torch.Tensor  # (T, D) the same in the model's normalized units, CPU
    request_tick: int
    latency_s: float


class ChunkScheduler:
    """Which command to send at each tick, and when to ask for the next chunk."""

    def __init__(self, chunk_len: int, replan: int):
        if not 1 <= replan <= chunk_len:
            raise ValueError("replan must be between 1 and the chunk length")
        self.chunk_len = chunk_len
        self.replan = replan
        self.active: Chunk | None = None
        self.in_flight: int | None = None  # request tick of the outstanding request
        self.next_request = 0
        self.switches: list[int] = []
        self.underruns = 0  # ticks with no command left in the active chunk
        self.last_command: torch.Tensor | None = None

    def request_due(self, tick: int) -> bool:
        return self.in_flight is None and tick >= self.next_request

    def on_request(self, tick: int) -> None:
        self.in_flight = tick
        self.next_request = tick + self.replan

    def on_result(self, chunk: Chunk, tick: int) -> None:
        if self.in_flight == chunk.request_tick:
            self.in_flight = None
        if tick - chunk.request_tick >= self.chunk_len:
            return  # arrived too late to contain any action for now or later
        if self.active is not None:
            self.switches.append(tick)
        self.active = chunk

    def command(self, tick: int) -> torch.Tensor | None:
        """The action for this tick; None before the first chunk. Past the end of the active chunk the
        last command is held and counted as an underrun."""
        if self.active is None:
            return None
        i = tick - self.active.request_tick
        if i >= self.chunk_len:
            self.underruns += 1
            return self.last_command
        self.last_command = self.active.raw[i]
        return self.last_command

    def leftover(self, tick: int) -> torch.Tensor | None:
        """Normalized actions of the active chunk from this tick on (the RTC guidance target)."""
        if self.active is None:
            return None
        i = tick - self.active.request_tick
        return self.active.norm[i:] if i < self.chunk_len else None


@dataclass
class Request:
    images: torch.Tensor
    state: torch.Tensor
    tick: int
    prev: torch.Tensor | None
    delay: int


class InferenceWorker(threading.Thread):
    """Runs the engine on requests from the control loop, one at a time, on its own thread."""

    def __init__(self, engine, guided: bool):
        super().__init__(daemon=True)
        self.engine = engine
        self.guided = guided
        self.requests: queue.Queue[Request | None] = queue.Queue(maxsize=1)
        self.results: queue.Queue[Chunk] = queue.Queue()
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            while (req := self.requests.get()) is not None:
                t0 = time.perf_counter()
                kwargs = {"prev": req.prev, "delay": req.delay} if self.guided else {}
                raw = self.engine(req.images, req.state, **kwargs).float().cpu().clone()
                norm = self.engine.normalize_actions(raw).cpu()
                self.results.put(Chunk(raw, norm, req.tick, time.perf_counter() - t0))
        except BaseException as exc:  # surfaced to the control loop, which stops the robot
            self.error = exc

    def stop(self) -> None:
        self.requests.put(None)


@dataclass
class LoopLog:
    period_s: float
    tick_start: list[float] = field(default_factory=list)  # perf_counter at the start of each tick
    work_s: list[float] = field(default_factory=list)  # time spent inside each tick
    commands: list[list[float]] = field(default_factory=list)
    states: list[list[float]] = field(default_factory=list)
    latencies_s: list[float] = field(default_factory=list)
    delays: list[int] = field(default_factory=list)

    def summary(self) -> dict:
        n = len(self.tick_start)
        gaps = np.diff(self.tick_start) if n > 1 else np.zeros(0)
        lat = np.array(self.latencies_s) * 1e3
        return {
            "ticks": n,
            "achieved_hz": round(float((n - 1) / (self.tick_start[-1] - self.tick_start[0])), 2) if n > 1 else None,
            "late_ticks": int((np.array(self.work_s) > self.period_s).sum()),
            "max_tick_gap_ms": round(float(gaps.max() * 1e3), 2) if gaps.size else None,
            "p99_tick_gap_ms": round(float(np.percentile(gaps, 99) * 1e3), 2) if gaps.size else None,
            "chunks": len(self.latencies_s),
            "inference_p50_ms": round(float(np.percentile(lat, 50)), 2) if lat.size else None,
            "inference_max_ms": round(float(lat.max()), 2) if lat.size else None,
            "mean_delay_ticks": round(float(np.mean(self.delays)), 2) if self.delays else None,
        }


def observation_to_tensors(obs: dict, camera_names: list[str], motor_names: list[str]):
    """lerobot robot observation (HWC uint8 frames, ``<motor>.pos`` floats) -> engine inputs."""
    images = torch.stack([torch.from_numpy(np.ascontiguousarray(obs[c])).permute(2, 0, 1) for c in camera_names])
    state = torch.tensor([float(obs[m]) for m in motor_names], dtype=torch.float32)
    return images, state


class ControlLoop:
    """Fixed-rate loop: observe, hand off a request when one is due, command the scheduled action."""

    def __init__(self, robot, engine, camera_names: list[str], replan: int, fps: float, guided: bool):
        self.robot = robot
        self.engine = engine
        self.camera_names = camera_names
        self.motor_names = list(robot.action_features)
        self.period = 1.0 / fps
        self.guided = guided
        self.replan = replan
        self.scheduler = ChunkScheduler(engine.chunk, replan)
        self.recent_latency: deque[float] = deque(maxlen=20)

    def reset(self) -> None:
        self.scheduler = ChunkScheduler(self.engine.chunk, self.replan)

    def expected_delay(self) -> int:
        """Ticks until a chunk requested now is in use: the slow end of recent latencies, rounded up."""
        if not self.recent_latency:
            return 1
        slow = sorted(self.recent_latency)[int(0.9 * (len(self.recent_latency) - 1))]
        return max(1, math.ceil(slow / self.period))

    def warmup(self, n: int = 5) -> None:
        images, state = observation_to_tensors(self.robot.get_observation(), self.camera_names, self.motor_names)
        for _ in range(n):
            t0 = time.perf_counter()
            self.engine(images, state).cpu()
            self.recent_latency.append(time.perf_counter() - t0)

    def run(self, seconds: float, stop: threading.Event | None = None) -> LoopLog:
        self.reset()
        self.log = log = LoopLog(self.period)  # kept on self so an interrupted run still leaves its log
        worker = InferenceWorker(self.engine, self.guided)
        worker.start()
        next_t = time.perf_counter()
        try:
            for tick in range(int(round(seconds / self.period))):
                if stop is not None and stop.is_set():
                    break
                start = time.perf_counter()
                log.tick_start.append(start)
                obs = self.robot.get_observation()
                images, state = observation_to_tensors(obs, self.camera_names, self.motor_names)
                while not worker.results.empty():
                    chunk = worker.results.get_nowait()
                    self.recent_latency.append(chunk.latency_s)
                    log.latencies_s.append(chunk.latency_s)
                    self.scheduler.on_result(chunk, tick)
                if worker.error is not None:
                    raise RuntimeError("inference thread failed") from worker.error
                if self.scheduler.request_due(tick):
                    delay = self.expected_delay()
                    prev = self.scheduler.leftover(tick) if self.guided else None
                    worker.requests.put(Request(images, state, tick, prev, delay))
                    self.scheduler.on_request(tick)
                    log.delays.append(delay)
                cmd = self.scheduler.command(tick)
                if cmd is not None:
                    self.robot.send_action({m: float(cmd[i]) for i, m in enumerate(self.motor_names)})
                    log.commands.append(cmd.tolist())
                else:
                    log.commands.append([math.nan] * len(self.motor_names))
                log.states.append(state.tolist())
                log.work_s.append(time.perf_counter() - start)
                next_t += self.period
                sleep = next_t - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_t = time.perf_counter()  # fell behind: do not try to catch up with a burst
        finally:
            worker.stop()
            worker.join(timeout=5)
        return log


class InlineLoop:
    """Fixed-rate loop that calls the policy on the control thread: a slow call delays its tick.

    ``act(images, state, tick)`` returns ``(command, computed)``, where ``computed`` says whether this
    tick ran the network (so its time is logged as an inference latency)."""

    def __init__(self, robot, act, camera_names: list[str], fps: float):
        self.robot = robot
        self.act = act
        self.camera_names = camera_names
        self.motor_names = list(robot.action_features)
        self.period = 1.0 / fps

    def reset(self) -> None:
        self.act.reset()

    def warmup(self, n: int = 5) -> None:
        images, state = observation_to_tensors(self.robot.get_observation(), self.camera_names, self.motor_names)
        for _ in range(n):
            self.act.reset()
            self.act(images, state, 0)
        self.act.reset()

    def run(self, seconds: float, stop: threading.Event | None = None) -> LoopLog:
        self.reset()
        self.log = log = LoopLog(self.period)
        next_t = time.perf_counter()
        for tick in range(int(round(seconds / self.period))):
            if stop is not None and stop.is_set():
                break
            start = time.perf_counter()
            log.tick_start.append(start)
            images, state = observation_to_tensors(self.robot.get_observation(), self.camera_names, self.motor_names)
            t0 = time.perf_counter()
            cmd, computed = self.act(images, state, tick)
            if computed:
                log.latencies_s.append(time.perf_counter() - t0)
            self.robot.send_action({m: float(cmd[i]) for i, m in enumerate(self.motor_names)})
            log.commands.append(cmd.tolist())
            log.states.append(state.tolist())
            log.work_s.append(time.perf_counter() - start)
            next_t += self.period
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()
        return log


class ReplayRobot:
    """Stands in for the follower in dry runs: serves one recorded episode's frames and joint state at
    the loop's pace (one frame per ``get_observation``), and records the commands it is sent."""

    def __init__(
        self, frames: list[tuple[torch.Tensor, torch.Tensor]], camera_names: list[str], motor_names: list[str]
    ):
        self.frames = frames
        self.camera_names = camera_names
        self.action_features = {m: float for m in motor_names}
        self.i = 0
        self.sent: list[dict] = []

    def get_observation(self) -> dict:
        images, state = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        obs = {c: images[k].permute(1, 2, 0).numpy() for k, c in enumerate(self.camera_names)}
        obs |= {m: float(state[j]) for j, m in enumerate(self.action_features)}
        return obs

    def send_action(self, action: dict) -> dict:
        self.sent.append(action)
        return action

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass
