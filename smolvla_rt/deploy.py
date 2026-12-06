"""Run the policy on the SO-101 (trials with success logging), or dry-run the control loop on recorded frames.

Strategies, all at the camera rate:

  lerobot     lerobot's ``select_action`` called inline, as so-101's ``deploy`` does: a full chunk is
              computed whenever the 50-action queue runs dry, and the loop stalls for it
  sync        the engine called inline every ``--replan`` ticks
  async       the engine on its own thread; new chunks switch in when ready (naive)
  rtc         as async, with Jacobian-free RTC guidance (compiled)
  rtc-vjp     as async, with RTC guidance backpropagated through the expert

Trials append one JSON line each to ``--trials-path`` and save the per-tick commands, joint states and
timings under ``results/robot_logs/``; ``--summarize`` turns the trials file into success rates with
95% Wilson intervals per strategy. ``--dry-run-episode`` replaces the arm and cameras with a recorded
held-out episode and writes loop timing for every strategy to ``results/dryrun_<gpu>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from smolvla_rt.engine import EngineConfig
from smolvla_rt.load import DEFAULT_REPO, build_engine, frame, load_policy, open_dataset
from smolvla_rt.runtime import ControlLoop, InlineLoop, ReplayRobot
from smolvla_rt.sysinfo import environment, gpu_slug

STRATEGIES = ["lerobot", "sync", "async", "rtc", "rtc-vjp"]


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials == 0:
        return (0.0, 0.0)
    p = successes / trials
    denom = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(trials_path: str | Path) -> dict:
    rows = [json.loads(line) for line in Path(trials_path).read_text().splitlines() if line.strip()]
    out = {}
    for strategy in sorted({r["strategy"] for r in rows}):
        sel = [r for r in rows if r["strategy"] == strategy]
        k = sum(r["success"] for r in sel)
        done = [r["duration_s"] for r in sel if r["success"]]
        out[strategy] = {
            "trials": len(sel),
            "successes": k,
            "success_rate": round(k / len(sel), 3),
            "wilson95": [round(x, 3) for x in wilson_interval(k, len(sel))],
            "mean_success_duration_s": round(sum(done) / len(done), 2) if done else None,
            "late_ticks_per_trial": round(sum(r["loop"]["late_ticks"] for r in sel) / len(sel), 2),
            "max_tick_gap_ms": max(r["loop"]["max_tick_gap_ms"] or 0 for r in sel),
        }
    return out


class LerobotInline:
    """so-101's deploy path: lerobot preprocessor -> select_action -> postprocessor, once per tick."""

    def __init__(self, policy, pre, post, task: str, camera_names: list[str]):
        self.policy, self.pre, self.post, self.task, self.cams = policy, pre, post, task, camera_names

    def reset(self) -> None:
        self.policy.reset()

    def __call__(self, images: torch.Tensor, state: torch.Tensor, tick: int) -> tuple[torch.Tensor, bool]:
        computes = len(self.policy._queues["action"]) == 0
        batch = {f"observation.images.{c}": images[k][None].float() / 255.0 for k, c in enumerate(self.cams)}
        batch["observation.state"] = state[None]
        batch["task"] = [self.task]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            action = self.post(self.policy.select_action(self.pre(batch)))
        return action[0].float().cpu(), computes


class EngineInline:
    """The engine called inline every ``replan`` ticks (stop-and-wait, but with a fast policy)."""

    def __init__(self, engine, replan: int):
        self.engine, self.replan = engine, replan
        self.chunk, self.start = None, 0

    def reset(self) -> None:
        self.chunk = None

    def __call__(self, images: torch.Tensor, state: torch.Tensor, tick: int) -> tuple[torch.Tensor, bool]:
        computes = self.chunk is None or tick - self.start >= self.replan
        if computes:
            self.chunk, self.start = self.engine(images, state).float().cpu().clone(), tick
        return self.chunk[tick - self.start], computes


def check_cameras(policy, camera_names: list[str]) -> None:
    expected = [k.removeprefix("observation.images.") for k in policy.config.image_features]
    if sorted(expected) != sorted(camera_names):
        raise SystemExit(f"the checkpoint expects cameras {expected}; got {camera_names}. Name them with --camera")


def make_loop(strategy: str, robot, policy, pre, post, task, cams, replan, steps, fps):
    if strategy == "lerobot":
        return InlineLoop(robot, LerobotInline(policy, pre, post, task, cams), cams, fps)
    guidance = {"rtc": "identity", "rtc-vjp": "vjp"}.get(strategy)
    cfg = EngineConfig(num_steps=steps, guidance=guidance, compile=guidance != "vjp")
    engine = build_engine(policy, pre, post, task, cfg)
    if strategy == "sync":
        return InlineLoop(robot, EngineInline(engine, replan), cams, fps)
    return ControlLoop(robot, engine, cams, replan, fps, guided=guidance is not None)


def dry_run(checkpoint, repo_id, episode, strategies, replan, steps, fps, seconds, out: Path) -> dict:
    policy, pre, post = load_policy(checkpoint)
    ds = open_dataset(repo_id, [episode], policy)
    cams = [k.removeprefix("observation.images.") for k in policy.config.image_features]
    motors = [f"{n}" for n in ds.meta.features["action"]["names"]]
    frames = [frame(ds[i], list(policy.config.image_features)) for i in range(len(ds))]
    task = ds[0]["task"]
    seconds = seconds or len(frames) / fps
    rows = []
    for strategy in strategies:
        robot = ReplayRobot(frames, cams, motors)
        loop = make_loop(strategy, robot, policy, pre, post, task, cams, replan, steps, fps)
        loop.warmup()
        robot.i = 0
        log = loop.run(seconds)
        row = {"strategy": strategy, "replan": None if strategy == "lerobot" else replan, "steps": steps}
        row |= log.summary()
        row["underruns"] = getattr(getattr(loop, "scheduler", None), "underruns", 0)
        row["tick_gaps_ms"] = [round(x * 1e3, 3) for x in np.diff(log.tick_start)]
        row["commands"] = log.commands
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("tick_gaps_ms", "commands")}), flush=True)
        del loop
        torch.cuda.empty_cache()
    res = {"checkpoint": checkpoint, "episode": episode, "fps": fps, "rows": rows, "env": environment()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    return res


def make_follower(port: str, robot_id: str, cameras: dict[str, str], width: int, height: int, fps: int, **kw):
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    def source(v: str):
        return int(v) if v.isdigit() else v

    cams = {
        n: OpenCVCameraConfig(index_or_path=source(v), width=width, height=height, fps=fps) for n, v in cameras.items()
    }
    return SO101Follower(SO101FollowerConfig(port=port, id=robot_id, cameras=cams, **kw))


def run_trials(args) -> dict:
    policy, pre, post = load_policy(args.checkpoint)
    cameras = dict(c.split("=", 1) for c in args.camera)
    check_cameras(policy, list(cameras))
    cams = [k.removeprefix("observation.images.") for k in policy.config.image_features]
    kw = {"use_degrees": args.use_degrees}
    if args.max_relative_target is not None:
        kw["max_relative_target"] = args.max_relative_target
    robot = make_follower(args.port, args.robot_id, cameras, args.width, args.height, args.fps, **kw)
    robot.connect()
    trials_path, logs_dir = Path(args.trials_path), Path(args.trials_path).parent / "robot_logs"
    trials_path.parent.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    try:
        loop = make_loop(args.strategy, robot, policy, pre, post, args.task, cams, args.replan, args.steps, args.fps)
        loop.warmup()
        for trial in range(args.trials):
            if hasattr(loop, "reset"):
                loop.reset()
            input(f"[{args.strategy}] trial {trial + 1}/{args.trials}: reset the scene, then press Enter")
            print("  running; Ctrl-C ends the trial early")
            t0 = time.perf_counter()
            try:
                loop.run(args.episode_time_s)
            except KeyboardInterrupt:
                pass
            log = loop.log
            duration = time.perf_counter() - t0
            verdict = input("success? [y/N] ").strip().lower() in {"y", "yes"}
            stamp = time.strftime("%Y%m%dT%H%M%S")
            log_path = logs_dir / f"{stamp}_{args.strategy}_{trial:02d}.json"
            log_path.write_text(
                json.dumps(
                    {
                        "commands": log.commands,
                        "states": log.states,
                        "tick_start": log.tick_start,
                        "latencies_s": log.latencies_s,
                    }
                )
            )
            row = {
                "trial": trial,
                "strategy": args.strategy,
                "success": verdict,
                "duration_s": round(duration, 2),
                "replan": args.replan,
                "steps": args.steps,
                "loop": log.summary(),
                "log": str(log_path),
                "checkpoint": args.checkpoint,
                "task": args.task,
                "gpu": gpu_slug(),
                "time": stamp,
            }
            with trials_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
    finally:
        robot.disconnect()
    return summarize(trials_path)


def build_parser(p: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = p or argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint")
    p.add_argument("--strategy", default="rtc", choices=STRATEGIES)
    p.add_argument("--replan", type=int, default=10, help="ticks between chunk requests (engine strategies)")
    p.add_argument("--steps", type=int, default=None, help="denoising steps (default: the checkpoint's)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--task", default="pink lego brick into the transparent box")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--episode-time-s", type=float, default=30.0)
    p.add_argument("--trials-path", default="results/robot_trials.jsonl")
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--robot-id", default="so101_follower")
    p.add_argument("--camera", action="append", default=[], help="NAME=INDEX_OR_PATH, once per camera")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument(
        "--use-degrees",
        type=lambda s: s.lower() in {"1", "true", "yes"},
        default=False,
        help="joint units the checkpoint was trained in (the public dataset uses the -100..100 range: false)",
    )
    p.add_argument("--max-relative-target", type=float, default=None, help="per-tick joint step limit (safety)")
    p.add_argument("--summarize", action="store_true", help="only summarize --trials-path")
    p.add_argument("--dry-run-episode", type=int, default=None, help="replay this dataset episode instead of the arm")
    p.add_argument("--dry-run-strategies", nargs="*", default=STRATEGIES, choices=STRATEGIES)
    p.add_argument("--dry-run-seconds", type=float, default=None)
    p.add_argument("--repo-id", default=DEFAULT_REPO)
    p.add_argument("--out", default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.summarize:
        print(json.dumps(summarize(args.trials_path), indent=2))
        return
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required")
    if args.dry_run_episode is not None:
        out = Path(args.out or f"results/dryrun_{gpu_slug()}.json")
        dry_run(
            args.checkpoint,
            args.repo_id,
            args.dry_run_episode,
            args.dry_run_strategies,
            args.replan,
            args.steps,
            args.fps,
            args.dry_run_seconds,
            out,
        )
        return
    print(json.dumps(run_trials(args), indent=2))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
