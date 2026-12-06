"""Batch-1 latency of one observation -> one action chunk, host to host.

Every row times the full path a control loop pays for: camera frames and joint state start on the
CPU, the unnormalized 50-action chunk ends on the CPU. The lerobot row is lerobot's own
preprocessor -> ``predict_action_chunk`` -> postprocessor under bf16 autocast (the configuration the
so-101 checkpoint was evaluated and deployed with). The engine rows add one change at a time.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from smolvla_rt.engine import EngineConfig
from smolvla_rt.load import (
    DEFAULT_REPO,
    HELD_OUT_EPISODES,
    build_engine,
    frame,
    load_policy,
    open_dataset,
    reference_batch,
)
from smolvla_rt.metrics import latency_summary
from smolvla_rt.sysinfo import environment, gpu_slug, gpu_snapshot

LADDER = [
    ("engine, eager attention", EngineConfig(attention="eager", cuda_graph=False)),
    ("+ SDPA attention", EngineConfig(attention="sdpa", cuda_graph=False)),
    ("+ CUDA graph", EngineConfig(attention="sdpa", cuda_graph=True)),
    ("+ torch.compile", EngineConfig(attention="sdpa", cuda_graph=True, compile=True)),
]
ABLATIONS = [
    ("full engine, cross-attention K/V recomputed every step", EngineConfig(compile=True, hoist_cross_kv=False)),
    ("full engine, CUDA graph without compile, eager attention", EngineConfig(attention="eager")),
]
STEPS = [5, 3, 2, 1]


def _time(fn, iters: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()  # every fn ends with a device-to-host copy, so it returns after the GPU is done
        out.append((time.perf_counter() - t) * 1e3)
    return out


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def run(checkpoint: str, repo_id: str, iters: int, warmup: int, steps: list[int], lerobot_compile: bool) -> dict:
    policy, pre, post = load_policy(checkpoint)
    ds = open_dataset(repo_id, [HELD_OUT_EPISODES[1]], policy)
    sample = ds[100]
    cams = list(policy.config.image_features)
    images, state = frame(sample, cams)
    images, state = images.pin_memory(), state.pin_memory()
    ref_obs = reference_batch(sample, cams)
    rows = []

    def record(name: str, cfg: EngineConfig | None, fn, build_s: float, iters_: int):
        before = gpu_snapshot()
        lat = _time(fn, iters_, warmup)
        row = {"name": name, "config": None if cfg is None else asdict(cfg), "build_s": round(build_s, 1)}
        row.update(latency_summary(lat))
        row["gpu_before"], row["gpu_after"] = before, gpu_snapshot()
        rows.append(row)
        p50, p99 = row["p50_ms"], row["p99_ms"]
        print(f"{name:60s} p50 {p50:8.2f} ms  p99 {p99:8.2f} ms  (build {build_s:.0f}s)", flush=True)

    def lerobot_call():
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            batch = pre(dict(ref_obs))
            chunk = policy.predict_action_chunk(batch)
            return post(chunk).cpu()

    record("lerobot 0.6.1, bf16 autocast", None, lerobot_call, 0.0, iters)

    if lerobot_compile:
        # What lerobot's own `compile_model=True` does: torch.compile(sample_actions, mode=compile_mode).
        t0 = time.time()
        sample_actions = policy.model.sample_actions
        policy.model.sample_actions = torch.compile(sample_actions, mode=policy.config.compile_mode)
        try:
            lerobot_call()
            record("lerobot 0.6.1, bf16 autocast, compile_model=True", None, lerobot_call, time.time() - t0, iters)
        except Exception as exc:  # recorded, not fatal: the point of the row is whether it works
            rows.append({"name": "lerobot 0.6.1, bf16 autocast, compile_model=True", "error": repr(exc)[:500]})
            print(f"lerobot compile failed: {exc!r}"[:300], flush=True)
        policy.model.sample_actions = sample_actions
        torch._dynamo.reset()
        _free()

    task = sample["task"]
    step_rows = [(f"full engine, {n} denoising steps", EngineConfig(compile=True, num_steps=n)) for n in steps]
    for name, cfg in LADDER + ABLATIONS + step_rows:
        t0 = time.time()
        engine = build_engine(policy, pre, post, task, cfg)
        engine(images, state)
        build_s = time.time() - t0
        record(name, cfg, lambda engine=engine: engine(images, state).cpu(), build_s, iters)
        del engine
        _free()

    return {
        "checkpoint": checkpoint,
        "repo_id": repo_id,
        "frame": {"episode": HELD_OUT_EPISODES[1], "index_in_episode": 100, "task": task},
        "chunk_size": policy.config.chunk_size,
        "checkpoint_num_steps": policy.config.num_steps,
        "iters": iters,
        "warmup": warmup,
        "env": environment(),
        "rows": rows,
    }


def build_parser(p: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = p or argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--repo-id", default=DEFAULT_REPO)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--steps", type=int, nargs="*", default=STEPS)
    p.add_argument("--lerobot-compile", action="store_true", help="also time lerobot with compile_model=True")
    p.add_argument("--out", default=None, help="JSON path (default results/latency_<gpu>.json)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    res = run(args.checkpoint, args.repo_id, args.iters, args.warmup, args.steps, args.lerobot_compile)
    out = Path(args.out or f"results/latency_{gpu_slug()}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
