"""Does the engine compute the same policy as lerobot, and what do fewer denoising steps cost?

For every frame of the held-out episodes, one noise sample is drawn and given to every sampler:

- lerobot under bf16 autocast (the reference), lerobot in fp32, and lerobot with a second noise
  sample: the first two bracket how much bf16 rounding alone moves a chunk, the third how much the
  policy's own sampling noise does;
- the engine and lerobot at each denoising step count.

Parity is the RMS difference between chunks in the dataset's normalized action units. Quality is the
held-out chunk MSE against the teleoperator's next 50 actions in the same units, pooled exactly like
so-101's offline evaluation (mean over valid frame-steps per joint, then over joints).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from smolvla_rt.engine import EngineConfig
from smolvla_rt.load import (
    DEFAULT_REPO,
    HELD_OUT_EPISODES,
    build_engine,
    frame,
    load_policy,
    normalization_stats,
    open_dataset,
    reference_batch,
)
from smolvla_rt.metrics import ChunkErrorAccumulator
from smolvla_rt.sysinfo import environment


class _Pairs:
    """Running RMS / max of the difference between two samplers, over frames."""

    def __init__(self):
        self.sq, self.n, self.max = 0.0, 0, 0.0

    def add(self, a: torch.Tensor, b: torch.Tensor) -> None:
        d = (a.float() - b.float()).cpu()
        self.sq += float((d**2).sum())
        self.n += d.numel()
        self.max = max(self.max, float(d.abs().max()))

    def result(self) -> dict:
        return {"rms": round((self.sq / max(self.n, 1)) ** 0.5, 5), "max_abs": round(self.max, 4)}


def run(checkpoint: str, repo_id: str, episodes: list[int], stride: int, steps: list[int], seed: int, compile_: bool):
    policy, pre, post = load_policy(checkpoint)
    stats = normalization_stats(pre, post)
    mean, std, eps = stats["action_mean"], stats["action_std"], stats["eps"]

    def norm(a: torch.Tensor) -> torch.Tensor:
        return (a.float().cpu() - mean) / (std + eps)

    ds = open_dataset(repo_id, episodes, policy)
    cams = list(policy.config.image_features)
    task = ds[0]["task"]
    base_steps = policy.config.num_steps
    steps = sorted(set(steps) | {base_steps}, reverse=True)
    t0 = time.time()
    engines = {n: build_engine(policy, pre, post, task, EngineConfig(num_steps=n, compile=compile_)) for n in steps}
    build_s = time.time() - t0

    quality = {k: ChunkErrorAccumulator() for k in ["lerobot_fp32", "lerobot_bf16_other_noise"]}
    for n in steps:
        quality[f"lerobot_bf16_{n}"] = ChunkErrorAccumulator()
        quality[f"engine_{n}"] = ChunkErrorAccumulator()
    parity = {
        "lerobot_fp32_vs_bf16": _Pairs(),
        "lerobot_bf16_noise_b_vs_a": _Pairs(),
        **{f"engine_vs_lerobot_bf16_{n}": _Pairs() for n in steps},
    }
    gen = torch.Generator(device="cuda")
    frames = list(range(0, len(ds), stride))
    for count, i in enumerate(frames):
        sample = ds[i]
        if sample["task"] != task:
            raise ValueError("held-out frames must share one task string")
        target = norm(sample["action"])
        is_pad = sample["action_is_pad"]
        images, state = frame(sample, cams)
        gen.manual_seed(seed * 1_000_003 + i)
        noise_a = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim, device="cuda", generator=gen)
        noise_b = torch.randn(noise_a.shape, device="cuda", generator=gen)

        def lerobot(noise, n, amp=True, sample=sample):
            policy.config.num_steps = n
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = post(policy.predict_action_chunk(pre(reference_batch(sample, cams)), noise=noise.clone()))
            return norm(out[0])

        ref = {}
        for n in steps:
            ref[n] = lerobot(noise_a, n)
            quality[f"lerobot_bf16_{n}"].add(ref[n], target, is_pad)
            eng = norm(engines[n](images, state, noise_a).clone())
            quality[f"engine_{n}"].add(eng, target, is_pad)
            parity[f"engine_vs_lerobot_bf16_{n}"].add(eng, ref[n])
        r32 = lerobot(noise_a, base_steps, amp=False)
        quality["lerobot_fp32"].add(r32, target, is_pad)
        parity["lerobot_fp32_vs_bf16"].add(r32, ref[base_steps])
        other = lerobot(noise_b, base_steps)
        quality["lerobot_bf16_other_noise"].add(other, target, is_pad)
        parity["lerobot_bf16_noise_b_vs_a"].add(other, ref[base_steps])
        if count % 100 == 0:
            so_far = quality[f"engine_{base_steps}"].result()["mse"]
            print(f"{count}/{len(frames)} frames, engine at {base_steps} steps: mse so far {so_far:.4f}", flush=True)
    policy.config.num_steps = base_steps

    return {
        "checkpoint": checkpoint,
        "repo_id": repo_id,
        "episodes": episodes,
        "stride": stride,
        "frames": len(frames),
        "seed": seed,
        "checkpoint_num_steps": base_steps,
        "engine_compiled": compile_,
        "engine_build_s": round(build_s, 1),
        "parity": {k: v.result() for k, v in parity.items()},
        "quality": {k: v.result() for k, v in quality.items()},
        "env": environment(),
    }


def build_parser(p: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = p or argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--repo-id", default=DEFAULT_REPO)
    p.add_argument("--episodes", type=int, nargs="*", default=HELD_OUT_EPISODES)
    p.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    p.add_argument("--steps", type=int, nargs="*", default=[10, 5, 3, 2, 1])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--out", default="results/quality.json")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    res = run(args.checkpoint, args.repo_id, args.episodes, args.stride, args.steps, args.seed, not args.no_compile)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ["parity", "frames"]}, indent=2))
    print({k: round(v["mse"], 4) for k, v in res["quality"].items()})


if __name__ == "__main__":
    main()
