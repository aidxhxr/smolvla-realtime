"""Check the engine's RTC guidance against lerobot's RTCProcessor, and whether lerobot's correction
actually backpropagates through the action expert.

Usage: python scripts/check_rtc.py --checkpoint outputs/main/final [--out results/rtc_check.json]
"""

import argparse
import json
from pathlib import Path

import torch

from smolvla_rt.engine import EngineConfig
from smolvla_rt.load import HELD_OUT_EPISODES, build_engine, frame, load_policy, open_dataset, reference_batch
from smolvla_rt.metrics import rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--repo-id", default="lerobot/svla_so101_pickplace")
    ap.add_argument("--delay", type=int, default=4)
    ap.add_argument("--replan", type=int, default=10)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--out", default="results/rtc_check.json")
    args = ap.parse_args()

    from lerobot.configs import RTCAttentionSchedule
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    policy, pre, post = load_policy(args.checkpoint)
    ds = open_dataset(args.repo_id, [HELD_OUT_EPISODES[1]], policy)
    cams = list(policy.config.image_features)
    task = ds[0]["task"]
    chunk = policy.config.chunk_size
    leftover = chunk - args.replan
    engines = {g: build_engine(policy, pre, post, task, EngineConfig(guidance=g)) for g in ["identity", "vjp"]}
    plain = build_engine(policy, pre, post, task, EngineConfig())
    policy.config.rtc_config = RTCConfig(
        enabled=True,
        prefix_attention_schedule=RTCAttentionSchedule.LINEAR,
        max_guidance_weight=10.0,
        execution_horizon=leftover,
    )
    policy.init_rtc_processor()

    names = ["lerobot_rtc_vs_engine_identity", "lerobot_rtc_vs_engine_vjp", "engine_identity_vs_vjp"]
    names += ["guidance_shift_identity", "guidance_shift_vjp"]
    names += ["frozen_prefix_gap_unguided", "frozen_prefix_gap_identity", "frozen_prefix_gap_vjp"]
    pairs = {k: [] for k in names}
    no_prev = []
    gen = torch.Generator(device="cuda").manual_seed(0)
    for k in range(args.frames):
        i = 20 + 10 * k
        sample, prev_sample = ds[i], ds[i - args.replan]
        images, state = frame(sample, cams)
        noise = torch.randn(1, chunk, policy.config.max_action_dim, device="cuda", generator=gen)
        # previous chunk: the plain policy's chunk from `replan` ticks earlier, normalized, aligned to now
        p_images, p_state = frame(prev_sample, cams)
        prev_raw = plain(p_images, p_state, torch.randn_like(noise)).clone()
        prev = plain.normalize_actions(prev_raw)[args.replan :]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref = policy.predict_action_chunk(
                pre(reference_batch(sample, cams)),
                noise=noise.clone(),
                inference_delay=args.delay,
                prev_chunk_left_over=prev.clone(),
                execution_horizon=leftover,
            )
        ref = post(ref)[0].float().cpu()
        out = {
            g: e(images, state, noise, prev=prev, delay=args.delay).clone().float().cpu() for g, e in engines.items()
        }
        pairs["lerobot_rtc_vs_engine_identity"].append(rms(ref, out["identity"]))
        pairs["lerobot_rtc_vs_engine_vjp"].append(rms(ref, out["vjp"]))
        pairs["engine_identity_vs_vjp"].append(rms(out["identity"], out["vjp"]))
        # how far guidance moves the chunk, and how well the first `delay` actions (the ones executed while
        # the new chunk is computed) continue the previous chunk
        plain_out = plain(images, state, noise).clone().float().cpu()
        target = prev_raw[args.replan : args.replan + args.delay].float().cpu()
        pairs["guidance_shift_identity"].append(rms(out["identity"], plain_out))
        pairs["guidance_shift_vjp"].append(rms(out["vjp"], plain_out))
        pairs["frozen_prefix_gap_unguided"].append(rms(plain_out[: args.delay], target))
        pairs["frozen_prefix_gap_identity"].append(rms(out["identity"][: args.delay], target))
        pairs["frozen_prefix_gap_vjp"].append(rms(out["vjp"][: args.delay], target))
        # with no previous chunk the guided engines must reproduce the plain sampler
        unguided = engines["identity"](images, state, noise).clone().float().cpu()
        no_prev.append(rms(unguided, plain_out))
    res = {k: round(sum(v) / len(v), 5) for k, v in pairs.items()}
    res["guided_engine_without_prev_vs_plain"] = round(max(no_prev), 6)
    res.update({"delay": args.delay, "replan": args.replan, "frames": args.frames, "units": "raw joint units, RMS"})
    print(json.dumps(res, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
