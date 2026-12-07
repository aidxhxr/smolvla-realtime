"""Markdown tables from results/, optionally written into README.md between marker comments.

Each table lives between ``<!-- report:NAME -->`` and ``<!-- /report:NAME -->``. ``--write-readme``
replaces what is between the markers and leaves everything else alone, so the robot-trial table fills
itself in once ``results/robot_trials.jsonl`` exists.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from smolvla_rt.deploy import summarize

STRATEGY_LABELS = {
    "sync": "stop and wait",
    "naive": "async, naive switch",
    "rtc-id": "RTC Jacobian-free",
    "rtc-vjp": "RTC VJP",
}


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def latency_table(results: Path) -> str | None:
    d = _load(results / "latency_rtx-5090.json")
    if d is None:
        return None
    rows = [r for r in d["rows"] if "p50_ms" in r]
    base = next(r["p50_ms"] for r in rows if r["name"] == "lerobot 0.6.1, bf16 autocast")
    comp = next((r["p50_ms"] for r in rows if "compile_model" in r["name"]), None)
    out = []
    for r in rows:
        vs_comp = f"{comp / r['p50_ms']:.2f}×" if comp else "-"
        out.append([r["name"], f"{r['p50_ms']:.2f}", f"{r['p99_ms']:.2f}", f"{base / r['p50_ms']:.1f}×", vs_comp])
    return _table(["configuration", "p50 ms", "p99 ms", "vs lerobot", "vs lerobot compiled"], out)


def quality_table(results: Path) -> str | None:
    q, lat = _load(results / "quality.json"), _load(results / "latency_rtx-5090.json")
    if q is None:
        return None
    by = {r["name"]: r["p50_ms"] for r in lat["rows"] if "p50_ms" in r} if lat else {}
    ns = sorted((int(k.split("_")[-1]) for k in q["quality"] if k.startswith("engine_")), reverse=True)
    rows = []
    for n in ns:
        ms = (
            by.get("+ torch.compile") if n == q["checkpoint_num_steps"] else by.get(f"full engine, {n} denoising steps")
        )
        rows.append(
            [
                n,
                f"{ms:.2f}" if ms else "-",
                f"{q['quality'][f'lerobot_bf16_{n}']['mse']:.4f}",
                f"{q['quality'][f'engine_{n}']['mse']:.4f}",
                f"{q['parity'][f'engine_vs_lerobot_bf16_{n}']['rms']:.4f}",
            ]
        )
    return _table(["denoising steps", "engine p50 ms", "lerobot MSE", "engine MSE", "engine vs lerobot, RMS"], rows)


def parity_table(results: Path) -> str | None:
    q = _load(results / "quality.json")
    if q is None:
        return None
    n = q["checkpoint_num_steps"]
    p = q["parity"]
    rows = [
        [
            "engine vs lerobot bf16, same noise",
            p[f"engine_vs_lerobot_bf16_{n}"]["rms"],
            p[f"engine_vs_lerobot_bf16_{n}"]["max_abs"],
        ],
        [
            "lerobot fp32 vs lerobot bf16, same noise",
            p["lerobot_fp32_vs_bf16"]["rms"],
            p["lerobot_fp32_vs_bf16"]["max_abs"],
        ],
        [
            "lerobot bf16, two different noise draws",
            p["lerobot_bf16_noise_b_vs_a"]["rms"],
            p["lerobot_bf16_noise_b_vs_a"]["max_abs"],
        ],
    ]
    return _table(["comparison (normalized action units)", "RMS", "max abs"], rows)


def rtc_table(results: Path) -> str | None:
    r = _load(results / "rtc_check.json")
    if r is None:
        return None
    rows = [
        ["lerobot RTC vs engine, Jacobian-free", r["lerobot_rtc_vs_engine_identity"]],
        ["lerobot RTC vs engine, VJP", r["lerobot_rtc_vs_engine_vjp"]],
        ["engine Jacobian-free vs engine VJP", r["engine_identity_vs_vjp"]],
        ["Jacobian-free guided vs unguided", r.get("guidance_shift_identity", "-")],
        ["VJP guided vs unguided", r.get("guidance_shift_vjp", "-")],
        ["frozen prefix vs previous chunk, unguided", r.get("frozen_prefix_gap_unguided", "-")],
        ["frozen prefix vs previous chunk, Jacobian-free", r.get("frozen_prefix_gap_identity", "-")],
        ["frozen prefix vs previous chunk, VJP", r.get("frozen_prefix_gap_vjp", "-")],
        ["guided engine with no previous chunk vs plain engine (max)", r["guided_engine_without_prev_vs_plain"]],
    ]
    return _table(["comparison (raw joint units, same noise)", "RMS"], rows)


def replay_table(results: Path) -> str | None:
    d = _load(results / "replay.json")
    if d is None:
        return None
    rows = []
    replan = 10 if any(r["replan"] == 10 for r in d["summary"]) else d["summary"][0]["replan"]
    for r in d["summary"]:
        if r["replan"] != replan:  # the full grid is in results/replay.json
            continue
        rows.append(
            [
                r["delay"],
                r["replan"],
                STRATEGY_LABELS.get(r["strategy"], r["strategy"]),
                {"leftover": "whole overlap", None: "-"}.get(r.get("horizon"), r.get("horizon")),
                f"{r['switch_step']:.3f}",
                f"{r['switch_step_max']:.2f}",
                f"{r['other_step']:.3f}",
                f"{r['rms_jerk']:.3f}",
                f"{r['tracking_rmse']:.3f}",
                f"{100 * r['paused_fraction']:.0f}%",
            ]
        )
    header = ["delay (ticks)", "replan every", "strategy", "guidance horizon", "Δ at switch", "max Δ at switch"]
    header += ["Δ elsewhere"]
    return _table(header + ["RMS jerk", "tracking RMSE", "time paused"], rows)


def dryrun_table(results: Path) -> str | None:
    files = sorted(results.glob("dryrun_*.json"))
    if not files:
        return None
    d = json.loads(files[0].read_text())
    rows = []
    for r in d["rows"]:
        rows.append(
            [
                r["strategy"],
                r["replan"] if r["replan"] is not None else "50 (queue)",
                r["achieved_hz"],
                r["late_ticks"],
                r["max_tick_gap_ms"],
                r["inference_p50_ms"],
                r["mean_delay_ticks"] if r["mean_delay_ticks"] is not None else "-",
                r.get("underruns", 0),
            ]
        )
    header = ["strategy", "replan every", "achieved Hz", "late ticks", "max tick gap ms", "inference p50 ms"]
    return _table(header + ["delay estimate (ticks)", "underruns"], rows)


def robot_table(results: Path) -> str:
    path = results / "robot_trials.jsonl"
    if not path.exists() or not path.read_text().strip():
        return (
            "_No trials recorded yet. Run the protocol below; this table is generated from "
            "`results/robot_trials.jsonl` by `smolvla-rt report --write-readme`._"
        )
    s = summarize(path)
    rows = []
    for strategy, r in s.items():
        lo, hi = r["wilson95"]
        rows.append(
            [
                strategy,
                r["trials"],
                f"{r['successes']}/{r['trials']} ({100 * r['success_rate']:.0f}%)",
                f"{100 * lo:.0f}–{100 * hi:.0f}%",
                r["mean_success_duration_s"] if r["mean_success_duration_s"] is not None else "-",
                r["late_ticks_per_trial"],
                r["max_tick_gap_ms"],
            ]
        )
    header = ["strategy", "trials", "successes", "95% Wilson", "mean time to success (s)", "late ticks / trial"]
    return _table(header + ["max tick gap ms"], rows)


SECTIONS = {
    "latency": latency_table,
    "quality": quality_table,
    "parity": parity_table,
    "rtc": rtc_table,
    "replay": replay_table,
    "dryrun": dryrun_table,
    "robot": robot_table,
}


def render(results: Path) -> dict[str, str]:
    out = {}
    for name, fn in SECTIONS.items():
        table = fn(results)
        if table is not None:
            out[name] = table
    return out


def write_readme(readme: Path, tables: dict[str, str]) -> list[str]:
    text = readme.read_text()
    done = []
    for name, table in tables.items():
        pattern = re.compile(rf"(<!-- report:{name} -->\n).*?(\n<!-- /report:{name} -->)", re.S)
        if pattern.search(text):
            text = pattern.sub(lambda m, t=table: m.group(1) + t + m.group(2), text)
            done.append(name)
    readme.write_text(text)
    return done


def build_parser(p: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = p or argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--write-readme", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    tables = render(Path(args.results))
    if args.write_readme:
        print("updated:", ", ".join(write_readme(Path(args.readme), tables)))
        return
    for name, table in tables.items():
        print(f"## {name}\n\n{table}\n")


if __name__ == "__main__":
    main()
