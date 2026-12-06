"""Figures for the README, from the JSON files in results/. Each figure is skipped if its input is missing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Reference categorical slots (light surface) and text inks
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
GRAY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
STRATEGY_COLORS = {"sync": GRAY, "naive": ORANGE, "rtc-id": BLUE, "rtc-vjp": AQUA}
STRATEGY_LABELS = {
    "sync": "stop and wait",
    "naive": "async, naive switch",
    "rtc-id": "async, RTC (Jacobian-free)",
    "rtc-vjp": "async, RTC (VJP)",
}
TICK_MS = 1000 / 30


def _style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "legend.frameon": False,
            "legend.labelcolor": TEXT,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def latency(results: Path, figs: Path) -> None:
    import matplotlib.pyplot as plt

    data = _load(results / "latency_rtx-5090.json")
    if data is None:
        return
    rows = {r["name"]: r for r in data["rows"] if "p50_ms" in r}
    order = [
        ("lerobot 0.6.1, bf16 autocast", "lerobot (as deployed in so-101)", GRAY),
        ("lerobot 0.6.1, bf16 autocast, compile_model=True", "lerobot, compile_model=True", GRAY),
        ("engine, eager attention", "engine: static shapes, no host syncs", BLUE),
        ("+ SDPA attention", "+ SDPA attention", BLUE),
        ("+ CUDA graph", "+ one CUDA graph", BLUE),
        ("+ torch.compile", "+ torch.compile", BLUE),
        ("full engine, 5 denoising steps", "+ 5 denoising steps instead of 10", BLUE),
    ]
    order = [o for o in order if o[0] in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = np.arange(len(order))[::-1]
    vals = [rows[k]["p50_ms"] for k, _, _ in order]
    ax.barh(y, vals, height=0.62, color=[c for _, _, c in order], edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals, strict=True):
        ax.text(
            v + 1.2,
            yi,
            f"{v:.1f} ms",
            va="center",
            color=TEXT,
            fontsize=9,
            zorder=3,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        )
    ax.set_yticks(y, [lab for _, lab, _ in order], color=TEXT)
    ax.axvline(TICK_MS, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(TICK_MS + 1, y[-1] - 0.75, "one 30 Hz control tick", color=TEXT2, fontsize=8.5, va="center")
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_ylim(y[-1] - 1.1, y[0] + 0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("observation to 50-action chunk, batch 1, median (ms)")
    ax.set_title("SmolVLA chunk latency on an RTX 5090")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=GRAY, label="lerobot 0.6.1"), Patch(color=BLUE, label="this engine")],
        loc="lower right",
        fontsize=8.5,
    )
    fig.savefig(figs / "latency.png")
    plt.close(fig)


def steps(results: Path, figs: Path) -> None:
    import matplotlib.pyplot as plt

    lat, q = _load(results / "latency_rtx-5090.json"), _load(results / "quality.json")
    if lat is None or q is None:
        return
    by = {r["name"]: r["p50_ms"] for r in lat["rows"] if "p50_ms" in r}
    ns = sorted(int(k.split("_")[-1]) for k in q["quality"] if k.startswith("engine_"))
    lat_ms = [by["+ torch.compile"] if n == 10 else by.get(f"full engine, {n} denoising steps") for n in ns]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.2))
    a1.plot(ns, lat_ms, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5)
    for n, v in zip(ns, lat_ms, strict=True):
        a1.annotate(
            f"{v:.1f}", (n, v), textcoords="offset points", xytext=(0, 8), ha="center", color=TEXT, fontsize=8.5
        )
    a1.set_xlabel("denoising steps")
    a1.set_ylabel("median latency (ms)")
    a1.set_ylim(0, max(lat_ms) * 1.25)
    a1.set_title("Latency")
    eng = [q["quality"][f"engine_{n}"]["mse"] for n in ns]
    ref = [q["quality"][f"lerobot_bf16_{n}"]["mse"] for n in ns]
    a2.plot(ns, ref, color=GRAY, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="lerobot")
    a2.plot(ns, eng, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="engine")
    a2.set_xlabel("denoising steps")
    a2.set_ylabel("held-out chunk MSE (normalized)")
    a2.set_ylim(0, max(eng + ref) * 1.25)
    a2.set_title("Held-out error, same noise")
    a2.legend(loc="lower right")
    for a in (a1, a2):
        a.set_xticks(ns)
    fig.tight_layout(w_pad=3)
    fig.savefig(figs / "steps.png")
    plt.close(fig)


def replay(results: Path, figs: Path) -> None:
    import matplotlib.pyplot as plt

    data = _load(results / "replay.json")
    if data is None:
        return
    summ = data["summary"]
    delays = sorted({r["delay"] for r in summ})
    replans = sorted({r["replan"] for r in summ})
    strategies = [s for s in STRATEGY_COLORS if any(r["strategy"] == s for r in summ)]
    fig, axes = plt.subplots(1, len(delays), figsize=(4.2 * len(delays), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.8 / len(strategies)
    for ax, d in zip(axes, delays, strict=True):
        for k, s in enumerate(strategies):
            vals = [
                next(r["switch_step"] for r in summ if (r["delay"], r["replan"], r["strategy"]) == (d, rp, s))
                for rp in replans
            ]
            x = np.arange(len(replans)) + (k - (len(strategies) - 1) / 2) * width
            ax.bar(
                x,
                vals,
                width=width,
                color=STRATEGY_COLORS[s],
                edgecolor="white",
                linewidth=1.5,
                label=STRATEGY_LABELS[s],
            )
        ax.axhline(data["teleop_mean_step"], color=TEXT2, lw=1, ls=(0, (4, 3)))
        ax.set_xticks(np.arange(len(replans)), [f"every {rp}" for rp in replans])
        ax.set_xlabel("new chunk requested every n ticks")
        ax.set_title(f"Chunk arrives {d} tick{'s' if d > 1 else ''} after the request")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean |Δ command| at a chunk switch\n(normalized joint units)")
    axes[0].text(
        len(replans) - 0.55,
        data["teleop_mean_step"],
        "teleoperator's\nmean step",
        color=TEXT2,
        fontsize=8,
        va="bottom",
        ha="right",
    )
    axes[-1].legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figs / "replay_switch.png")
    plt.close(fig)

    traces = data.get("traces") or {}
    key_d, key_s = max(delays), 10 if 10 in replans else replans[0]
    shown = [s for s in ["naive", "rtc-id", "rtc-vjp"] if f"{s}|d{key_d}|s{key_s}" in traces]
    if not shown or traces.get("teleop") is None:
        return
    teleop = np.array(traces["teleop"])
    joint = int(np.argmax(np.nanstd(teleop[:, :5], axis=0)))  # the arm joint that moves most
    t = np.arange(len(teleop)) / 30
    lo, hi = int(len(t) * 0.25), int(len(t) * 0.6)
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    ax.plot(t[lo:hi], teleop[lo:hi, joint], color=TEXT, lw=1.5, label="teleoperator")
    for s in shown:
        c = np.array(traces[f"{s}|d{key_d}|s{key_s}"], dtype=float)
        ax.plot(t[lo:hi], c[lo:hi, joint], color=STRATEGY_COLORS[s], lw=2, label=STRATEGY_LABELS[s])
    for sw in range(0, len(t), key_s):
        if lo <= sw + key_d < hi:
            ax.axvline(t[sw + key_d], color=GRID, lw=1, zorder=0)
    ax.set_xlabel("time in held-out episode (s)")
    ax.set_ylabel("commanded position (joint units)")
    ax.set_title(f"One joint, chunks arriving {key_d} ticks late, requested every {key_s} (grey lines: switches)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.5, ncol=2, loc="best")
    fig.savefig(figs / "replay_trace.png")
    plt.close(fig)


def dryrun(results: Path, figs: Path) -> None:
    import matplotlib.pyplot as plt

    files = sorted(results.glob("dryrun_*.json"))
    if not files:
        return
    data = json.loads(files[0].read_text())
    rows = [r for r in data["rows"] if r.get("tick_gaps_ms")]
    colors = {"lerobot": GRAY, "sync": VIOLET, "async": ORANGE, "rtc": BLUE, "rtc-vjp": AQUA}
    fig, axes = plt.subplots(len(rows), 1, figsize=(7.6, 1.15 * len(rows) + 0.8), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    top = max(max(r["tick_gaps_ms"]) for r in rows) * 1.15
    for ax, r in zip(axes, rows, strict=True):
        gaps = np.array(r["tick_gaps_ms"])
        ax.plot(np.arange(len(gaps)) / data["fps"], gaps, color=colors.get(r["strategy"], BLUE), lw=1.5)
        ax.axhline(TICK_MS, color=TEXT2, lw=0.8, ls=(0, (4, 3)))
        ax.set_ylim(0, top)
        ax.grid(axis="x", visible=False)
        ax.text(
            1.01,
            0.5,
            f"{r['strategy']}\nmax {r['max_tick_gap_ms']:.0f} ms",
            transform=ax.transAxes,
            va="center",
            color=TEXT,
            fontsize=8.5,
        )
    axes[len(axes) // 2].set_ylabel("time between ticks (ms)")
    axes[-1].set_xlabel("time (s)")
    axes[0].set_title("Control-loop tick intervals, dry run at 30 Hz (dashed: 33.3 ms target)")
    fig.savefig(figs / "dryrun_ticks.png")
    plt.close(fig)


def build_parser(p: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = p or argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--figs", default="docs/figures")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    results, figs = Path(args.results), Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)
    _style()
    for fn in (latency, steps, replay, dryrun):
        fn(results, figs)
    print(f"figures in {figs}")


if __name__ == "__main__":
    main()
