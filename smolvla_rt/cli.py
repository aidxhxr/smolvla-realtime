"""``smolvla-rt <command> [args]``: one entry point for every stage."""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "bench": ("smolvla_rt.bench", "latency ladder, lerobot to compiled CUDA-graph engine"),
    "quality": ("smolvla_rt.quality", "parity with lerobot and held-out error per denoising step count"),
    "replay": ("smolvla_rt.replay", "latency-aware replay of chunk execution strategies"),
    "deploy": ("smolvla_rt.deploy", "trials on the SO-101, or a dry run on recorded frames"),
    "report": ("smolvla_rt.report", "Markdown tables from results/"),
    "plot": ("smolvla_rt.plots", "figures from results/"),
}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in {"-h", "--help"} or argv[0] not in COMMANDS:
        width = max(map(len, COMMANDS))
        lines = [f"  {name:{width}s}  {desc}" for name, (_, desc) in COMMANDS.items()]
        print("usage: smolvla-rt <command> [args]\n\ncommands:\n" + "\n".join(lines))
        raise SystemExit(0 if argv and argv[0] in {"-h", "--help"} else 2)
    module, _ = COMMANDS[argv[0]]
    importlib.import_module(module).main(argv[1:])


if __name__ == "__main__":
    main()
