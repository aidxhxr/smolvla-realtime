"""Latency summaries and action-chunk errors. Pure torch/stdlib so they are unit-testable on CPU."""

from __future__ import annotations

import math

import torch


def latency_summary(ms: list[float]) -> dict[str, float]:
    """Order statistics of per-call latencies in milliseconds (nearest-rank percentiles)."""
    if not ms:
        raise ValueError("no latencies")
    xs = sorted(ms)
    n = len(xs)

    def pct(p: float) -> float:
        return xs[min(n - 1, max(0, math.ceil(p / 100 * n) - 1))]

    return {
        "n": n,
        "p50_ms": round(pct(50), 3),
        "p90_ms": round(pct(90), 3),
        "p99_ms": round(pct(99), 3),
        "max_ms": round(xs[-1], 3),
        "mean_ms": round(sum(xs) / n, 3),
    }


def chunk_sq_errors(pred: torch.Tensor, target: torch.Tensor, is_pad: torch.Tensor | None = None) -> torch.Tensor:
    """Squared error of (T, D) chunks with padded steps (past the episode end) zeroed out. Returns (T, D)."""
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {tuple(pred.shape)} vs {tuple(target.shape)}")
    sq = (pred.float() - target.float()) ** 2
    if is_pad is not None:
        sq = sq * (~is_pad.bool()).unsqueeze(-1)
    return sq


class ChunkErrorAccumulator:
    """Pools squared errors over many chunks the way so-101's held-out metric does: mean over valid
    (frame, step) pairs per joint, then mean over joints; plus the per-step curve."""

    def __init__(self):
        self.sum_td = None
        self.count_t = None

    def add(self, pred: torch.Tensor, target: torch.Tensor, is_pad: torch.Tensor | None = None) -> None:
        sq = chunk_sq_errors(pred, target, is_pad).cpu()
        valid = torch.ones(sq.shape[0]) if is_pad is None else (~is_pad.bool()).float().cpu()
        if self.sum_td is None:
            self.sum_td = torch.zeros_like(sq)
            self.count_t = torch.zeros(sq.shape[0])
        self.sum_td += sq
        self.count_t += valid

    def result(self) -> dict:
        if self.sum_td is None:
            raise ValueError("no chunks added")
        per_joint = self.sum_td.sum(0) / self.count_t.sum().clamp_min(1)
        per_step = self.sum_td.mean(1) / self.count_t.clamp_min(1)
        return {
            "mse": float(per_joint.mean()),
            "mse_per_joint": [round(float(x), 5) for x in per_joint],
            "mse_per_step": [round(float(x), 5) for x in per_step],
            "frames": int(self.count_t[0].item()),
        }


def rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a.float() - b.float()) ** 2).mean().sqrt())
