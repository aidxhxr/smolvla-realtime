"""Latency-aware replay: what the arm would be commanded, tick by tick, when chunks arrive late.

Each held-out episode is replayed at the dataset's 30 Hz. Every ``replan`` ticks the policy is given
the recorded observation of that tick; its chunk becomes usable ``delay`` ticks later. Strategies
differ in what the arm does meanwhile and at the switch:

  sync     hold the last command while waiting, then run ``replan`` actions of the new chunk; wall
           time stretches by (replan + delay) / replan
  naive    keep running the old chunk, switch to new[delay:] when it arrives
  rtc-id   as naive, with each new chunk guided toward the old chunk's remainder, Jacobian taken as
           the identity (what lerobot 0.6.1's RTC computes)
  rtc-vjp  as rtc-id, with the guidance backpropagated through the action expert (the RTC paper)

RTC strategies also take a guidance horizon: the index where the soft mask reaches zero. ``leftover``
guides over the whole overlap with the previous chunk (the RTC paper's H - s); an integer caps it, and
10 is lerobot 0.6.1's default ``execution_horizon``.

Every strategy sees the same observation and the same noise at a given request tick, so differences
come from the strategy alone. Recorded observations do not react to the commands: this measures how
chunks join up and how closely the command stream follows the teleoperator in open loop, not
closed-loop task success (that is what ``smolvla-rt deploy`` is for).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path

import torch

from smolvla_rt.engine import EngineConfig
from smolvla_rt.load import DEFAULT_REPO, HELD_OUT_EPISODES, build_engine, frame, load_policy, open_dataset
from smolvla_rt.sysinfo import environment

STRATEGIES = ["sync", "naive", "rtc-id", "rtc-vjp"]
# policy(tick, prev_normalized_or_None, delay) -> (T, D) raw chunk on the CPU
PolicyFn = Callable[[int, torch.Tensor | None, int], torch.Tensor]


def run_async(
    policy: PolicyFn, length: int, replan: int, delay: int, guided: bool, normalize
) -> tuple[torch.Tensor, list[int]]:
    """Command per tick (NaN before the first chunk arrives) and the ticks at which a new chunk took over."""
    if replan < delay:
        raise ValueError("replan must be at least delay, so the previous chunk is active when the next is requested")
    cmds = None
    switches: list[int] = []
    active, start = None, 0
    pending: list[tuple[int, torch.Tensor, int]] = []

    def arrive(t: int) -> None:
        nonlocal active, start
        while pending and pending[0][0] <= t:
            _, chunk, request = pending.pop(0)
            if active is not None:
                switches.append(t)
            active, start = chunk, request

    for t in range(length):
        arrive(t)  # a chunk due now takes over before the next request, which steers toward it
        if t % replan == 0:
            prev = normalize(active[t - start :]) if guided and active is not None else None
            chunk = policy(t, prev, delay)
            if cmds is None:
                cmds = torch.full((length, chunk.shape[1]), math.nan)
            if replan + delay > len(chunk):
                raise ValueError("replan + delay must not exceed the chunk length")
            pending.append((t + delay, chunk, t))
            arrive(t)  # zero delay
        if active is not None:
            cmds[t] = active[t - start]
    return cmds, switches


def run_sync(policy: PolicyFn, length: int, replan: int, delay: int) -> dict:
    """Stop-and-wait execution. Episode time only advances while the arm moves."""
    wall: list[torch.Tensor] = []
    executed = None
    switches: list[int] = []
    tau = 0
    while tau < length:
        chunk = policy(tau, None, 0)
        if executed is None:
            executed = torch.full((length, chunk.shape[1]), math.nan)
        if wall:
            wall.extend([wall[-1]] * delay)
            switches.append(len(wall))
        n = min(replan, length - tau)
        for i in range(n):
            wall.append(chunk[i])
            executed[tau + i] = chunk[i]
        tau += n
    calls = math.ceil(length / replan)
    return {
        "wall": torch.stack(wall),
        "executed": executed,
        "switches": switches,
        "paused_fraction": (calls - 1) * delay / len(wall),
    }


def stream_metrics(cmds: torch.Tensor, switches: list[int], scale: torch.Tensor) -> dict:
    """Per-tick change at chunk switches versus everywhere else, and RMS jerk, in normalized units."""
    x = cmds / scale
    valid = ~torch.isnan(x).any(1)
    step = (x[1:] - x[:-1]).abs()
    step_ok = valid[1:] & valid[:-1]
    is_switch = torch.zeros_like(step_ok)
    for s in switches:
        if 1 <= s < len(x):
            is_switch[s - 1] = True
    at_switch = step[is_switch & step_ok]
    elsewhere = step[~is_switch & step_ok]
    jerk = x[3:] - 3 * x[2:-1] + 3 * x[1:-2] - x[:-3]
    jerk_ok = valid[3:] & valid[2:-1] & valid[1:-2] & valid[:-3]
    return {
        "switch_step": float(at_switch.mean()) if at_switch.numel() else math.nan,
        "switch_step_max": float(at_switch.max()) if at_switch.numel() else math.nan,
        "other_step": float(elsewhere.mean()) if elsewhere.numel() else math.nan,
        "rms_jerk": float(jerk[jerk_ok].pow(2).mean().sqrt()),
        "switches": len(switches),
    }


def tracking_rmse(cmds: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> float:
    d = (cmds - target) / scale
    ok = ~torch.isnan(d).any(1)
    return float(d[ok].pow(2).mean().sqrt())


def _mean(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if r.get(key) is not None and not math.isnan(r[key])]
    return round(sum(vals) / len(vals), 5) if vals else math.nan


def _variants(strategies: list[str], horizons: list[int | None]) -> list[tuple[str, int | None]]:
    return [(s, h) for s in strategies for h in (horizons if s.startswith("rtc") else [None])]


def _horizon_name(strategy: str, horizon: int | None) -> str | None:
    if not strategy.startswith("rtc"):
        return None
    return "leftover" if horizon is None else str(horizon)


def run(
    checkpoint: str,
    repo_id: str,
    episodes: list[int],
    delays: list[int],
    replans: list[int],
    strategies: list[str],
    seed: int,
    trace_episode: int,
    horizons: list[int | None] | None = None,
) -> dict:
    horizons = horizons or [None]
    policy, pre, post = load_policy(checkpoint)
    ds = open_dataset(repo_id, episodes, policy)
    cams = list(policy.config.image_features)
    task = ds[0]["task"]
    ep_col = torch.as_tensor(ds.hf_dataset["episode_index"])
    actions_col = torch.stack([torch.as_tensor(a) for a in ds.hf_dataset["action"]]).float()
    engines = {
        "plain": build_engine(policy, pre, post, task, EngineConfig(compile=True)),
        "identity": build_engine(policy, pre, post, task, EngineConfig(compile=True, guidance="identity")),
        "vjp": build_engine(policy, pre, post, task, EngineConfig(guidance="vjp")),
    }
    which = {"sync": "plain", "naive": "plain", "rtc-id": "identity", "rtc-vjp": "vjp"}
    plain = engines["plain"]
    scale = actions_col.std(0).clamp_min(1e-6)
    teleop_step = float(((actions_col[1:] - actions_col[:-1]).abs() / scale)[ep_col[1:] == ep_col[:-1]].mean())

    frame_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    rows, traces = [], {}
    for ep in episodes:
        idx = torch.nonzero(ep_col == ep).flatten()
        first, length = int(idx[0]), len(idx)
        target = actions_col[idx]

        def obs(t: int, ep=ep, first=first):
            if (ep, t) not in frame_cache:
                frame_cache[(ep, t)] = frame(ds[first + t], cams)
            return frame_cache[(ep, t)]

        for delay in delays:
            for replan in replans:
                for strategy, horizon in _variants(strategies, horizons):
                    engine = engines[which[strategy]]
                    gen = torch.Generator(device="cuda")

                    def call(t, prev, d, engine=engine, gen=gen, ep=ep, horizon=horizon):
                        gen.manual_seed(seed * 1_000_003 + ep * 10_007 + t)
                        noise = torch.randn(1, plain.chunk, plain.max_action_dim, device="cuda", generator=gen)
                        images, state = obs(t)
                        kwargs = {} if engine.cfg.guidance is None else {"prev": prev, "delay": d, "end": horizon}
                        return engine(images, state, noise, **kwargs).float().cpu().clone()

                    row = {"episode": ep, "delay": delay, "replan": replan, "strategy": strategy}
                    row["horizon"] = _horizon_name(strategy, horizon)
                    if strategy == "sync":
                        out = run_sync(call, length, replan, delay)
                        row |= stream_metrics(out["wall"], out["switches"], scale)
                        row["tracking_rmse"] = tracking_rmse(out["executed"], target, scale)
                        row["paused_fraction"] = round(out["paused_fraction"], 4)
                        cmds = out["executed"]
                    else:
                        cmds, switches = run_async(
                            call, length, replan, delay, strategy != "naive", plain.normalize_actions
                        )
                        row |= stream_metrics(cmds, switches, scale)
                        row["tracking_rmse"] = tracking_rmse(cmds, target, scale)
                        row["paused_fraction"] = 0.0
                    rows.append(row)
                    if ep == trace_episode:
                        traces[f"{strategy}|d{delay}|s{replan}|h{row['horizon']}"] = cmds.tolist()
        traces["teleop"] = target.tolist() if ep == trace_episode else traces.get("teleop")
        print(f"episode {ep} done ({length} ticks)", flush=True)

    summary = []
    keys = ["switch_step", "switch_step_max", "other_step", "rms_jerk", "tracking_rmse", "paused_fraction"]
    for delay in delays:
        for replan in replans:
            for strategy, horizon in _variants(strategies, horizons):
                cell = (delay, replan, strategy, _horizon_name(strategy, horizon))
                sel = [r for r in rows if (r["delay"], r["replan"], r["strategy"], r["horizon"]) == cell]
                head = {"delay": delay, "replan": replan, "strategy": strategy, "horizon": cell[3]}
                summary.append(head | {k: _mean(sel, k) for k in keys})
    return {
        "checkpoint": checkpoint,
        "episodes": episodes,
        "fps": 30,
        "teleop_mean_step": round(teleop_step, 5),
        "units": "normalized by the per-joint std of the held-out teleop actions",
        "summary": summary,
        "rows": rows,
        "trace_episode": trace_episode,
        "traces": traces,
        "env": environment(),
    }


def build_parser(p: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = p or argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--repo-id", default=DEFAULT_REPO)
    p.add_argument("--episodes", type=int, nargs="*", default=HELD_OUT_EPISODES)
    p.add_argument("--delays", type=int, nargs="*", default=[1, 4])
    p.add_argument("--replans", type=int, nargs="*", default=[5, 10, 25])
    p.add_argument("--strategies", nargs="*", default=STRATEGIES, choices=STRATEGIES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trace-episode", type=int, default=HELD_OUT_EPISODES[1])
    p.add_argument(
        "--rtc-horizons",
        nargs="*",
        default=["leftover", "10"],
        help="where RTC's soft mask reaches zero: 'leftover' (whole overlap) or an index",
    )
    p.add_argument("--out", default="results/replay.json")
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    horizons = [None if h == "leftover" else int(h) for h in a.rtc_horizons]
    res = run(a.checkpoint, a.repo_id, a.episodes, a.delays, a.replans, a.strategies, a.seed, a.trace_episode, horizons)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))
    for r in res["summary"]:
        print(r)


if __name__ == "__main__":
    main()
