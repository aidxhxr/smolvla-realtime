import math

import pytest
import torch

from smolvla_rt.metrics import ChunkErrorAccumulator, chunk_sq_errors, latency_summary, rms


def test_latency_summary_uses_nearest_rank_percentiles():
    s = latency_summary([float(x) for x in range(1, 101)])
    assert s["n"] == 100
    assert s["p50_ms"] == 50 and s["p90_ms"] == 90 and s["p99_ms"] == 99 and s["max_ms"] == 100
    assert s["mean_ms"] == pytest.approx(50.5)
    with pytest.raises(ValueError):
        latency_summary([])


def test_padded_steps_never_count():
    pred, target = torch.zeros(4, 2), torch.ones(4, 2)
    is_pad = torch.tensor([False, False, True, True])
    sq = chunk_sq_errors(pred, target, is_pad)
    assert sq[:2].sum() == 4 and sq[2:].sum() == 0


def test_accumulator_pools_valid_steps_per_joint_then_averages_joints():
    acc = ChunkErrorAccumulator()
    acc.add(torch.zeros(3, 2), torch.tensor([[1.0, 2.0]] * 3))  # joint errors 1 and 4
    acc.add(torch.zeros(3, 2), torch.tensor([[3.0, 0.0]] * 3), torch.tensor([False, True, True]))
    r = acc.result()
    # joint 0: (1+1+1+9)/4 = 3; joint 1: (4+4+4+0)/4 = 3
    assert r["mse_per_joint"] == [3.0, 3.0] and r["mse"] == pytest.approx(3.0)
    assert r["mse_per_step"][1] == pytest.approx(2.5)  # only the first chunk is valid at step 1
    assert r["frames"] == 2


def test_rms():
    assert rms(torch.zeros(4), torch.full((4,), 2.0)) == pytest.approx(2.0)
    assert math.isclose(rms(torch.ones(3), torch.ones(3)), 0.0)
