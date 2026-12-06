"""RTC weight schedules against lerobot 0.6.1's RTCProcessor (LINEAR schedule), copied inline."""

import pytest
import torch

from smolvla_rt.engine import EngineConfig, rtc_guidance_scale, rtc_prefix_weights


def lerobot_linear_weights(start, end, total):
    start = min(start, end)
    skip = max(total - end, 0)
    n = total - skip - start
    lin = torch.tensor([]) if end <= start or n <= 0 else torch.linspace(1, 0, n + 2)[1:-1]
    zeros = total - end
    if zeros > 0:
        lin = torch.cat([lin, torch.zeros(zeros)])
    ones = min(start, total)
    if ones > 0:
        lin = torch.cat([torch.ones(ones), lin])
    return lin


def lerobot_guidance_weight(time, max_w):
    tau = torch.as_tensor(1 - time)
    max_w = torch.as_tensor(max_w)
    sq = (1 - tau) ** 2
    inv_r2 = (sq + tau**2) / sq
    c = torch.nan_to_num((1 - tau) / tau, posinf=max_w)
    return float(torch.minimum(torch.nan_to_num(c * inv_r2, posinf=max_w), max_w))


@pytest.mark.parametrize("delay,end", [(0, 40), (1, 40), (4, 40), (4, 10), (10, 10), (12, 10), (3, 50)])
def test_prefix_weights_match_lerobot(delay, end):
    torch.testing.assert_close(rtc_prefix_weights(delay, end, 50), lerobot_linear_weights(delay, end, 50))


@pytest.mark.parametrize("steps", [1, 3, 5, 10])
def test_guidance_scale_matches_lerobot(steps):
    for k in range(steps):
        t = 1.0 + k * (-1.0 / steps)
        assert rtc_guidance_scale(t, 10.0) == pytest.approx(lerobot_guidance_weight(t, 10.0), rel=1e-6)


def test_vjp_guidance_cannot_be_compiled():
    with pytest.raises(ValueError):
        EngineConfig(guidance="vjp", compile=True)
    with pytest.raises(ValueError):
        EngineConfig(guidance="jacobian")
