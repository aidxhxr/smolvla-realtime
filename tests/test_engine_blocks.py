"""The engine's pure building blocks against the formulas lerobot 0.6 uses (copied inline so these run on
CPU without lerobot installed)."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from smolvla_rt.engine import (
    EngineConfig,
    apply_rope,
    attention,
    pixel_shuffle,
    prefix_mask,
    resize_with_pad,
    rope_tables,
    suffix_mask,
)


def lerobot_apply_rope(x, positions, max_wavelength=10_000):
    d_half = x.shape[-1] // 2
    dtype = x.dtype
    x = x.to(torch.float32)
    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = x.split(d_half, dim=-1)
    res = torch.empty_like(x)
    res[..., :d_half] = x1 * cos - x2 * sin
    res[..., d_half:] = x2 * cos + x1 * sin
    return res.to(dtype)


def lerobot_attention(mask, q, k, v, n_heads, n_kv, head_dim):
    b, lk = k.shape[:2]
    groups = n_heads // n_kv
    k = k[:, :, :, None, :].expand(b, lk, n_kv, groups, head_dim).reshape(b, lk, n_heads, head_dim)
    v = v[:, :, :, None, :].expand(b, lk, n_kv, groups, head_dim).reshape(b, lk, n_heads, head_dim)
    w = torch.matmul(q.to(torch.float32).transpose(1, 2), k.to(torch.float32).transpose(1, 2).transpose(2, 3))
    w *= head_dim**-0.5
    w = torch.where(mask[:, None], w, torch.finfo(torch.float32).min)
    p = torch.softmax(w, dim=-1).to(v.dtype)
    out = torch.matmul(p, v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
    return out.reshape(b, -1, n_heads * head_dim)


def make_att_2d_masks(pad_masks, att_masks):
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d & pad_2d


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_matches_lerobot(dtype):
    torch.manual_seed(0)
    x = torch.randn(2, 7, 3, 64).to(dtype)
    pos = torch.arange(7)[None].expand(2, -1) + torch.tensor([[0], [139]])
    cos, sin = rope_tables(pos, 64)
    assert torch.equal(apply_rope(x, cos, sin), lerobot_apply_rope(x, pos))


def test_eager_attention_matches_lerobot_and_sdpa():
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 9, 15, 64), torch.randn(1, 12, 5, 64), torch.randn(1, 12, 5, 64)
    mask = torch.rand(1, 9, 12) > 0.3
    mask[..., 0] = True  # every row attends somewhere
    ref = lerobot_attention(mask, q, k, v, 15, 5, 64)
    eager = attention(q, k, v, mask, 64**-0.5, "eager")
    sdpa = attention(q, k, v, mask, 64**-0.5, "sdpa")
    torch.testing.assert_close(eager, ref)
    torch.testing.assert_close(sdpa, ref, atol=1e-5, rtol=1e-5)


def test_prefix_mask_matches_att_2d_masks():
    p = 6
    att = torch.tensor([[0] * (p - 1) + [1]])
    ref = make_att_2d_masks(torch.ones(1, p, dtype=torch.bool), att)
    assert torch.equal(prefix_mask(p), ref)


def test_suffix_mask_matches_lerobot_denoise_mask():
    p, t = 5, 4
    prefix_pad = torch.ones(1, p, dtype=torch.bool)
    suffix = make_att_2d_masks(torch.ones(1, t, dtype=torch.bool), torch.ones(1, t))
    ref = torch.cat([prefix_pad[:, None, :].expand(1, t, p), suffix], dim=2)
    assert torch.equal(suffix_mask(p, t), ref)


def test_dropping_padded_prompt_tokens_leaves_real_tokens_unchanged():
    """The reference keeps padded prompt tokens and masks them; the engine drops them. Real tokens must see
    exactly the same keys, values and RoPE positions either way."""
    torch.manual_seed(1)
    n_img, n_lang, n_pad = 4, 3, 5
    pad = torch.tensor([[1] * n_img + [1] * n_lang + [0] * n_pad + [1]], dtype=torch.bool)
    att = torch.tensor([[0] * (n_img + n_lang + n_pad) + [1]])
    full_mask = make_att_2d_masks(pad, att)
    positions = torch.cumsum(pad, dim=1) - 1
    length = pad.shape[1]
    q, k, v = torch.randn(1, length, 15, 64), torch.randn(1, length, 5, 64), torch.randn(1, length, 5, 64)
    cos, sin = rope_tables(positions, 64)
    ref = lerobot_attention(full_mask, apply_rope(q, cos, sin), apply_rope(k, cos, sin), v, 15, 5, 64)

    keep = pad[0]
    qs, ks, vs = q[:, keep], k[:, keep], v[:, keep]
    p = int(keep.sum())
    cos_s, sin_s = rope_tables(torch.arange(p)[None], 64)
    out = attention(apply_rope(qs, cos_s, sin_s), apply_rope(ks, cos_s, sin_s), vs, prefix_mask(p), 64**-0.5, "eager")
    torch.testing.assert_close(out, ref[:, keep])


def test_resize_with_pad_pads_left_and_top():
    img = torch.rand(1, 3, 480, 640)
    out = resize_with_pad(img, 512, 512)
    assert out.shape == (1, 3, 512, 512)
    assert torch.all(out[:, :, :128] == 0)  # 480x640 -> 384x512, 128 rows of padding on top
    expected = F.interpolate(img, size=(384, 512), mode="bilinear", align_corners=False)
    torch.testing.assert_close(out[:, :, 128:], expected)
    assert resize_with_pad(out, 512, 512) is out


def hf_pixel_shuffle(x, scale_factor):
    bsz, seq, embed_dim = x.size()
    height = width = int(seq**0.5)
    x = x.view(bsz, height, width, embed_dim)
    x = x.view(bsz, height, int(width / scale_factor), embed_dim * scale_factor)
    x = x.permute(0, 2, 1, 3)
    x = x.reshape(bsz, int(width / scale_factor), int(height / scale_factor), embed_dim * (scale_factor**2))
    x = x.permute(0, 2, 1, 3)
    return x.reshape(bsz, int(seq / (scale_factor**2)), embed_dim * (scale_factor**2))


def test_pixel_shuffle_matches_smolvlm_connector():
    x = torch.randn(2, 1024, 8)
    assert torch.equal(pixel_shuffle(x, 4), hf_pixel_shuffle(x, 4))


def test_engine_config_validation():
    with pytest.raises(ValueError):
        EngineConfig(attention="flash")
    with pytest.raises(ValueError):
        EngineConfig(num_steps=0)
