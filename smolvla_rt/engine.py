"""Static-shape inference engine for SmolVLA.

lerobot runs SmolVLA's flow-matching sampler as eager PyTorch. Every denoising step builds its
timestep and attention mask as new host tensors (pageable host-to-device copies, which synchronise
the stream), appends the action tokens to a ``DynamicCache`` and crops them off again, and launches
a few hundred small kernels. At batch size 1 the GPU mostly waits: on an RTX 5090 one 50-action
chunk takes about 110 ms of wall time for about 30 ms of GPU work.

This module computes the same function for a fixed camera set, task string and step count:

- The prompt is tokenized and embedded once, and its padding tokens are dropped. In the reference
  they are masked out of every attention and do not shift the positions of real tokens, so the
  remaining tokens see identical inputs.
- Attention masks, RoPE tables and the sinusoidal timestep embedding of every denoising step are
  built once, on the device.
- The VLM prefix K/V are plain tensors. The action expert's cross-attention layers project that
  prefix with their own K/V weights; the result does not depend on the noisy actions, so it is
  computed once per chunk instead of once per denoising step.
- The last VLM layer only contributes its K/V to the cache, so its attention output and MLP are
  skipped.
- Nothing reads a value back to the host, so the whole path from camera frames and joint state to
  an unnormalized action chunk is captured as one CUDA graph and replayed.

Weights are shared with the lerobot policy. Linear and conv weights get bf16 copies (what bf16
autocast computes with); norm parameters and every activation keep the dtype they have in lerobot
under bf16 autocast, including the vision tower's fp32 residual stream. Outputs therefore match the
reference up to bf16 rounding and kernel accumulation order; ``smolvla_rt.parity`` measures by how
much.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

BF16 = torch.bfloat16


@dataclass
class EngineConfig:
    num_steps: int | None = None  # denoising steps; None keeps the checkpoint's value
    attention: str = "sdpa"  # "sdpa" (fused kernels) or "eager" (lerobot's fp32-softmax math)
    hoist_cross_kv: bool = True  # project the prefix K/V for cross-attention once per chunk
    cuda_graph: bool = True
    compile: bool = False  # torch.compile the forward pass (Inductor) before graph capture
    compile_mode: str = "max-autotune-no-cudagraphs"  # the engine captures its own graph
    # Real-time chunking: steer each new chunk toward the unexecuted part of the previous one.
    # "vjp" is lerobot's RTC guidance (a vector-Jacobian product through the expert every step);
    # "identity" drops the Jacobian (d x1 / d x_t ~ I), which needs no backward pass.
    guidance: str | None = None
    max_guidance_weight: float = 10.0

    def __post_init__(self):
        if self.attention not in ("sdpa", "eager"):
            raise ValueError(f"attention must be 'sdpa' or 'eager', got {self.attention!r}")
        if self.num_steps is not None and self.num_steps < 1:
            raise ValueError("num_steps must be at least 1")
        if self.guidance not in (None, "vjp", "identity"):
            raise ValueError(f"guidance must be None, 'vjp' or 'identity', got {self.guidance!r}")
        if self.guidance == "vjp" and self.compile:
            raise ValueError("torch.compile cannot trace the autograd call in vjp guidance; use cuda_graph only")


# --------------------------------------------------------------------------------------------
# Pure building blocks (no lerobot imports; unit-tested on CPU)
# --------------------------------------------------------------------------------------------


def rope_tables(positions: Tensor, head_dim: int, max_wavelength: float = 10_000.0) -> tuple[Tensor, Tensor]:
    """cos/sin tables for SmolVLA's rotate-half RoPE: (B, L) positions -> two (B, L, 1, D/2) float32."""
    d_half = head_dim // 2
    freq_exponents = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32, device=positions.device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :]
    radians = radians[..., None, :]
    return torch.cos(radians), torch.sin(radians)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate (B, L, H, D) by precomputed tables, in float32, returning x's dtype (as lerobot does)."""
    dtype = x.dtype
    x = x.to(torch.float32)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


def attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None, scale: float, mode: str) -> Tensor:
    """Grouped-query attention. q (B, Lq, H, D); k, v (B, Lk, Hkv, D); mask (B|1, Lq, Lk) bool with
    True = may attend, or None. Returns (B, Lq, H*D).

    ``eager`` reproduces lerobot's SmolVLA attention: logits and softmax in float32, probabilities cast
    to the value dtype. ``sdpa`` hands the same problem to ``F.scaled_dot_product_attention``.
    """
    b, lq, h, d = q.shape
    hkv = k.shape[2]
    if mode == "sdpa":
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=None if mask is None else mask[:, None],
            scale=scale,
            enable_gqa=hkv != h,
        )
        return out.transpose(1, 2).reshape(b, lq, h * d)
    groups = h // hkv
    k = k.repeat_interleave(groups, dim=2)
    v = v.repeat_interleave(groups, dim=2)
    logits = torch.matmul(q.to(torch.float32).transpose(1, 2), k.to(torch.float32).permute(0, 2, 3, 1)) * scale
    if mask is not None:
        logits = torch.where(mask[:, None], logits, torch.finfo(torch.float32).min)
    probs = torch.softmax(logits, dim=-1).to(v.dtype)
    out = torch.matmul(probs, v.transpose(1, 2))
    return out.transpose(1, 2).reshape(b, lq, h * d)


def prefix_mask(prefix_len: int, device=None) -> Tensor:
    """Image and language tokens attend to each other but not to the trailing state token; the state
    token attends to everything. (1, P, P) bool."""
    mask = torch.ones(1, prefix_len, prefix_len, dtype=torch.bool, device=device)
    mask[:, : prefix_len - 1, prefix_len - 1] = False
    return mask


def suffix_mask(prefix_len: int, chunk: int, device=None) -> Tensor:
    """Action tokens see the whole prefix and attend causally among themselves. (1, T, P+T) bool."""
    causal = torch.ones(chunk, chunk, dtype=torch.bool, device=device).tril()
    full = torch.ones(chunk, prefix_len, dtype=torch.bool, device=device)
    return torch.cat([full, causal], dim=1)[None]


def resize_with_pad(img: Tensor, height: int, width: int) -> Tensor:
    """(B, C, h, w) float -> (B, C, height, width): aspect-preserving bilinear resize, zero padding on the
    left and top (SmolVLA's convention)."""
    cur_h, cur_w = img.shape[2:]
    if cur_h == height and cur_w == width:
        return img
    ratio = max(cur_w / width, cur_h / height)
    new_h, new_w = int(cur_h / ratio), int(cur_w / ratio)
    img = F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)
    return F.pad(img, (max(0, width - new_w), 0, max(0, height - new_h), 0), value=0.0)


def rtc_prefix_weights(delay: int, end: int, total: int) -> Tensor:
    """lerobot's LINEAR RTC schedule: weight 1 on the ``delay`` actions that will run before the new chunk
    arrives, a linear ramp down to 0 up to ``end`` (the overlap with the previous chunk), 0 after. (total,)"""
    delay = max(0, min(delay, end, total))
    end = min(end, total)
    ramp = torch.linspace(1, 0, end - delay + 2)[1:-1] if end > delay else torch.zeros(0)
    return torch.cat([torch.ones(delay), ramp, torch.zeros(total - end)])


def rtc_guidance_scale(time: float, max_weight: float) -> float:
    """lerobot's RTC guidance weight at sampler time ``time`` (1 = noise, 0 = actions)."""
    tau = 1.0 - time
    if tau <= 0.0:
        return max_weight
    c = (1.0 - tau) / tau
    inv_r2 = ((1.0 - tau) ** 2 + tau**2) / (1.0 - tau) ** 2 if tau < 1.0 else math.inf
    return min(c * inv_r2, max_weight) if math.isfinite(c * inv_r2) else max_weight


def pixel_shuffle(x: Tensor, scale: int) -> Tensor:
    """SmolVLM's connector shuffle: (B, N, C) -> (B, N / scale^2, C * scale^2)."""
    bsz, seq, dim = x.shape
    side = int(seq**0.5)
    x = x.view(bsz, side, side, dim)
    x = x.view(bsz, side, side // scale, dim * scale)
    x = x.permute(0, 2, 1, 3)
    x = x.reshape(bsz, side // scale, side // scale, dim * scale * scale)
    x = x.permute(0, 2, 1, 3)
    return x.reshape(bsz, seq // (scale * scale), dim * scale * scale)


# --------------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------------


def _bf16(t: Tensor | None) -> Tensor | None:
    return None if t is None else t.detach().to(BF16).contiguous()


class SmolVLAEngine:
    """Observation-to-chunk inference for one SmolVLA policy, camera set and task.

    Call with ``images`` (n_cameras, 3, H, W) uint8 in the policy's camera order, ``state`` (state_dim,)
    in raw robot units and optionally ``noise`` (1, chunk_size, max_action_dim); returns the
    (chunk_size, action_dim) unnormalized action chunk on the device. The returned tensor is the
    engine's output buffer when a CUDA graph is used: copy it before the next call if you keep it.
    """

    def __init__(self, policy, task_tokens: Tensor, stats: dict[str, Tensor], cfg: EngineConfig | None = None):
        cfg = cfg or EngineConfig()
        self.cfg = cfg
        pc = policy.config
        model = policy.model
        vwe = model.vlm_with_expert
        if vwe.attention_mode != "cross_attn" or pc.add_image_special_tokens:
            raise NotImplementedError("engine supports SmolVLA's cross_attn layout without image special tokens")
        if vwe.num_expert_layers != vwe.num_vlm_layers:
            raise NotImplementedError("engine assumes one expert layer per VLM layer")

        self.device = next(policy.parameters()).device
        dev = self.device
        self.num_steps = cfg.num_steps or pc.num_steps
        self.chunk = pc.chunk_size
        self.max_action_dim = pc.max_action_dim
        self.max_state_dim = pc.max_state_dim
        self.action_dim = pc.output_features["action"].shape[0]
        self.state_dim = pc.input_features["observation.state"].shape[0]
        self.camera_keys = list(pc.image_features)
        shapes = {tuple(pc.input_features[k].shape) for k in self.camera_keys}
        if len(shapes) != 1:
            raise NotImplementedError(f"engine batches cameras and needs one frame shape, got {shapes}")
        self.frame_shape = shapes.pop()  # (3, H, W)
        self.resize_w, self.resize_h = pc.resize_imgs_with_padding

        text_cfg = vwe.config.text_config
        self.n_heads = text_cfg.num_attention_heads
        self.n_kv = text_cfg.num_key_value_heads
        self.head_dim = text_cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.self_every = vwe.self_attn_every_n_layers

        # ---- vision tower and connector (fp32 weights in lerobot; autocast computes their GEMMs in bf16)
        vm = vwe.get_vlm_model().vision_model
        emb = vm.embeddings
        self.patch_w, self.patch_b = _bf16(emb.patch_embedding.weight), _bf16(emb.patch_embedding.bias)
        self.patch_size = emb.patch_size
        n_patches = (self.resize_h // self.patch_size) * (self.resize_w // self.patch_size)
        self.pos_emb = emb.position_embedding.weight[:n_patches].detach()  # positions 0..N-1 for full frames
        vcfg = vm.config
        self.v_heads = vcfg.num_attention_heads
        self.v_head_dim = vcfg.hidden_size // vcfg.num_attention_heads
        self.v_layers = []
        for layer in vm.encoder.layers:
            a = layer.self_attn
            self.v_layers.append(
                dict(
                    ln1=layer.layer_norm1,
                    ln2=layer.layer_norm2,
                    qkv_w=_bf16(torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight])),
                    qkv_b=_bf16(torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias])),
                    o_w=_bf16(a.out_proj.weight),
                    o_b=_bf16(a.out_proj.bias),
                    fc1_w=_bf16(layer.mlp.fc1.weight),
                    fc1_b=_bf16(layer.mlp.fc1.bias),
                    fc2_w=_bf16(layer.mlp.fc2.weight),
                    fc2_b=_bf16(layer.mlp.fc2.bias),
                    act=layer.mlp.activation_fn,
                )
            )
        self.v_post_ln = vm.post_layernorm
        connector = vwe.get_vlm_model().connector
        self.shuffle = connector.scale_factor
        self.connector_w = _bf16(connector.modality_projection.proj.weight)
        self.img_scale = torch.tensor(self.connector_w.shape[0] ** 0.5, dtype=BF16, device=dev)

        # ---- VLM text layers (bf16 already) and the action expert
        self.vlm_layers = list(vwe.get_vlm_model().text_model.layers)
        self.expert_layers = list(vwe.lm_expert.layers)
        self.expert_norm = vwe.lm_expert.norm
        # cross-attention K/V projections are fp32 nn.Linear in lerobot: keep bf16 copies
        self.cross_kv = {}
        for i, layer in enumerate(self.expert_layers):
            if not self._is_self_attn(i):
                a = layer.self_attn
                k, v = a.k_proj, a.v_proj
                self.cross_kv[i] = (_bf16(k.weight), _bf16(k.bias), _bf16(v.weight), _bf16(v.bias))

        self.state_w, self.state_b = _bf16(model.state_proj.weight), _bf16(model.state_proj.bias)
        self.in_w, self.in_b = _bf16(model.action_in_proj.weight), _bf16(model.action_in_proj.bias)
        self.out_w, self.out_b = _bf16(model.action_out_proj.weight), _bf16(model.action_out_proj.bias)
        self.tin_w, self.tin_b = _bf16(model.action_time_mlp_in.weight), _bf16(model.action_time_mlp_in.bias)
        self.tout_w, self.tout_b = _bf16(model.action_time_mlp_out.weight), _bf16(model.action_time_mlp_out.bias)

        # ---- constants for this task and step count
        with torch.no_grad():
            tokens = task_tokens.to(dev).view(1, -1)
            lang = vwe.embed_language_tokens(tokens)
            self.lang_emb = (lang * math.sqrt(lang.shape[-1])).to(BF16)  # (1, L, 960)
        n_img_tokens = n_patches // (self.shuffle**2)
        self.prefix_len = len(self.camera_keys) * n_img_tokens + self.lang_emb.shape[1] + 1
        p = self.prefix_len
        self.mask_prefix = prefix_mask(p, dev)
        self.mask_suffix = suffix_mask(p, self.chunk, dev)
        self.rope_prefix = rope_tables(torch.arange(p, device=dev)[None], self.head_dim)
        self.rope_self = rope_tables(p + torch.arange(self.chunk, device=dev)[None], self.head_dim)
        self.rope_cross = rope_tables(torch.arange(self.chunk, device=dev)[None], self.head_dim)

        from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding

        self.dt = -1.0 / self.num_steps
        times = []
        for step in range(self.num_steps):
            t = torch.tensor(1.0 + step * self.dt, dtype=torch.float32, device=dev).expand(1)
            te = create_sinusoidal_pos_embedding(t, vwe.expert_hidden_size, pc.min_period, pc.max_period, device=dev)
            times.append(te.to(BF16)[:, None, :])  # (1, 1, expert_hidden)
        self.time_emb = times

        self.state_mean = stats["state_mean"].to(dev, torch.float32).view(1, -1)
        self.state_std = stats["state_std"].to(dev, torch.float32).view(1, -1)
        self.action_mean = stats["action_mean"].to(dev, torch.float32).view(1, -1)
        self.action_std = stats["action_std"].to(dev, torch.float32).view(1, -1)
        self.eps = float(stats.get("eps", 1e-8))

        # ---- static I/O buffers
        n_cam = len(self.camera_keys)
        self.images_buf = torch.zeros(n_cam, *self.frame_shape, dtype=torch.uint8, device=dev)
        self.state_buf = torch.zeros(1, self.state_dim, dtype=torch.float32, device=dev)
        self.noise_buf = torch.zeros(1, self.chunk, self.max_action_dim, dtype=torch.float32, device=dev)
        self.prev_buf = torch.zeros_like(self.noise_buf)  # previous chunk, normalized, aligned to this one
        self.weight_buf = torch.zeros(1, self.chunk, 1, dtype=torch.float32, device=dev)
        self.guidance_scale = [
            rtc_guidance_scale(1.0 + step * self.dt, cfg.max_guidance_weight) for step in range(self.num_steps)
        ]
        self.graph = None
        self.out_buf = None
        self._fn = self._forward if cfg.guidance is None else self._forward_guided
        if cfg.compile:
            self._fn = torch.compile(self._fn, mode=cfg.compile_mode, fullgraph=True, dynamic=False)
        if cfg.cuda_graph:
            if dev.type != "cuda":
                raise ValueError("cuda_graph needs a CUDA device")
            self._capture()

    def _is_self_attn(self, layer_idx: int) -> bool:
        return self.self_every > 0 and layer_idx % self.self_every == 0

    # ---------------------------------------------------------------- forward pieces
    def embed_images(self, images_u8: Tensor) -> Tensor:
        """(n_cam, 3, H, W) uint8 -> (1, n_cam * tokens_per_image, 960) bf16."""
        x = images_u8.to(torch.float32) / 255.0
        x = resize_with_pad(x, self.resize_h, self.resize_w) * 2.0 - 1.0
        x = F.conv2d(x.to(BF16), self.patch_w, self.patch_b, stride=self.patch_size)
        h = x.flatten(2).transpose(1, 2) + self.pos_emb  # bf16 + fp32 -> fp32 residual stream
        n, length, dim = h.shape
        for lw in self.v_layers:
            y = lw["ln1"](h).to(BF16)
            qkv = F.linear(y, lw["qkv_w"], lw["qkv_b"]).view(n, length, 3, self.v_heads, self.v_head_dim)
            q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
            a = F.scaled_dot_product_attention(q, k, v, scale=self.v_head_dim**-0.5)
            a = a.transpose(1, 2).reshape(n, length, dim)
            h = h + F.linear(a, lw["o_w"], lw["o_b"])
            y = lw["ln2"](h).to(BF16)
            h = h + F.linear(lw["act"](F.linear(y, lw["fc1_w"], lw["fc1_b"])), lw["fc2_w"], lw["fc2_b"])
        h = self.v_post_ln(h)
        h = F.linear(pixel_shuffle(h, self.shuffle).to(BF16), self.connector_w)  # (n_cam, tokens, 960)
        return (h * self.img_scale).reshape(1, -1, h.shape[-1])

    def prefix_kv(self, img_emb: Tensor, state_norm: Tensor) -> tuple[list[Tensor], list[Tensor]]:
        state = F.pad(state_norm, (0, self.max_state_dim - state_norm.shape[-1]))
        state_emb = F.linear(state.to(BF16), self.state_w, self.state_b)[:, None]
        h = torch.cat([img_emb, self.lang_emb, state_emb], dim=1)
        b, p, _ = h.shape
        cos, sin = self.rope_prefix
        keys, values = [], []
        last = len(self.vlm_layers) - 1
        for i, layer in enumerate(self.vlm_layers):
            a = layer.self_attn
            y = layer.input_layernorm(h)
            q = apply_rope(a.q_proj(y).view(b, p, -1, self.head_dim), cos, sin)
            k = apply_rope(a.k_proj(y).view(b, p, -1, self.head_dim), cos, sin)
            v = a.v_proj(y).view(b, p, -1, self.head_dim)
            keys.append(k)
            values.append(v)
            if i == last:
                break  # only this layer's K/V are ever read
            h = h + a.o_proj(attention(q, k, v, self.mask_prefix, self.scale, self.cfg.attention))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return keys, values

    def cross_kv_proj(self, keys: list[Tensor], values: list[Tensor]) -> dict[int, tuple[Tensor, Tensor]]:
        """The expert's own K/V projections of the cached prefix, for every cross-attention layer."""
        return {i: self._cross_one(i, keys, values) for i in self.cross_kv}

    def _cross_one(self, i: int, keys: list[Tensor], values: list[Tensor]) -> tuple[Tensor, Tensor]:
        kw, kb, vw, vb = self.cross_kv[i]
        k, v = keys[i], values[i]
        b, p = k.shape[:2]
        return (
            F.linear(k.reshape(b, p, -1), kw, kb).view(b, p, -1, self.head_dim),
            F.linear(v.reshape(b, p, -1), vw, vb).view(b, p, -1, self.head_dim),
        )

    def velocity(self, x_t: Tensor, step: int, keys, values, cross) -> Tensor:
        """One evaluation of the action expert: (1, T, max_action_dim) fp32 -> velocity in bf16."""
        a = F.linear(x_t.to(BF16), self.in_w, self.in_b)
        t = self.time_emb[step].expand_as(a)
        h = F.linear(F.silu(F.linear(torch.cat([a, t], dim=2), self.tin_w, self.tin_b)), self.tout_w, self.tout_b)
        b, n, _ = h.shape
        for i, layer in enumerate(self.expert_layers):
            att = layer.self_attn
            y = layer.input_layernorm(h)
            q = att.q_proj(y).view(b, n, -1, self.head_dim)
            if self._is_self_attn(i):
                cos, sin = self.rope_self
                q = apply_rope(q, cos, sin)
                k = apply_rope(att.k_proj(y).view(b, n, -1, self.head_dim), cos, sin)
                v = att.v_proj(y).view(b, n, -1, self.head_dim)
                k = torch.cat([keys[i], k], dim=1)
                v = torch.cat([values[i], v], dim=1)
                o = attention(q, k, v, self.mask_suffix, self.scale, self.cfg.attention)
            else:
                cos, sin = self.rope_cross
                q = apply_rope(q, cos, sin)
                k, v = cross[i] if cross is not None else self._cross_one(i, keys, values)
                o = attention(q, k, v, None, self.scale, self.cfg.attention)
            h = h + att.o_proj(o)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = self.expert_norm(h)
        return F.linear(h, self.out_w, self.out_b)  # bf16, as under autocast

    def _context(self, images_u8: Tensor, state: Tensor):
        state_norm = (state - self.state_mean) / (self.state_std + self.eps)
        keys, values = self.prefix_kv(self.embed_images(images_u8), state_norm)
        cross = self.cross_kv_proj(keys, values) if self.cfg.hoist_cross_kv else None
        return keys, values, cross

    def _forward(self, images_u8: Tensor, state: Tensor, noise: Tensor) -> Tensor:
        keys, values, cross = self._context(images_u8, state)
        x_t = noise
        for step in range(self.num_steps):
            x_t = x_t + self.dt * self.velocity(x_t, step, keys, values, cross)
        actions = x_t[0, :, : self.action_dim]
        return actions * self.action_std + self.action_mean

    def _forward_guided(self, images_u8: Tensor, state: Tensor, noise: Tensor) -> Tensor:
        """Sampling with RTC guidance toward ``prev_buf`` where ``weight_buf`` is non-zero (lerobot's
        RTCProcessor.denoise_step, with the Jacobian either backpropagated or taken as the identity)."""
        with torch.no_grad():
            keys, values, cross = self._context(images_u8, state)
        prev, weights = self.prev_buf, self.weight_buf
        x_t = noise
        for step in range(self.num_steps):
            time = 1.0 + step * self.dt
            if self.cfg.guidance == "vjp":
                with torch.enable_grad():
                    x = x_t.detach().requires_grad_(True)
                    v = self.velocity(x, step, keys, values, cross)
                    x1 = x - time * v
                    err = ((prev - x1) * weights).detach()
                    correction = torch.autograd.grad(x1, x, err)[0]
                v = v.detach()
            else:
                v = self.velocity(x_t, step, keys, values, cross)
                correction = (prev - (x_t - time * v)) * weights
            x_t = x_t + self.dt * (v - self.guidance_scale[step] * correction)
        actions = x_t[0, :, : self.action_dim].detach()
        return actions * self.action_std + self.action_mean

    def normalize_actions(self, actions: Tensor) -> Tensor:
        """Raw (T, action_dim) actions back to the model's normalized units (inverse of the output step)."""
        return (actions.to(self.device, torch.float32) - self.action_mean) / self.action_std

    # ---------------------------------------------------------------- graph capture and calls
    def _grad_mode(self):
        # vjp guidance needs autograd, which inference-mode tensors cannot take part in
        return torch.no_grad() if self.cfg.guidance == "vjp" else torch.inference_mode()

    def _capture(self, warmup: int = 3) -> None:
        with self._grad_mode():
            self.noise_buf.normal_()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(warmup):
                    self._fn(self.images_buf, self.state_buf, self.noise_buf)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out_buf = self._fn(self.images_buf, self.state_buf, self.noise_buf)
        torch.cuda.synchronize()

    def __call__(
        self,
        images: Tensor,
        state: Tensor,
        noise: Tensor | None = None,
        prev: Tensor | None = None,
        delay: int = 0,
        end: int | None = None,
    ) -> Tensor:
        """``prev`` (optional, guidance engines only): the previous chunk's normalized actions aligned so
        that ``prev[i]`` is what it would command at this chunk's step ``i``; ``delay`` is how many of
        those will execute before this chunk is ready, ``end`` how far to keep steering (default: all
        of ``prev``)."""
        with self._grad_mode():
            self.images_buf.copy_(images, non_blocking=True)
            self.state_buf.copy_(state.view(1, -1), non_blocking=True)
            if noise is None:
                self.noise_buf.normal_()
            else:
                self.noise_buf.copy_(noise.view_as(self.noise_buf), non_blocking=True)
            if self.cfg.guidance is not None:
                self._set_guidance(prev, delay, end)
            elif prev is not None:
                raise ValueError("this engine was built without guidance; pass EngineConfig(guidance=...)")
            if self.graph is not None:
                self.graph.replay()
                return self.out_buf
            return self._fn(self.images_buf, self.state_buf, self.noise_buf)

    def _set_guidance(self, prev: Tensor | None, delay: int, end: int | None) -> None:
        self.prev_buf.zero_()
        if prev is None or len(prev) == 0:
            self.weight_buf.zero_()
            return
        n = min(len(prev), self.chunk)
        self.prev_buf[0, :n, : prev.shape[-1]].copy_(prev[:n], non_blocking=True)
        w = rtc_prefix_weights(delay, n if end is None else min(end, n), self.chunk)
        self.weight_buf.copy_(w.view(1, -1, 1), non_blocking=True)
