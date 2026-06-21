"""DiT backbone for video latents: patchify + factorized spatial/temporal attention.

The model operates on a tensor of latents shaped ``(B, T, H, W, C)`` and predicts a
velocity field of the *same* shape, which is exactly what the rectified-flow
objective in :mod:`jax_video_flow.flow` consumes (``apply_fn(params, x_t, t)``).

Design, following Peebles & Xie's DiT with the video-friendly factorization used by
most latent-video models:

* **Patchify.** Each frame is cut into ``patch_size``-square patches and linearly
  embedded to ``hidden_size`` tokens, giving a ``(B, T, S, D)`` token grid with
  ``S = (H/p)(W/p)`` spatial tokens per frame.
* **Factorized attention.** Every block runs *spatial* self-attention (within a
  frame, over the ``S`` tokens) followed by *temporal* self-attention (across the
  ``T`` frames, at each spatial location). Full 3-D attention is ``O((T·S)^2)``;
  the factorization is ``O(T·S^2 + S·T^2)`` and is the standard crux of video DiTs.
* **adaLN-Zero conditioning.** The flow time ``t`` is the only conditioning signal.
  It is embedded sinusoidally, passed through an MLP, and used to predict per-block
  shift/scale/gate vectors (DiT's adaptive LayerNorm). The gate and final
  projections are zero-initialized, so at init every block is the identity and the
  model outputs a zero velocity field -- the stable DiT initialization.

The module is plain Flax ``linen``. To plug it into the flow objective::

    model = build_model(cfg["model"], in_channels=1)
    params = model.init(key, x_sample, t_sample)["params"]
    apply_fn = lambda p, x, t: model.apply({"params": p}, x, t)
    loss = flow.flow_matching_loss(apply_fn, params, key, x1)
"""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
from einops import rearrange

Dtype = Any


def timestep_embedding(t: jax.Array, dim: int, max_period: float = 10_000.0) -> jax.Array:
    """Sinusoidal embedding of the flow time ``t`` in ``[0, 1]``.

    ``t`` is scaled into ``[0, 1000)`` before the usual transformer frequencies are
    applied, so the embedding spans a useful dynamic range. Returns ``(B, dim)``.
    """
    t = t.astype(jnp.float32) * 1000.0
    half = dim // 2
    freqs = jnp.exp(-jnp.log(max_period) * jnp.arange(half, dtype=jnp.float32) / half)
    args = t[:, None] * freqs[None, :]
    emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
    if dim % 2:  # pad odd dims with a zero column
        emb = jnp.concatenate([emb, jnp.zeros((emb.shape[0], 1), emb.dtype)], axis=-1)
    return emb


def _modulate(x: jax.Array, shift: jax.Array, scale: jax.Array) -> jax.Array:
    """adaLN modulation ``x * (1 + scale) + shift`` for ``(B, T, S, D)`` tokens.

    ``shift`` / ``scale`` are per-sample ``(B, D)`` and broadcast over ``T`` and ``S``.
    """
    shift = shift[:, None, None, :].astype(x.dtype)
    scale = scale[:, None, None, :].astype(x.dtype)
    return x * (1.0 + scale) + shift


def _gate(g: jax.Array, x: jax.Array) -> jax.Array:
    """Per-sample residual gate; ``g`` is ``(B, D)`` broadcast over ``(B, T, S, D)``."""
    return g[:, None, None, :].astype(x.dtype) * x


class Attention(nn.Module):
    """Multi-head self-attention over the second-to-last axis of ``(N, L, D)``."""

    dim: int
    num_heads: int
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        qkv = nn.Dense(3 * self.dim, dtype=self.dtype, name="qkv")(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q, k, v = (rearrange(z, "n l (h d) -> n h l d", h=self.num_heads) for z in (q, k, v))
        scale = (self.dim // self.num_heads) ** -0.5
        attn = jnp.einsum("nhqd,nhkd->nhqk", q, k) * scale
        attn = jax.nn.softmax(attn.astype(jnp.float32), axis=-1).astype(self.dtype)
        out = jnp.einsum("nhqk,nhkd->nhqd", attn, v)
        out = rearrange(out, "n h l d -> n l (h d)")
        return nn.Dense(self.dim, dtype=self.dtype, name="proj")(out)


class MLP(nn.Module):
    dim: int
    mult: int = 4
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = nn.Dense(self.dim * self.mult, dtype=self.dtype, name="fc1")(x)
        x = jax.nn.gelu(x)
        return nn.Dense(self.dim, dtype=self.dtype, name="fc2")(x)


class DiTBlock(nn.Module):
    """One DiT block: spatial attn -> temporal attn -> MLP, each adaLN-Zero gated."""

    dim: int
    num_heads: int
    mlp_mult: int = 4
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array, c: jax.Array) -> jax.Array:
        B, T, S, D = x.shape
        # adaLN-Zero: 9 modulation vectors (shift/scale/gate for spatial, temporal, mlp).
        # Zero-initialized -> the block is the identity at init.
        mod = nn.Dense(
            9 * self.dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            name="adaLN",
        )(jax.nn.silu(c))
        s_sh, s_sc, s_g, t_sh, t_sc, t_g, m_sh, m_sc, m_g = jnp.split(mod, 9, axis=-1)
        norm = lambda name: nn.LayerNorm(use_scale=False, use_bias=False, name=name)

        # Spatial self-attention: attend over the S tokens within each frame.
        h = _modulate(norm("norm_s")(x), s_sh, s_sc)
        h = rearrange(h, "b t s d -> (b t) s d")
        h = Attention(self.dim, self.num_heads, dtype=self.dtype, name="attn_s")(h)
        h = rearrange(h, "(b t) s d -> b t s d", b=B)
        x = x + _gate(s_g, h)

        # Temporal self-attention: attend over the T frames at each spatial location.
        h = _modulate(norm("norm_t")(x), t_sh, t_sc)
        h = rearrange(h, "b t s d -> (b s) t d")
        h = Attention(self.dim, self.num_heads, dtype=self.dtype, name="attn_t")(h)
        h = rearrange(h, "(b s) t d -> b t s d", b=B)
        x = x + _gate(t_g, h)

        # Position-wise MLP.
        h = _modulate(norm("norm_m")(x), m_sh, m_sc)
        h = MLP(self.dim, self.mlp_mult, dtype=self.dtype, name="mlp")(h)
        x = x + _gate(m_g, h)
        return x


class DiT(nn.Module):
    """Video diffusion transformer predicting a velocity field for flow matching.

    Call signature is ``(x, t) -> v`` where ``x`` is ``(B, T, H, W, C)`` latents and
    ``t`` is ``(B,)`` flow times in ``[0, 1]``; the output matches ``x``'s shape.
    """

    hidden_size: int = 384
    depth: int = 12
    num_heads: int = 6
    patch_size: int = 4
    in_channels: int = 1
    mlp_mult: int = 4
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
        B, T, H, W, C = x.shape
        p = self.patch_size
        if H % p or W % p:
            raise ValueError(f"resolution {H}x{W} not divisible by patch_size {p}")
        gh, gw = H // p, W // p
        S = gh * gw

        # Patchify each frame and linearly embed -> (B, T, S, D).
        tok = rearrange(x, "b t (gh ph) (gw pw) c -> b t (gh gw) (ph pw c)", ph=p, pw=p)
        tok = nn.Dense(self.hidden_size, dtype=self.dtype, name="patch_embed")(tok)

        # Factorized learned positional embeddings (spatial + temporal).
        pos_s = self.param("pos_spatial", nn.initializers.normal(0.02), (1, 1, S, self.hidden_size))
        pos_t = self.param("pos_temporal", nn.initializers.normal(0.02), (1, T, 1, self.hidden_size))
        tok = (tok + pos_s + pos_t).astype(self.dtype)

        # Time conditioning (computed in float32, then cast to the compute dtype).
        temb = timestep_embedding(t, self.hidden_size)
        c = nn.Dense(self.hidden_size, name="t_mlp_in")(temb)
        c = nn.Dense(self.hidden_size, name="t_mlp_out")(jax.nn.silu(c)).astype(self.dtype)

        for i in range(self.depth):
            tok = DiTBlock(
                self.hidden_size, self.num_heads, self.mlp_mult, self.dtype, name=f"block_{i}"
            )(tok, c)

        # Final adaLN-Zero + zero-initialized projection back to pixel/latent patches.
        shift, scale = jnp.split(
            nn.Dense(
                2 * self.hidden_size,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="final_adaLN",
            )(jax.nn.silu(c)),
            2,
            axis=-1,
        )
        tok = nn.LayerNorm(use_scale=False, use_bias=False, name="final_norm")(tok)
        tok = _modulate(tok, shift, scale)
        out = nn.Dense(
            p * p * C,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            dtype=self.dtype,
            name="final_proj",
        )(tok)
        v = rearrange(
            out, "b t (gh gw) (ph pw c) -> b t (gh ph) (gw pw) c", gh=gh, gw=gw, ph=p, pw=p, c=C
        )
        return v.astype(jnp.float32)


def build_model(model_cfg: dict, in_channels: int = 1, dtype: Dtype = jnp.float32) -> DiT:
    """Construct a :class:`DiT` from a config dict (the ``model:`` block of a YAML)."""
    return DiT(
        hidden_size=int(model_cfg["hidden_size"]),
        depth=int(model_cfg["depth"]),
        num_heads=int(model_cfg["num_heads"]),
        patch_size=int(model_cfg["patch_size"]),
        in_channels=in_channels,
        mlp_mult=int(model_cfg.get("mlp_mult", 4)),
        dtype=dtype,
    )
