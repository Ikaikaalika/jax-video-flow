"""Tests for the DiT video backbone."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from jax_video_flow import flow
from jax_video_flow.model import build_model, timestep_embedding

# Small config that exercises every code path while staying fast on CPU.
CFG = dict(hidden_size=64, depth=2, num_heads=4, patch_size=4)
SHAPE = (2, 6, 32, 32, 1)  # (B, T, H, W, C)


def _init(dtype=jnp.float32):
    model = build_model(CFG, in_channels=SHAPE[-1], dtype=dtype)
    k = jr.PRNGKey(0)
    x = jr.normal(k, SHAPE)
    t = jr.uniform(jr.fold_in(k, 1), (SHAPE[0],))
    params = model.init(k, x, t)["params"]
    return model, params, x, t


def test_forward_shape_matches_input():
    model, params, x, t = _init()
    v = model.apply({"params": params}, x, t)
    assert v.shape == x.shape
    assert v.dtype == jnp.float32


def test_zero_initialization_outputs_zero_velocity():
    # adaLN-Zero + zero-init final projection => the model is the zero map at init,
    # the standard stable DiT initialization.
    model, params, x, t = _init()
    v = model.apply({"params": params}, x, t)
    assert float(jnp.max(jnp.abs(v))) == 0.0


def test_timestep_embedding_shape():
    emb = timestep_embedding(jnp.linspace(0, 1, 5), 64)
    assert emb.shape == (5, 64)
    assert bool(jnp.all(jnp.isfinite(emb)))


def test_patch_divisibility_is_validated():
    model = build_model(dict(**CFG, **{}), in_channels=1)
    bad = jr.normal(jr.PRNGKey(0), (1, 4, 30, 32, 1))  # 30 not divisible by patch_size 4
    with pytest.raises(ValueError, match="patch_size"):
        model.init(jr.PRNGKey(0), bad, jnp.zeros((1,)))


def test_gradients_are_finite_and_nonzero():
    model, params, x, _ = _init()
    apply_fn = lambda p, xx, tt: model.apply({"params": p}, xx, tt)
    loss, grads = jax.value_and_grad(
        lambda p: flow.flow_matching_loss(apply_fn, p, jr.PRNGKey(5), x)
    )(params)
    gnorm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree.leaves(grads)))
    assert bool(jnp.isfinite(loss)) and bool(jnp.isfinite(gnorm))
    assert float(gnorm) > 0.0


def test_bf16_compute_keeps_f32_params_and_finite_output():
    model, params, x, t = _init(dtype=jnp.bfloat16)
    assert jax.tree.leaves(params)[0].dtype == jnp.float32  # params stored in f32
    v = model.apply({"params": params}, x, t)
    assert bool(jnp.all(jnp.isfinite(v)))


@pytest.mark.slow
def test_can_overfit_single_batch():
    # The decisive architecture check: driving the loss down on one fixed batch.
    # The flow loss floors at the conditional variance of (x1 - x0), not zero, so we
    # assert a clear downward trend rather than convergence to zero.
    model = build_model(CFG, in_channels=SHAPE[-1])
    k = jr.PRNGKey(0)
    x1 = jnp.sin(jr.normal(k, SHAPE))
    params = model.init(k, x1, jr.uniform(k, (SHAPE[0],)))["params"]
    apply_fn = lambda p, xx, tt: model.apply({"params": p}, xx, tt)
    opt = optax.adam(3e-3)
    st = opt.init(params)

    @jax.jit
    def step(params, st, key):
        loss, g = jax.value_and_grad(
            lambda p: flow.flow_matching_loss(apply_fn, p, key, x1)
        )(params)
        upd, st = opt.update(g, st)
        return optax.apply_updates(params, upd), st, loss

    losses = []
    for i in range(200):
        params, st, loss = step(params, st, jr.fold_in(k, i))
        losses.append(float(loss))
    first = sum(losses[:20]) / 20
    last = sum(losses[-20:]) / 20
    assert last < 0.7 * first, f"no overfit: {first:.3f} -> {last:.3f}"
