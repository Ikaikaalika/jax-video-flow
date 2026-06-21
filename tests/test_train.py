"""Tests for the training loop: optimizer schedule, learning, and checkpointing."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from jax_video_flow.data import MovingMNIST
from jax_video_flow.model import build_model
from jax_video_flow.train import (
    create_train_state,
    make_optimizer,
    make_train_step,
    restore_checkpoint,
    save_checkpoint,
)

CFG = dict(hidden_size=64, depth=2, num_heads=4, patch_size=4)
SAMPLE_SHAPE = (4, 6, 32, 32, 1)


def _state(key=0):
    model = build_model(CFG, in_channels=1)
    tx = make_optimizer(dict(lr=1e-3, warmup_steps=5, total_steps=100))
    return model, create_train_state(model, tx, jr.PRNGKey(key), (1, *SAMPLE_SHAPE[1:]))


def test_optimizer_warmup_then_decay():
    # The optimizer uses a warmup -> cosine-decay schedule: lr ramps from 0 to the
    # peak over warmup_steps, then decays. Verify that shape on the bare schedule.
    import optax

    s = optax.warmup_cosine_decay_schedule(0.0, 1.0, 10, 100, 0.1)
    assert float(s(0)) < float(s(10))
    assert float(s(10)) == pytest.approx(1.0, abs=1e-6)
    assert float(s(100)) < float(s(10))


def test_create_train_state_has_params_and_zero_step():
    _, state = _state()
    assert int(state.step) == 0
    assert sum(p.size for p in jax.tree.leaves(state.params)) > 0


@pytest.mark.slow
def test_training_reduces_loss(tmp_path):
    model, state = _state()
    step_fn = jax.jit(make_train_step(model_parallel=1))
    ds = MovingMNIST(num_frames=6, resolution=32, data_dir=tmp_path, allow_download=False)
    key = jr.PRNGKey(0)
    losses = []
    for i in range(60):
        batch = jnp.asarray(ds.sample_batch(SAMPLE_SHAPE[0], step=i))
        state, loss = step_fn(state, batch, jr.fold_in(key, i))
        losses.append(float(loss))
    first = sum(losses[:20]) / 20
    last = sum(losses[-20:]) / 20
    assert last < first, f"loss did not decrease: {first:.3f} -> {last:.3f}"


def test_checkpoint_roundtrip(tmp_path):
    model, state = _state(key=0)
    state = state.replace(params=jax.tree.map(lambda x: x + 0.5, state.params), step=7)
    save_checkpoint(tmp_path, state, step=7)

    _, template = _state(key=99)  # different init
    restored = restore_checkpoint(tmp_path, step=7, template=template)
    saved_leaves = jax.tree.leaves(state.params)
    restored_leaves = jax.tree.leaves(restored.params)
    assert all(jnp.allclose(a, b) for a, b in zip(saved_leaves, restored_leaves))
    assert int(restored.step) == 7
