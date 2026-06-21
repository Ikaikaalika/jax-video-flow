"""Tests for the rectified-flow objective and ODE sampler."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr

from jax_video_flow import flow


def test_interpolate_endpoints():
    k = jr.PRNGKey(0)
    x0 = jr.normal(k, (4, 3, 5))
    x1 = jr.normal(jr.fold_in(k, 1), (4, 3, 5))
    at0 = flow.interpolate(x0, x1, jnp.zeros((4,)))
    at1 = flow.interpolate(x0, x1, jnp.ones((4,)))
    assert jnp.allclose(at0, x0, atol=1e-6)
    assert jnp.allclose(at1, x1, atol=1e-6)


def test_interpolate_midpoint_is_mean():
    k = jr.PRNGKey(2)
    x0 = jr.normal(k, (2, 4))
    x1 = jr.normal(jr.fold_in(k, 1), (2, 4))
    mid = flow.interpolate(x0, x1, jnp.full((2,), 0.5))
    assert jnp.allclose(mid, 0.5 * (x0 + x1), atol=1e-6)


def test_sample_timesteps_range_and_shape():
    t = flow.sample_timesteps(jr.PRNGKey(3), 128)
    assert t.shape == (128,)
    assert float(t.min()) >= 0.0 and float(t.max()) < 1.0


def test_flow_matching_loss_scalar_and_nonneg():
    model = lambda p, x, t: x * p["w"]
    loss = flow.flow_matching_loss(model, {"w": jnp.float32(0.3)}, jr.PRNGKey(0), jr.normal(jr.PRNGKey(1), (8, 6)))
    assert loss.shape == ()
    assert float(loss) >= 0.0


def test_euler_sample_exact_for_constant_velocity():
    # With a constant velocity field v(x, t) = c, the ODE solution is x1 = x0 + c
    # (the integral of a constant over [0, 1]). Euler is exact here for any step count.
    c = 0.7
    apply_fn = lambda p, x, t: jnp.full_like(x, c)
    x0 = jr.normal(jr.PRNGKey(4), (3, 5))
    for steps in (1, 10, 50):
        x1 = flow.euler_sample(apply_fn, {}, x0, num_steps=steps)
        assert jnp.allclose(x1, x0 + c, atol=1e-5), f"failed at {steps} steps"
