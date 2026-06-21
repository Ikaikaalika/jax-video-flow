"""Rectified-flow / conditional flow-matching objective and ODE sampler.

We use the linear interpolation path (rectified flow)::

    x_t = (1 - t) * x0 + t * x1,   x0 ~ N(0, I),   x1 ~ data

which has a constant target velocity ``v* = x1 - x0``. The model learns
``v_theta(x_t, t) ~= v*``. Sampling integrates the probability-flow ODE::

    dx/dt = v_theta(x, t)

from ``t = 0`` (pure noise) to ``t = 1`` (data). This is the SD3/Flux-style
flow-matching formulation, chosen over DDPM for its stability and small step
counts.

The functions here are model-agnostic: pass an ``apply_fn(params, x_t, t)`` that
returns a predicted velocity with the same shape as ``x_t``. For a Flax module
that is typically ``lambda p, x, t: model.apply({"params": p}, x, t)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def sample_timesteps(key: jax.Array, batch_size: int) -> jax.Array:
    """Uniform timesteps ``t`` in ``[0, 1)`` with shape ``(batch_size,)``."""
    return jax.random.uniform(key, (batch_size,))


def interpolate(x0: jax.Array, x1: jax.Array, t: jax.Array) -> jax.Array:
    """Linear path ``x_t = (1 - t) * x0 + t * x1``.

    ``t`` has shape ``(batch,)`` and is broadcast over the feature dimensions.
    """
    t = jnp.reshape(t, (t.shape[0],) + (1,) * (x1.ndim - 1))
    return (1.0 - t) * x0 + t * x1


def flow_matching_loss(apply_fn, params, key: jax.Array, x1: jax.Array) -> jax.Array:
    """Conditional flow-matching MSE loss for a velocity model.

    Args:
        apply_fn: callable ``(params, x_t, t) -> velocity`` (shape of ``x1``).
        params: model parameters passed through to ``apply_fn``.
        key: PRNG key; split internally for the noise and the timesteps.
        x1: batch of data samples (e.g. VAE latents), shape ``(B, ...)``.

    Returns:
        Scalar mean-squared error between predicted and target velocity.
    """
    k_noise, k_time = jax.random.split(key)
    x0 = jax.random.normal(k_noise, x1.shape)
    t = sample_timesteps(k_time, x1.shape[0])
    x_t = interpolate(x0, x1, t)
    target = x1 - x0
    pred = apply_fn(params, x_t, t)
    return jnp.mean((pred - target) ** 2)


def euler_sample(apply_fn, params, x0: jax.Array, num_steps: int = 50) -> jax.Array:
    """Integrate ``dx/dt = v_theta`` from ``t=0`` to ``t=1`` with Euler steps.

    Args:
        apply_fn: callable ``(params, x, t) -> velocity``.
        params: model parameters.
        x0: initial noise sample, shape ``(B, ...)``.
        num_steps: number of uniform Euler steps.

    Returns:
        The integrated sample at ``t = 1`` (same shape as ``x0``).
    """
    dt = 1.0 / num_steps

    def step(x, i):
        t = jnp.full((x.shape[0],), i * dt)
        v = apply_fn(params, x, t)
        return x + dt * v, None

    x1, _ = jax.lax.scan(step, x0, jnp.arange(num_steps, dtype=jnp.float32))
    return x1


def heun_sample(apply_fn, params, x0: jax.Array, num_steps: int = 50) -> jax.Array:
    """Integrate the flow ODE with Heun's method (2nd-order; two evals per step).

    More accurate than :func:`euler_sample` for the same step count -- it averages
    the velocity at the start and at the Euler-predicted end of each step. Like
    Euler, it is exact for a constant velocity field.
    """
    dt = 1.0 / num_steps

    def step(x, i):
        t0 = jnp.full((x.shape[0],), i * dt)
        t1 = jnp.full((x.shape[0],), (i + 1) * dt)
        v0 = apply_fn(params, x, t0)
        v1 = apply_fn(params, x + dt * v0, t1)  # predictor at the step's end
        return x + dt * 0.5 * (v0 + v1), None

    x1, _ = jax.lax.scan(step, x0, jnp.arange(num_steps, dtype=jnp.float32))
    return x1
