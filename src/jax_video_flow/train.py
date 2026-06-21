"""Sharded training loop for the video flow-matching model.

The whole loop is written once and runs unchanged on 1 device, on an 8-way
data-parallel mesh, or on a 2-D ``data x model`` mesh -- only ``model_parallel``
in the config changes. We rely on JAX's GSPMD automatic partitioning: the train
step is a plain ``jax.jit`` with explicit input/output shardings, and XLA inserts
whatever collectives (gradient all-reduce over ``data``, all-gathers across
``model``) are needed to keep the result correct.

Sharding scheme (see :func:`state_sharding_like`):

* **Batch** -- leading axis split over the ``data`` mesh axis.
* **Parameters & optimizer state** -- replicated for pure data parallelism
  (``model_parallel == 1``); for ``model_parallel > 1`` each ≥2-D leaf has its
  last (feature) axis sharded over the ``model`` axis (FSDP-style), shrinking
  per-device memory. Scalars and shapes not divisible by the model axis stay
  replicated, which keeps the rule correct for any config.

Usage::

    python -m jax_video_flow.train --config configs/moving_mnist.yaml --steps 200
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import yaml
from flax.training import train_state
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from . import flow
from .data import build_dataset
from .model import build_model
from .sharding import make_mesh


def load_config(path: str | Path) -> dict:
    """Load a YAML config into a plain dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def make_optimizer(train_cfg: dict) -> optax.GradientTransformation:
    """AdamW with a warmup -> cosine-decay schedule and global-norm gradient clipping."""
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=float(train_cfg["lr"]),
        warmup_steps=int(train_cfg["warmup_steps"]),
        decay_steps=int(train_cfg["total_steps"]),
        end_value=float(train_cfg["lr"]) * 0.1,
    )
    return optax.chain(
        optax.clip_by_global_norm(float(train_cfg.get("grad_clip", 1.0))),
        optax.adamw(schedule, weight_decay=float(train_cfg.get("weight_decay", 0.0))),
    )


def create_train_state(model, optimizer, key, sample_shape) -> train_state.TrainState:
    """Initialize parameters from a sample input and wrap them in a TrainState."""
    x = jnp.zeros(sample_shape, jnp.float32)
    t = jnp.zeros((sample_shape[0],), jnp.float32)
    params = model.init(key, x, t)["params"]
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=optimizer)


def _leaf_spec(leaf, model_parallel: int) -> P:
    """PartitionSpec for one state leaf under the shape-based FSDP rule."""
    ndim = np.ndim(leaf)
    if model_parallel == 1 or ndim < 2 or np.shape(leaf)[-1] % model_parallel != 0:
        return P()  # replicate scalars, 1-D, and anything not divisible by the model axis
    return P(*([None] * (ndim - 1)), "model")  # shard the last (feature) axis over `model`


def state_sharding_like(state, mesh, model_parallel: int):
    """A pytree of NamedShardings matching ``state`` (params + opt_state + step)."""
    return jax.tree.map(lambda leaf: NamedSharding(mesh, _leaf_spec(leaf, model_parallel)), state)


def make_train_step(model_parallel: int):
    """Build the jitted train step (closes over the static ``model_parallel``)."""

    def train_step(state, batch, key):
        def loss_fn(params):
            apply_fn = lambda p, x, t: state.apply_fn({"params": p}, x, t)
            return flow.flow_matching_loss(apply_fn, params, key, batch)

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        return state.apply_gradients(grads=grads), loss

    return train_step


def train(
    cfg: dict,
    steps: int | None = None,
    out_dir: str | Path = "outputs",
    allow_download: bool = True,
    sample_every: int = 0,
    log_every: int = 20,
    ckpt_every: int = 0,
):
    """Run the training loop. Returns the final loss (handy for smoke tests)."""
    seed = int(cfg.get("seed", 0))
    train_cfg, model_cfg = cfg["train"], cfg["model"]
    total_steps = steps if steps is not None else int(train_cfg["total_steps"])
    model_parallel = int(cfg["sharding"]["model_parallel"])
    dtype = jnp.bfloat16 if train_cfg.get("bf16", False) else jnp.float32

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Data + model.
    dataset = build_dataset(cfg, allow_download=allow_download)
    model = build_model(model_cfg, in_channels=dataset.channels, dtype=dtype)
    res, frames = dataset.resolution, dataset.num_frames

    # Mesh + sharding. The per-step global batch is split over the data axis.
    mesh = make_mesh(model_parallel)
    data_parallel = mesh.shape["data"]
    batch_size = int(train_cfg["batch_size"])
    if batch_size % data_parallel:
        raise ValueError(f"batch_size {batch_size} not divisible by data axis {data_parallel}")
    batch_sharding = NamedSharding(mesh, P("data"))
    repl = NamedSharding(mesh, P())

    print(
        f"[setup] devices={jax.device_count()} mesh=(data={data_parallel}, model={model_parallel}) "
        f"data.source={dataset.source} dtype={dtype.__name__} clip={res}px x {frames}f"
    )

    # Initialize state on host, then place it under the state sharding.
    key = jr.PRNGKey(seed)
    key, init_key = jr.split(key)
    state = create_train_state(model, make_optimizer(train_cfg), init_key, (1, frames, res, res, 1))
    nparams = sum(p.size for p in jax.tree.leaves(state.params))
    sharding = state_sharding_like(state, mesh, model_parallel)
    state = jax.device_put(state, sharding)
    print(f"[setup] params={nparams:,}")

    train_step = jax.jit(
        make_train_step(model_parallel),
        in_shardings=(sharding, batch_sharding, repl),
        out_shardings=(sharding, repl),
        donate_argnums=0,
    )

    # Training loop.
    data_iter = dataset.batches(batch_size, base_seed=seed)
    t0 = time.time()
    last_loss = float("nan")
    for step in range(total_steps):
        batch = jax.device_put(jnp.asarray(next(data_iter)), batch_sharding)
        step_key = jax.device_put(jr.fold_in(key, step), repl)
        state, loss = train_step(state, batch, step_key)

        if step % log_every == 0 or step == total_steps - 1:
            last_loss = float(loss)
            rate = (step + 1) / (time.time() - t0)
            print(f"[step {step:6d}/{total_steps}] loss={last_loss:.4f}  {rate:5.1f} steps/s")
        if sample_every and (step + 1) % sample_every == 0:
            _write_preview(model, state.params, dataset, out_dir / f"sample_{step + 1:06d}.gif", cfg)
        if ckpt_every and (step + 1) % ckpt_every == 0:
            save_checkpoint(out_dir / "checkpoints", state, step + 1)

    if ckpt_every:
        save_checkpoint(out_dir / "checkpoints", state, total_steps)
    return last_loss


def _write_preview(model, params, dataset, path, cfg, n: int = 8):
    """Generate a small sample grid and write it as a gif (best-effort preview)."""
    from .sample import generate, save_grid_gif

    samples = generate(model, params, dataset, num_samples=n,
                       num_steps=int(cfg["sample"]["num_steps"]), seed=0)
    save_grid_gif(path, samples)
    print(f"[sample] wrote {path}")


# --- checkpointing ----------------------------------------------------------
# flax.serialization (msgpack) is synchronous and dependency-light, which is all a
# single host needs here. For multi-host / fully-sharded checkpoints, orbax is the
# drop-in upgrade (save/restore the same TrainState with sharding annotations).

def _ckpt_path(ckpt_dir, step: int) -> Path:
    return Path(ckpt_dir).absolute() / f"step_{step}.msgpack"


def save_checkpoint(ckpt_dir, state, step: int):
    from flax import serialization

    path = _ckpt_path(ckpt_dir, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialization.to_bytes(state))
    print(f"[ckpt] saved {path}")


def restore_checkpoint(ckpt_dir, step: int, template):
    """Restore a state pytree, using ``template`` (a same-structure state) for typing."""
    from flax import serialization

    return serialization.from_bytes(template, _ckpt_path(ckpt_dir, step).read_bytes())


def main():
    ap = argparse.ArgumentParser(description="Train the jax-video-flow model.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override train.total_steps")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--sample-every", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--no-download", action="store_true", help="force synthetic data (offline)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    train(
        cfg,
        steps=args.steps,
        out_dir=args.out,
        allow_download=not args.no_download,
        sample_every=args.sample_every,
        ckpt_every=args.ckpt_every,
    )


if __name__ == "__main__":
    main()
