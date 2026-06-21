"""Sampling and a gif gallery writer for trained video flow models.

``generate`` integrates the probability-flow ODE from Gaussian noise to a clip of
latents/pixels; ``save_grid_gif`` tiles a batch of clips into a single animated
gif for quick visual inspection. Both are used by the training loop's periodic
preview and by the standalone CLI::

    python -m jax_video_flow.sample --config configs/moving_mnist.yaml \\
        --ckpt outputs/checkpoints --step 1000 --out samples/grid.gif
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import imageio.v2 as imageio
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import rearrange

from . import flow

_SAMPLERS = {"euler": flow.euler_sample, "heun": flow.heun_sample}


def generate(model, params, dataset, num_samples=8, num_steps=50, sampler="heun", seed=0):
    """Sample ``num_samples`` clips from noise. Returns ``(N, T, H, W, C)`` in ~[-1, 1]."""
    res, frames, c = dataset.resolution, dataset.num_frames, dataset.channels
    x0 = jr.normal(jr.PRNGKey(seed), (num_samples, frames, res, res, c))
    apply_fn = lambda p, x, t: model.apply({"params": p}, x, t)
    samples = _SAMPLERS[sampler](apply_fn, params, x0, num_steps=num_steps)
    return np.asarray(samples)


def to_uint8(x: np.ndarray) -> np.ndarray:
    """Map clips in ``[-1, 1]`` to ``uint8`` ``[0, 255]``."""
    return (np.clip(x, -1.0, 1.0) * 0.5 + 0.5) * 255.0


def save_grid_gif(path, samples, fps: int = 8, nrow: int | None = None, pad: int = 2):
    """Tile ``(N, T, H, W, C)`` clips into a grid and write an animated gif."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.asarray(samples)
    N, T, H, W, C = samples.shape
    nrow = nrow or max(1, int(math.floor(math.sqrt(N))))
    ncol = math.ceil(N / nrow)

    vid = to_uint8(samples).astype(np.uint8)
    if nrow * ncol > N:  # pad the grid with black tiles
        vid = np.concatenate([vid, np.zeros((nrow * ncol - N, T, H, W, C), np.uint8)], axis=0)
    vid = np.pad(vid, ((0, 0), (0, 0), (pad, pad), (pad, pad), (0, 0)))

    frames = []
    for f in range(T):
        grid = rearrange(vid[:, f], "(r c) h w ch -> (r h) (c w) ch", r=nrow)
        frames.append(grid[..., 0] if C == 1 else grid)
    imageio.mimsave(path, frames, duration=1.0 / fps, loop=0)
    return path


def _load_for_sampling(config_path, ckpt_dir, step, allow_download):
    """Rebuild the model/dataset and restore params from a saved TrainState checkpoint."""
    from .data import build_dataset
    from .model import build_model
    from .train import create_train_state, load_config, make_optimizer, restore_checkpoint

    cfg = load_config(config_path)
    dataset = build_dataset(cfg, allow_download=allow_download)
    dtype = jnp.bfloat16 if cfg["train"].get("bf16", False) else jnp.float32
    model = build_model(cfg["model"], in_channels=dataset.channels, dtype=dtype)
    template = create_train_state(
        model, make_optimizer(cfg["train"]), jr.PRNGKey(0),
        (1, dataset.num_frames, dataset.resolution, dataset.resolution, 1),
    )
    state = restore_checkpoint(ckpt_dir, step, template)
    return cfg, model, dataset, state.params


def main():
    ap = argparse.ArgumentParser(description="Sample clips from a trained model.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True, help="checkpoint dir (parent of step_N)")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--out", default="samples/grid.gif")
    ap.add_argument("--num-samples", type=int, default=16)
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--sampler", choices=list(_SAMPLERS), default="heun")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    cfg, model, dataset, params = _load_for_sampling(
        args.config, args.ckpt, args.step, allow_download=not args.no_download
    )
    samples = generate(model, params, dataset, args.num_samples, args.num_steps, args.sampler)
    out = save_grid_gif(args.out, samples)
    print(f"wrote {out}  ({args.num_samples} samples, {args.sampler}, {args.num_steps} steps)")


if __name__ == "__main__":
    main()
