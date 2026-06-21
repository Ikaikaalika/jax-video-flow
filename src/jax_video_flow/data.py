"""Moving-MNIST video data: bouncing digits, generated on the fly.

Moving MNIST (Srivastava et al., 2015) is the standard toy benchmark for video
prediction/generation: a few MNIST digits drift across a black frame and bounce
off the walls. Sequences are *generated*, not stored, so the model sees an
effectively infinite stream and can't memorize a fixed set.

This module is deliberately self-contained:

* If MNIST is available (cached locally, or downloadable from Google's CVDF
  mirror) we bounce real digits -- the classic, nice-looking benchmark.
* If the network is unavailable, we fall back to bouncing **synthetic blobs**
  through the *same* engine, so ``git clone && train`` works offline with zero
  data setup. ``dataset.source`` records which path was taken.

Frames are returned as ``(B, T, H, W, 1)`` float32 in ``[-1, 1]`` -- the range
the flow model trains in. A frozen-VAE latent path (``data.latent: true``) is a
documented future hook; at 64px Moving MNIST needs no VAE, so pixel mode is the
supported path today.
"""

from __future__ import annotations

import gzip
import struct
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

_MNIST_MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
_TRAIN_IMAGES = "train-images-idx3-ubyte.gz"


def _read_idx_images(raw: bytes) -> np.ndarray:
    """Parse the IDX3 ubyte image format into a ``(N, rows, cols)`` uint8 array."""
    magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"bad IDX magic {magic}")
    return np.frombuffer(raw[16:], np.uint8).reshape(n, rows, cols)


def load_mnist_digits(data_dir: str | Path = "data", allow_download: bool = True) -> np.ndarray:
    """Return MNIST training images as ``(N, 28, 28)`` uint8, caching the download.

    Raises :class:`RuntimeError` if the data is neither cached nor downloadable, so
    the caller can fall back to synthetic sprites.
    """
    data_dir = Path(data_dir)
    cache = data_dir / _TRAIN_IMAGES
    if not cache.exists():
        if not allow_download:
            raise RuntimeError(f"MNIST not cached at {cache} and downloads disabled")
        data_dir.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(_MNIST_MIRROR + _TRAIN_IMAGES, cache)  # noqa: S310
        except (urllib.error.URLError, OSError) as e:  # offline / blocked
            raise RuntimeError(f"could not download MNIST: {e}") from e
    with gzip.open(cache, "rb") as f:
        return _read_idx_images(f.read())


def _blob_sprites(size: int = 28, count: int = 6) -> np.ndarray:
    """Synthetic stand-in for MNIST: a few soft Gaussian blobs of varying width."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy = cx = (size - 1) / 2
    sprites = []
    for i in range(count):
        sigma = size * (0.16 + 0.06 * i / max(count - 1, 1))
        g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
        sprites.append((g / g.max() * 255).astype(np.uint8))
    return np.stack(sprites)


def _bounce_and_composite(
    rng: np.random.Generator,
    sprites: np.ndarray,
    batch: int,
    frames: int,
    resolution: int,
    num_objects: int,
    max_speed: float,
) -> np.ndarray:
    """Bounce ``num_objects`` sprites per sequence and max-composite them per frame.

    Returns ``(batch, frames, resolution, resolution)`` float32 in ``[-1, 1]``.
    """
    H = W = resolution
    sh, sw = sprites.shape[1:]
    if sh > H or sw > W:
        raise ValueError(f"sprite {sh}x{sw} larger than frame {H}x{W}")

    out = np.zeros((batch, frames, H, W), np.float32)
    idx = rng.integers(0, len(sprites), size=(batch, num_objects))
    # Continuous positions (top-left corner) and velocities, per object.
    pos = rng.uniform([0, 0], [H - sh, W - sw], size=(batch, num_objects, 2)).astype(np.float32)
    vel = rng.uniform(-max_speed, max_speed, size=(batch, num_objects, 2)).astype(np.float32)
    hi = np.array([H - sh, W - sw], np.float32)

    for f in range(frames):
        for b in range(batch):
            for o in range(num_objects):
                y, x = int(round(pos[b, o, 0])), int(round(pos[b, o, 1]))
                sprite = sprites[idx[b, o]].astype(np.float32) / 255.0
                patch = out[b, f, y : y + sh, x : x + sw]
                out[b, f, y : y + sh, x : x + sw] = np.maximum(patch, sprite)
        # Advance and reflect off the walls (mirror position, flip velocity).
        pos += vel
        under, over = pos < 0, pos > hi
        pos = np.where(under, -pos, pos)
        pos = np.where(over, 2 * hi - pos, pos)
        vel = np.where(under | over, -vel, vel)

    return out * 2.0 - 1.0  # [0, 1] -> [-1, 1]


class MovingMNIST:
    """On-the-fly Moving-MNIST generator yielding ``(B, T, H, W, 1)`` clips in [-1, 1]."""

    def __init__(
        self,
        num_frames: int = 16,
        resolution: int = 64,
        num_digits: int = 2,
        max_speed: float = 4.0,
        data_dir: str | Path = "data",
        allow_download: bool = True,
    ):
        self.num_frames = num_frames
        self.resolution = resolution
        self.num_digits = num_digits
        self.max_speed = max_speed
        try:
            self.sprites = load_mnist_digits(data_dir, allow_download=allow_download)
            self.source = "mnist"
        except RuntimeError:
            self.sprites = _blob_sprites()
            self.source = "synthetic"

    @property
    def channels(self) -> int:
        return 1

    def sample_batch(self, batch_size: int, step: int = 0, base_seed: int = 0) -> np.ndarray:
        """A reproducible batch for a given ``step`` (seeded by ``(base_seed, step)``)."""
        rng = np.random.default_rng((base_seed, step))
        clips = _bounce_and_composite(
            rng, self.sprites, batch_size, self.num_frames, self.resolution,
            self.num_digits, self.max_speed,
        )
        return clips[..., None]  # add channel axis

    def batches(self, batch_size: int, start_step: int = 0, base_seed: int = 0):
        """Infinite generator of batches, one per training step."""
        step = start_step
        while True:
            yield self.sample_batch(batch_size, step, base_seed)
            step += 1


def build_dataset(cfg: dict, data_dir: str | Path = "data", allow_download: bool = True) -> MovingMNIST:
    """Construct the dataset from the ``data:`` block of a config."""
    data_cfg = cfg["data"]
    if data_cfg.get("latent", False):
        raise NotImplementedError(
            "VAE latent caching is a future hook; set data.latent: false (pixel mode)."
        )
    return MovingMNIST(
        num_frames=int(data_cfg["num_frames"]),
        resolution=int(data_cfg["resolution"]),
        num_digits=int(data_cfg.get("num_digits", 2)),
        data_dir=data_dir,
        allow_download=allow_download,
    )
