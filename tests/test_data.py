"""Tests for the Moving-MNIST data pipeline (synthetic mode, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from jax_video_flow.data import MovingMNIST, build_dataset


def _synthetic(tmp_path, **kw):
    # Empty data_dir + downloads disabled => guaranteed synthetic, no network.
    return MovingMNIST(data_dir=tmp_path, allow_download=False, **kw)


def test_falls_back_to_synthetic_offline(tmp_path):
    ds = _synthetic(tmp_path)
    assert ds.source == "synthetic"


def test_batch_shape_dtype_and_range(tmp_path):
    ds = _synthetic(tmp_path, num_frames=8, resolution=32, num_digits=2)
    b = ds.sample_batch(4, step=0)
    assert b.shape == (4, 8, 32, 32, 1)
    assert b.dtype == np.float32
    assert b.min() >= -1.0 - 1e-4 and b.max() <= 1.0 + 1e-4
    assert np.all(np.isfinite(b))


def test_is_deterministic_per_step(tmp_path):
    ds = _synthetic(tmp_path, resolution=32)
    assert np.array_equal(ds.sample_batch(4, step=3), ds.sample_batch(4, step=3))


def test_distinct_steps_differ(tmp_path):
    ds = _synthetic(tmp_path, resolution=32)
    assert not np.array_equal(ds.sample_batch(4, step=0), ds.sample_batch(4, step=1))


def test_has_temporal_motion(tmp_path):
    ds = _synthetic(tmp_path, num_frames=8, resolution=32)
    b = ds.sample_batch(4, step=0)
    assert not np.allclose(b[:, 0], b[:, 1])


def test_batches_generator_yields_shapes(tmp_path):
    ds = _synthetic(tmp_path, num_frames=6, resolution=32)
    it = ds.batches(batch_size=2)
    shapes = [next(it).shape for _ in range(3)]
    assert all(s == (2, 6, 32, 32, 1) for s in shapes)


def test_build_dataset_rejects_latent_mode(tmp_path):
    cfg = {"data": {"name": "moving_mnist", "num_frames": 8, "resolution": 32, "latent": True}}
    with pytest.raises(NotImplementedError, match="latent"):
        build_dataset(cfg, data_dir=tmp_path, allow_download=False)
