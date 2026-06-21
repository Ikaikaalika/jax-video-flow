"""Tests for the evaluation metrics."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from jax_video_flow import eval as ev
from jax_video_flow.data import MovingMNIST
from jax_video_flow.model import build_model


def test_frechet_distance_zero_for_identical_sets():
    feats = np.random.default_rng(0).normal(size=(50, 12))
    assert ev.frechet_distance(feats, feats) == pytest.approx(0.0, abs=1e-4)


def test_frechet_distance_grows_with_mean_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(60, 12))
    near = ev.frechet_distance(a, a + 0.5)
    far = ev.frechet_distance(a, a + 3.0)
    assert 0 < near < far


def test_temporal_consistency_keys_and_signs(tmp_path):
    ds = MovingMNIST(num_frames=8, resolution=32, data_dir=tmp_path, allow_download=False)
    tc = ev.temporal_consistency(ds.sample_batch(8, step=0))
    assert set(tc) == {"motion_l1", "jerk_l1", "brightness_flicker", "pixel_mean", "pixel_std"}
    assert tc["motion_l1"] > 0 and tc["jerk_l1"] >= 0 and tc["pixel_std"] > 0


def test_evaluate_report_structure(tmp_path):
    ds = MovingMNIST(num_frames=8, resolution=32, data_dir=tmp_path, allow_download=False)
    model = build_model(dict(hidden_size=64, depth=2, num_heads=4, patch_size=4), in_channels=1)
    params = model.init(jr.PRNGKey(0), jnp.zeros((1, 8, 32, 32, 1)), jnp.zeros((1,)))["params"]
    rep = ev.evaluate(model, params, ds, num_samples=8, num_steps=6)
    assert {"real", "fake"} <= set(rep["temporal"])
    assert isinstance(rep["frechet_pixel"], float)
    assert rep["data_source"] == "synthetic"


def test_fvd_is_a_documented_hook():
    with pytest.raises(NotImplementedError, match="I3D"):
        ev.fvd(None, None)
