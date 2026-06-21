"""Tests for the device mesh and the sharding rules.

Mesh-shape and partition-spec logic are pure and run in-process. The genuine
multi-device behaviour (8 simulated CPU devices, data-parallel vs 2-D) is checked
in a subprocess, because JAX fixes its device count at startup from ``XLA_FLAGS``.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from jax_video_flow.sharding import make_mesh, replicate, shard_batch
from jax_video_flow.train import _leaf_spec


def test_make_mesh_default_is_all_data_parallel():
    mesh = make_mesh(model_parallel=1)
    assert mesh.axis_names == ("data", "model")
    assert mesh.shape["model"] == 1
    assert mesh.shape["data"] * mesh.shape["model"] == len(mesh.devices.flatten())


def test_make_mesh_rejects_indivisible_model_parallel():
    import jax

    bad = jax.device_count() + 1  # never divides the device count
    with pytest.raises(ValueError, match="not divisible"):
        make_mesh(model_parallel=bad)


def test_make_mesh_over_device_subset():
    import jax

    mesh = make_mesh(model_parallel=1, devices=jax.devices()[:1])
    assert mesh.shape["data"] == 1 and mesh.shape["model"] == 1


def test_batch_and_replicate_specs():
    mesh = make_mesh(model_parallel=1)
    assert shard_batch(mesh).spec == P("data")
    assert replicate(mesh).spec == P()


@pytest.mark.parametrize(
    "shape, mp, expected",
    [
        ((), 2, P()),            # scalar (e.g. step counter) -> replicated
        ((384,), 2, P()),        # 1-D (bias / norm) -> replicated
        ((16, 64), 1, P()),      # model_parallel == 1 -> always replicated
        ((16, 64), 2, P(None, "model")),   # 2-D, last axis divisible -> sharded
        ((16, 65), 2, P()),      # last axis not divisible -> replicated (safe)
        ((4, 8, 64), 2, P(None, None, "model")),  # rank-3 shards last axis
    ],
)
def test_leaf_spec_rule(shape, mp, expected):
    leaf = np.zeros(shape, np.float32) if shape else np.float32(0.0)
    assert _leaf_spec(leaf, mp) == expected


# --- real multi-device run (8 simulated CPU devices) ------------------------

_MULTIDEVICE_SCRIPT = textwrap.dedent(
    """
    from jax_video_flow.train import train
    cfg = dict(seed=0,
      data=dict(name='moving_mnist', num_frames=6, resolution=32, num_digits=2, latent=False),
      model=dict(hidden_size=64, depth=2, num_heads=4, patch_size=4),
      train=dict(batch_size=16, lr=5e-4, warmup_steps=5, total_steps=20, bf16=False),
      sharding=dict(model_parallel=MP), sample=dict(num_steps=10, cfg_scale=1.0))
    final = train(cfg, steps=20, out_dir='/tmp/jvf_md', allow_download=False, log_every=100)
    print('FINAL', repr(final))
    """
)


def _run_multidevice(model_parallel: int) -> float:
    env = {"XLA_FLAGS": "--xla_force_host_platform_device_count=8"}
    import os

    full_env = {**os.environ, **env}
    script = _MULTIDEVICE_SCRIPT.replace("MP", str(model_parallel))
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=full_env, timeout=300
    )
    assert proc.returncode == 0, f"mp={model_parallel} failed:\n{proc.stderr[-2000:]}"
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("FINAL")][-1]
    return float(line.split()[1].strip("'"))


@pytest.mark.slow
def test_data_parallel_and_2d_give_identical_loss():
    # GSPMD makes the math invariant to partitioning, so 8-way data-parallel and a
    # 4x2 data x model mesh must produce the *same* loss from identical code.
    loss_dp = _run_multidevice(model_parallel=1)
    loss_2d = _run_multidevice(model_parallel=2)
    assert loss_dp == pytest.approx(loss_2d, rel=1e-4), f"dp={loss_dp} vs 2d={loss_2d}"
