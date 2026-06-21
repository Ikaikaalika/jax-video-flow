"""Device-mesh helpers for data- and model-parallel training in JAX.

A single 2-D mesh (``data`` x ``model``) covers both the free Kaggle TPU v3-8
case and a rented multi-GPU box (RunPod / Modal) with *identical* code -- only
``jax.device_count()`` changes. Pure data parallelism is ``model_parallel=1``.

Example::

    mesh = make_mesh(model_parallel=1)            # 8 devices -> 8-way data
    batch = jax.device_put(batch, shard_batch(mesh))
    params = jax.device_put(params, replicate(mesh))
"""

from __future__ import annotations

import jax
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P


def make_mesh(model_parallel: int = 1, devices=None) -> Mesh:
    """Build a ``(data, model)`` device mesh.

    Args:
        model_parallel: size of the model-parallel axis. The data-parallel axis
            takes the remaining devices. With 8 devices, ``model_parallel=1``
            gives 8-way data parallelism; ``model_parallel=2`` gives a 4x2 mesh.
        devices: explicit device list to build the mesh over (defaults to all
            visible devices). Passing a subset -- e.g. ``jax.devices()[:n]`` --
            lets a strong-scaling sweep use 1/2/4/8 cores of a fixed TPU v3-8
            within a single process, where you can't relaunch with fewer cores.

    Returns:
        A :class:`jax.sharding.Mesh` with axis names ``("data", "model")``.
    """
    devs = list(devices) if devices is not None else jax.devices()
    n = len(devs)
    if n % model_parallel != 0:
        raise ValueError(f"{n} devices not divisible by model_parallel={model_parallel}")
    data_parallel = n // model_parallel
    mesh_devices = mesh_utils.create_device_mesh((data_parallel, model_parallel), devices=devs)
    return Mesh(mesh_devices, axis_names=("data", "model"))


def shard_batch(mesh: Mesh) -> NamedSharding:
    """Sharding for input batches: split the leading (batch) axis over ``data``."""
    return NamedSharding(mesh, P("data"))


def replicate(mesh: Mesh) -> NamedSharding:
    """Sharding for replicated arrays (e.g. params under pure data parallelism)."""
    return NamedSharding(mesh, P())
