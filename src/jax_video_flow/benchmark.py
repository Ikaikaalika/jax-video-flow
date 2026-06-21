"""Strong-scaling benchmark for the sharded training step.

Measures sustained training throughput (steps/s and clips/s) for a fixed global
batch as the device count grows -- the repo's headline scaling artifact. The
*same* ``train_step`` is timed; only the mesh changes.

Two ways to vary the device count:

* **Real hardware** -- run once per machine/visible-device count (e.g. limit GPUs
  with ``CUDA_VISIBLE_DEVICES``); each run appends to the results JSON.
* **Simulation (any machine)** -- ``--sweep 1,2,4,8`` re-runs the benchmark in a
  subprocess per count with ``--xla_force_host_platform_device_count``. This makes
  the harness runnable in CI, but CPU has no real parallelism, so simulated
  numbers show overhead, *not* speedup. Read real speedup off TPU/GPU.

::

    # real devices:
    python -m jax_video_flow.benchmark --config configs/moving_mnist.yaml --steps 50
    # simulated sweep + plot:
    python -m jax_video_flow.benchmark --config configs/moving_mnist.yaml \\
        --sweep 1,2,4,8 --out outputs/scaling.json --plot outputs/scaling.png
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from .model import build_model
from .sharding import make_mesh
from .train import create_train_state, load_config, make_optimizer, make_train_step, state_sharding_like


def benchmark_step(cfg: dict, steps: int = 50, warmup: int = 10, n_devices: int | None = None) -> dict:
    """Time the jitted train step on the visible devices (or the first ``n_devices``).

    Data generation is excluded: one batch is reused across steps so the
    measurement reflects step *compute*, not host-side data loading. ``n_devices``
    builds the mesh over a device *subset* for an in-process scaling sweep on a
    fixed accelerator (e.g. 1/2/4/8 cores of a TPU v3-8).
    """
    train_cfg, model_cfg = cfg["train"], cfg["model"]
    model_parallel = int(cfg["sharding"]["model_parallel"])
    dtype = jnp.bfloat16 if train_cfg.get("bf16", False) else jnp.float32
    res = int(cfg["data"]["resolution"])
    frames = int(cfg["data"]["num_frames"])
    batch_size = int(train_cfg["batch_size"])

    devs = jax.devices()[:n_devices] if n_devices else None
    mesh = make_mesh(model_parallel, devices=devs)
    data_parallel = mesh.shape["data"]
    n_mesh = data_parallel * model_parallel
    if batch_size % data_parallel:
        raise ValueError(f"batch_size {batch_size} not divisible by data axis {data_parallel}")

    model = build_model(model_cfg, in_channels=1, dtype=dtype)
    state = create_train_state(
        model, make_optimizer(train_cfg), jr.PRNGKey(0), (1, frames, res, res, 1)
    )
    sharding = state_sharding_like(state, mesh, model_parallel)
    state = jax.device_put(state, sharding)

    batch_sharding = NamedSharding(mesh, P("data"))
    repl = NamedSharding(mesh, P())
    batch = jax.device_put(jr.normal(jr.PRNGKey(1), (batch_size, frames, res, res, 1)), batch_sharding)

    step_fn = jax.jit(
        make_train_step(model_parallel),
        in_shardings=(sharding, batch_sharding, repl),
        out_shardings=(sharding, repl),
        donate_argnums=0,
    )

    for i in range(warmup):  # compile + warm caches
        state, loss = step_fn(state, batch, jax.device_put(jr.fold_in(jr.PRNGKey(2), i), repl))
    jax.block_until_ready(loss)

    t0 = time.perf_counter()
    for i in range(steps):
        state, loss = step_fn(state, batch, jax.device_put(jr.fold_in(jr.PRNGKey(3), i), repl))
    jax.block_until_ready(loss)
    elapsed = time.perf_counter() - t0

    steps_per_s = steps / elapsed
    return {
        "devices": int(n_mesh),
        "data_parallel": int(data_parallel),
        "model_parallel": model_parallel,
        "batch_size": batch_size,
        "steps": steps,
        "steps_per_s": round(steps_per_s, 4),
        "clips_per_s": round(steps_per_s * batch_size, 2),
        "platform": jax.devices()[0].platform,
        "dtype": dtype.__name__,
    }


def run_subset_sweep(cfg: dict, device_counts, steps: int, warmup: int) -> list[dict]:
    """In-process sweep over device *subsets* -- for a real accelerator (TPU/GPU).

    Use this on a fixed multi-core device (e.g. a TPU v3-8) where you can't
    relaunch the process with fewer cores; each entry uses the first ``n`` devices.
    """
    available = jax.device_count()
    results = []
    for n in device_counts:
        if n > available:
            print(f"[sweep] skip devices={n} (only {available} visible)")
            continue
        res = benchmark_step(cfg, steps=steps, warmup=warmup, n_devices=n)
        results.append(res)
        print(f"[sweep] devices={res['devices']:2d}  {res['steps_per_s']:7.2f} steps/s  "
              f"{res['clips_per_s']:8.1f} clips/s")
    return results


def run_sweep(config_path: str, device_counts, steps: int, warmup: int) -> list[dict]:
    """Re-run the benchmark in a subprocess per *simulated* device count (CPU)."""
    results = []
    for n in device_counts:
        env = {**os.environ, "XLA_FLAGS": f"--xla_force_host_platform_device_count={n}"}
        script = (
            "import json;from jax_video_flow.benchmark import benchmark_step;"
            "from jax_video_flow.train import load_config;"
            f"print('RESULT', json.dumps(benchmark_step(load_config({config_path!r}),"
            f"steps={steps},warmup={warmup})))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=600
        )
        if proc.returncode != 0:
            raise RuntimeError(f"sweep n={n} failed:\n{proc.stderr[-1500:]}")
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")][-1]
        res = json.loads(line[len("RESULT "):])
        results.append(res)
        print(f"[sweep] devices={res['devices']:2d}  {res['steps_per_s']:7.2f} steps/s  "
              f"{res['clips_per_s']:8.1f} clips/s")
    return results


def plot_scaling(results: list[dict], out_png: str | Path):
    """Plot measured throughput vs an ideal-linear reference."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = sorted(results, key=lambda r: r["devices"])
    devs = [r["devices"] for r in results]
    sps = [r["steps_per_s"] for r in results]
    ideal = [sps[0] * d / devs[0] for d in devs]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(devs, sps, "o-", label="measured")
    ax.plot(devs, ideal, "k--", alpha=0.5, label="ideal linear")
    ax.set(xlabel="devices", ylabel="steps / s", title="Strong scaling (fixed global batch)")
    ax.set_xticks(devs)
    ax.legend()
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    print(f"[plot] wrote {out_png}")


def main():
    ap = argparse.ArgumentParser(description="Strong-scaling benchmark.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--sweep", default=None,
                    help="CPU: simulated device counts via subprocess, e.g. 1,2,4,8")
    ap.add_argument("--device-sweep", default=None,
                    help="accelerator: in-process sweep over device subsets, e.g. 1,2,4,8")
    ap.add_argument("--out", default=None, help="write results JSON here")
    ap.add_argument("--plot", default=None, help="write a scaling PNG here (implies a sweep)")
    args = ap.parse_args()

    if args.device_sweep:
        counts = [int(x) for x in args.device_sweep.split(",")]
        results = run_subset_sweep(load_config(args.config), counts, args.steps, args.warmup)
    elif args.sweep:
        counts = [int(x) for x in args.sweep.split(",")]
        results = run_sweep(args.config, counts, args.steps, args.warmup)
    else:
        results = [benchmark_step(load_config(args.config), args.steps, args.warmup)]
        print(json.dumps(results[0], indent=2))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"[out] wrote {args.out}")
    if args.plot:
        plot_scaling(results, args.plot)


if __name__ == "__main__":
    main()
