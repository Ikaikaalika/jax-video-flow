# jax-video-flow

**A tiny latent video flow-matching model in JAX — built to be correct, readable, and sharded across TPUs and GPUs.**

[![CI](https://github.com/Ikaikaalika/jax-video-flow/actions/workflows/ci.yml/badge.svg)](https://github.com/Ikaikaalika/jax-video-flow/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![JAX](https://img.shields.io/badge/JAX-flow--matching-orange.svg)

> **Status: end-to-end and tested on CPU.** The full pipeline — DiT backbone,
> Moving-MNIST data, sharded training loop, ODE sampling, checkpointing,
> scaling benchmark, and temporal eval — runs and is covered by tests. The
> headline *TPU/GPU scaling numbers*, *FVD*, and the *writeup* need a real
> accelerator run; those are built as runnable harnesses and flagged below
> rather than faked. See [what runs today](#what-runs-today) and the
> [roadmap](#roadmap).

## What this is

A from-scratch, deliberately *small* **video generation** model that learns to
generate short clips by **flow matching** (rectified flow), with a
**diffusion-transformer (DiT)** backbone operating in **VAE latent space**.

The goal is not SOTA — it's a clean, honest implementation that:

- uses **flow matching** (SD3/Flux-style), not DDPM — fewer sampling steps and
  more stable training;
- runs the **same code on free TPUs and rented GPUs** through a single JAX
  device mesh;
- demonstrates **real multi-device sharding** (data-parallel → 2-D data×model)
  with strong-scaling numbers, not just "it ran";
- is **measured**, not just rendered — FVD + temporal metrics, not vibes.

## Why these choices

- **Flow matching / rectified flow** — a straight-line probability path
  `x_t = (1−t)·x0 + t·x1` with constant target velocity `v* = x1 − x0`. Simpler
  than DDPM, stable to train, and high-quality in few ODE steps.
- **DiT backbone** — transformers scale predictably and make factorized
  **spatial + temporal** attention (the crux of video) natural to express.
- **Latent space** — a frozen VAE shrinks 64px×16-frame clips ~8× per side, so
  the whole thing trains on a single GPU or a free TPU.

## Architecture

```
clip ──VAE.encode──▶ latents x1 ─┐
noise x0 ~ N(0,I) ───────────────┤  x_t = (1−t)·x0 + t·x1
                                 ▼
                    DiT v_θ(x_t, t)  ≈  v* = x1 − x0     (flow-matching loss)
                                 │
              sample: integrate dx/dt = v_θ(x,t), t: 0→1  (Euler/Heun)
                                 ▼
                    latents ──VAE.decode──▶ generated clip
```

## Repo structure

```
src/jax_video_flow/
  flow.py        # rectified-flow objective + Euler/Heun ODE samplers   [done]
  sharding.py    # (data, model) device-mesh helpers                    [done]
  model.py       # DiT backbone, adaLN-Zero, factorized space/time attn [done]
  data.py        # Moving-MNIST generator (+ offline synthetic fallback)[done]
  train.py       # sharded training loop, schedule, checkpointing       [done]
  sample.py      # ODE sampling + tiled gif gallery (+ CLI)             [done]
  benchmark.py   # strong-scaling harness + plot                        [done]
  eval.py        # temporal-consistency metrics + Frechet distance      [done]
configs/
  moving_mnist.yaml   # DiT-S width/depth (~45M params), the real run
  smoke.yaml          # tiny, trains in seconds — CI / quick checks
tests/             # pytest suite (flow, model, data, train, sharding, eval)
```

## Compute plan

Designed to run on **free** hardware first, then prove GPU scaling cheaply —
the JAX mesh code is identical across both:

- **Develop + 8-device scaling:** Kaggle **TPU v3-8** (free) — see
  **[docs/running-on-tpu.md](docs/running-on-tpu.md)** for a one-notebook run.
- **NVIDIA validation run:** RunPod **4×A100** (~$5/hr) or **Modal** (free
  monthly credits). The headline artifact is a strong-scaling plot
  (1→2→4→8 devices) for the *same* `jax.jit`-sharded code (GSPMD automatic
  partitioning) on both TPU and GPU. The draft writeup is in
  **[docs/WRITEUP.md](docs/WRITEUP.md)**.

## Quickstart

```bash
pip install -e ".[dev,viz]"        # CPU JAX + test/plot extras
# for accelerators, also install the matching JAX build:
#   TPU:  pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
#   CUDA: pip install -U "jax[cuda12]"

# train (tiny config trains in seconds on CPU; --no-download uses synthetic data)
python -m jax_video_flow.train --config configs/smoke.yaml --steps 500 \
    --sample-every 250 --ckpt-every 500

# sample a gif gallery from a checkpoint
python -m jax_video_flow.sample --config configs/smoke.yaml \
    --ckpt outputs/checkpoints --step 500 --out samples/grid.gif

# evaluate temporal consistency vs. real data
python -m jax_video_flow.eval --config configs/smoke.yaml \
    --ckpt outputs/checkpoints --step 500

# the real run:
python -m jax_video_flow.train --config configs/moving_mnist.yaml
```

The same training code runs on 1 device, N-way data parallelism, or a 2-D
`data × model` mesh — set `sharding.model_parallel` in the config. No GPU? You
can exercise the multi-device paths on CPU by faking devices:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=8 \
    python -m jax_video_flow.train --config configs/smoke.yaml --steps 50

# strong-scaling sweep + plot (simulated devices on any machine)
python -m jax_video_flow.benchmark --config configs/smoke.yaml \
    --sweep 1,2,4,8 --out outputs/scaling.json --plot outputs/scaling.png
```

## What runs today

| Component | Status | Notes |
|---|---|---|
| Flow-matching objective + Euler/Heun samplers | ✅ tested | |
| DiT backbone (adaLN-Zero, factorized attn) | ✅ tested | overfits a single batch |
| Moving-MNIST data | ✅ tested | real digits or offline synthetic fallback |
| Sharded training loop + checkpointing | ✅ tested | identical loss on 1 / 8-way DP / 4×2 mesh |
| ODE sampling → gif gallery | ✅ tested | |
| Temporal-consistency eval | ✅ tested | motion / jerk / flicker / Frechet proxy |
| Strong-scaling **numbers** | ⏳ harness ready | needs a real TPU/GPU run for meaningful speedup |
| **FVD** | ⏳ hook | Frechet machinery done; needs a pretrained I3D extractor |
| VAE latent caching | ⏳ hook | not needed at 64px Moving MNIST; pixel mode is the path |
| Writeup + ablation | ⏳ pending | depends on the accelerator run |

### Testing

```bash
pytest -m "not slow"   # fast unit tests
pytest                 # + overfit, training, and 8-device (simulated) checks
```

## Roadmap

- [x] Repo scaffold, flow-matching objective, sharding helpers
- [x] DiT backbone (patchify + factorized spatial/temporal attention)
- [x] Moving-MNIST dataset (real digits + offline synthetic fallback)
- [x] Single-device training loop + ODE sampling + checkpointing
- [x] Multi-device sharding: data-parallel, then 2-D (data×model) — CPU-verified
- [x] Strong-scaling benchmark harness (1→2→4→8) + plot
- [x] Temporal-consistency eval + sample gallery
- [ ] Strong-scaling numbers on a real TPU/GPU (harness ready)
- [ ] FVD (Frechet machinery done; needs a pretrained I3D extractor)
- [ ] VAE latent caching (hook in place; not needed at 64px)
- [ ] Writeup with one honest ablation (after the accelerator run)

## References

- Lipman et al. — *Flow Matching for Generative Modeling* (2023)
- Liu et al. — *Flow Straight and Fast: Rectified Flow* (2022)
- Peebles & Xie — *Scalable Diffusion Models with Transformers (DiT)* (2023)
- Esser et al. — *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3)* (2024)
- Rombach et al. — *High-Resolution Image Synthesis with Latent Diffusion Models* (2022)
- [JAX — Distributed arrays and automatic parallelization](https://jax.readthedocs.io/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html)

## License

MIT © 2026 Tyler Gee
