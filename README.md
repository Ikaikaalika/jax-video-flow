# jax-video-flow

**A tiny latent video flow-matching model in JAX — built to be correct, readable, and sharded across TPUs and GPUs.**

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![JAX](https://img.shields.io/badge/JAX-flow--matching-orange.svg)

> **Status: scaffolding — building in the open.** The flow-matching objective
> and the device-mesh utilities are in and correct; the DiT backbone, data
> pipeline, training loop, and eval land next. See the [roadmap](#roadmap).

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

## Architecture (planned)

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
  flow.py        # rectified-flow objective + ODE sampler        [done]
  sharding.py    # (data, model) device-mesh helpers             [done]
  model.py       # DiT backbone, factorized space/time attention [next]
  data.py        # VAE latent caching + Moving-MNIST/toy data    [next]
  train.py       # sharded training loop + checkpointing         [next]
configs/
  moving_mnist.yaml
```

## Compute plan

Designed to run on **free** hardware first, then prove GPU scaling cheaply —
the JAX mesh code is identical across both:

- **Develop + 8-device scaling:** Kaggle **TPU v3-8** (free).
- **NVIDIA validation run:** RunPod **4×A100** (~$5/hr) or **Modal** (free
  monthly credits). The headline artifact is a strong-scaling plot
  (1→2→4→8 devices) for the *same* `shard_map` code on both TPU and GPU.

## Quickstart (planned)

```bash
pip install -e .
# pick the JAX build for your hardware:
#   TPU:  pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
#   CUDA: pip install -U "jax[cuda12]"

python -m jax_video_flow.train --config configs/moving_mnist.yaml
```

## Roadmap

- [x] Repo scaffold, flow-matching objective, sharding helpers
- [ ] DiT backbone (patchify + factorized spatial/temporal attention)
- [ ] VAE latent caching + Moving MNIST / bouncing-balls dataset
- [ ] Single-device training loop + ODE sampling
- [ ] Multi-device sharding: data-parallel, then 2-D (data×model)
- [ ] Strong-scaling benchmark (1→2→4→8) + plot
- [ ] FVD + temporal-consistency eval, sample gallery
- [ ] Writeup with one honest ablation

## References

- Lipman et al. — *Flow Matching for Generative Modeling* (2023)
- Liu et al. — *Flow Straight and Fast: Rectified Flow* (2022)
- Peebles & Xie — *Scalable Diffusion Models with Transformers (DiT)* (2023)
- Esser et al. — *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3)* (2024)
- Rombach et al. — *High-Resolution Image Synthesis with Latent Diffusion Models* (2022)
- [JAX — Distributed arrays and automatic parallelization](https://jax.readthedocs.io/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html)

## License

MIT © 2026 Tyler Gee
