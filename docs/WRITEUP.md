# jax-video-flow: a tiny, sharded video flow-matching model

> **Draft.** Method and setup are final; every number marked _TODO_ is filled
> from a single Kaggle TPU v3-8 run (see [running-on-tpu.md](running-on-tpu.md)).
> Nothing here is reported until it's measured.

## TL;DR

A from-scratch video generator that learns short clips by **rectified flow** with
a **DiT** backbone, written so the *same* code runs on 1 device or a 2-D
`data × model` mesh. The aim is a correct, readable, honestly-measured baseline —
not SOTA.

## Method

**Rectified flow.** With noise `x0 ~ N(0, I)` and data `x1`, take the straight
path `x_t = (1−t)·x0 + t·x1`, whose target velocity is the constant `v* = x1 − x0`.
The model `v_θ(x_t, t)` regresses it under an MSE loss; sampling integrates
`dx/dt = v_θ` from `t=0→1`. Chosen over DDPM for stable training and few-step
sampling. (`flow.py`)

**Backbone.** A DiT over patchified frames. Each block applies **factorized
attention** — spatial self-attention within a frame, then temporal self-attention
across frames — which turns the `O((T·S)²)` cost of full 3-D attention into
`O(T·S² + S·T²)`. Time conditioning is **adaLN-Zero**: `t` is embedded and
predicts per-block shift/scale/gate, with gates and the output projection
zero-initialized so the network starts as the identity (zero velocity). (`model.py`)

**Sharding.** One `jax.jit` train step with explicit `NamedSharding`s. The batch
is split over the `data` axis; parameters are replicated (pure data parallelism)
or sharded over the `model` axis (FSDP-style, shape-based rule) for a 2-D mesh.
GSPMD inserts the collectives, so partitioning never changes the result — verified
by identical loss across 1 / 8-way DP / 4×2 meshes. (`train.py`, `sharding.py`)

## Setup

| | |
|---|---|
| Data | Moving MNIST, 16 frames @ 64px, 2 digits (`configs/moving_mnist.yaml`) |
| Model | DiT-S width/depth (hidden 384, depth 12, 6 heads, patch 4) — ~45M params |
| Objective | rectified-flow MSE; AdamW, warmup→cosine, global-norm clip; bf16 compute |
| Hardware | Kaggle TPU v3-8 (8 cores) |

## Results

### Training
- _TODO: loss curve (loss vs step), final train loss._
- _TODO: wall-clock for N steps; throughput (clips/s)._

### Samples
- _TODO: `outputs/gallery.gif` — 16 generated clips; comment on motion coherence._

### Strong scaling (the headline)
Fixed global batch; `steps/s` as cores grow (`outputs/scaling.png`).

| cores | steps/s | clips/s | speedup vs 1 |
|------:|--------:|--------:|-------------:|
| 1 | _TODO_ | _TODO_ | 1.00× |
| 2 | _TODO_ | _TODO_ | _TODO_ |
| 4 | _TODO_ | _TODO_ | _TODO_ |
| 8 | _TODO_ | _TODO_ | _TODO_ |

- _TODO: parallel efficiency at 8 cores; where it departs from linear and why._

### Temporal consistency (vs real data)
From `jax_video_flow.eval` — motion, jerk, brightness flicker, pooled-pixel
Fréchet proxy.

| metric | real | generated |
|---|---:|---:|
| motion_l1 | _TODO_ | _TODO_ |
| jerk_l1 | _TODO_ | _TODO_ |
| brightness_flicker | _TODO_ | _TODO_ |
| frechet_pixel | — | _TODO_ |

> True FVD (Fréchet distance over I3D features) is a documented hook
> (`eval.fvd`); the Fréchet machinery is already implemented and tested.

## The one honest ablation: ODE sampler & step count

Cheap (no retraining) and genuinely informative — it isolates *sampling* cost
from *model* quality. Sample the trained model at `N ∈ {5, 10, 20, 50, 100}` steps
with both Euler and Heun, and plot a temporal-consistency metric (and the
Fréchet proxy) against wall-clock per clip.

**Hypothesis.** Heun (2nd-order, 2 evals/step) matches Euler's quality at roughly
half the steps, so on a quality-vs-compute curve it should sit below Euler. There
should be a knee past which more steps stop helping — the practical operating
point for rectified flow.

| sampler | steps | frechet_pixel | motion_l1 Δ vs real | s / clip |
|---|---:|---:|---:|---:|
| Euler | 5 / 10 / 20 / 50 / 100 | _TODO_ | _TODO_ | _TODO_ |
| Heun  | 5 / 10 / 20 / 50 / 100 | _TODO_ | _TODO_ | _TODO_ |

- _TODO: the quality-vs-compute plot and the chosen operating point._

**Stretch ablation** (needs a second training run): factorized spatial+temporal
attention vs. full 3-D attention — quality delta vs. the step-time / memory it buys.

## Honest limitations

- Toy data and a small model: this is a correctness/engineering baseline, not a
  quality result.
- Pixel space (no VAE) — fine at 64px; the latent path is a hook.
- FVD uses a pixel proxy until an I3D extractor is wired in.

## References

See the [README](../README.md#references).
