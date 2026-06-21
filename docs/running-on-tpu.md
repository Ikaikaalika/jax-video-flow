# Running on a free Kaggle TPU v3-8

The whole point of the JAX device-mesh code is that this repo runs unchanged on a
TPU. Kaggle gives you a **TPU v3-8 (8 cores) for free**, which is enough to train
the model and produce every headline artifact: the trained sample gallery, the
1→2→4→8 strong-scaling plot, and the eval report.

There's a ready-made notebook at [`notebooks/kaggle_tpu.ipynb`](../notebooks/kaggle_tpu.ipynb)
(upload it to Kaggle and *Save & Run All*), or paste the cells below.

## 1. Make a TPU notebook

New Kaggle Notebook → **Settings → Accelerator → TPU VM v3-8**. Turn on internet
(needed to install JAX and, optionally, download MNIST).

## 2. Install JAX for TPU + the repo

```python
!pip install -q -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
!git clone https://github.com/Ikaikaalika/jax-video-flow.git
!pip install -q -e "jax-video-flow[viz]"
```

If the next cell doesn't show 8 TPU devices, use **Run → Restart & clear cell
outputs** once (Kaggle ships a CPU JAX that the install replaces), then continue.

```python
import jax
print(jax.devices())          # -> 8 x TpuDevice
print(jax.device_count())     # -> 8
```

## 3. Run the full pipeline

```python
%cd jax-video-flow
# STEPS is tuned to your session budget; 20k is a reasonable first pass on v3-8.
!bash scripts/tpu_demo.sh configs/moving_mnist.yaml 20000
```

This trains, runs the strong-scaling sweep across **1, 2, 4, 8 cores** (in-process,
since you can't relaunch with fewer TPU cores), samples a gallery, and evaluates.
Everything lands in `outputs/`.

## 4. Show the artifacts

```python
from IPython.display import Image, display
display(Image("outputs/scaling.png"))     # strong-scaling plot
display(Image("outputs/gallery.gif"))     # generated clips
print(open("outputs/eval.json").read())   # temporal-consistency report
```

## Notes & knobs

- **Session budget.** v3-8 is fast, but Kaggle caps session length and weekly TPU
  hours. Start with fewer `STEPS` to confirm the loss drops and samples look
  sane, then scale up. Checkpoints are written at the end (`--ckpt-every`), so you
  can resume sampling/eval later from `outputs/checkpoints`.
- **Data.** The first run downloads MNIST (~10 MB). With internet off it falls
  back to synthetic blobs automatically — still a valid motion benchmark.
- **bf16.** `configs/moving_mnist.yaml` sets `train.bf16: true`; bf16 matmuls are
  much faster on TPU while parameters stay in f32.
- **2-D sharding.** Set `sharding.model_parallel: 2` for a 4×2 `data × model`
  mesh. The math is identical (GSPMD); it trades a little communication for lower
  per-core memory, which matters if you scale the model up.
- **GPU instead?** Same commands; install `jax[cuda12]` and use
  `--device-sweep` if you have multiple GPUs (or `CUDA_VISIBLE_DEVICES` per run).
