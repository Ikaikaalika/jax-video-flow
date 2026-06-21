#!/usr/bin/env bash
# Full demo pipeline for jax-video-flow on a real accelerator (e.g. Kaggle TPU v3-8).
#
# Produces, under $OUT (default: outputs/):
#   checkpoints/step_<N>.msgpack   trained weights
#   scaling.json + scaling.png     1->2->4->8 strong-scaling sweep + plot
#   sample_*.gif                   periodic training previews
#   gallery.gif                    final sample gallery
#   eval.json                      temporal-consistency report
#
# Usage:  bash scripts/tpu_demo.sh [CONFIG] [STEPS]
#   CONFIG  defaults to configs/moving_mnist.yaml
#   STEPS   defaults to 20000   (tune to your session budget)
set -euo pipefail

CONFIG="${1:-configs/moving_mnist.yaml}"
STEPS="${2:-20000}"
OUT="${OUT:-outputs}"
SWEEP="${SWEEP:-1,2,4,8}"

echo "== visible devices =="
python -c "import jax; print(jax.devices())"

echo "== train: $STEPS steps on $CONFIG =="
python -m jax_video_flow.train --config "$CONFIG" --steps "$STEPS" \
  --out "$OUT" --sample-every "$(( STEPS / 4 ))" --ckpt-every "$STEPS"

echo "== strong-scaling sweep ($SWEEP cores, in-process) =="
python -m jax_video_flow.benchmark --config "$CONFIG" \
  --device-sweep "$SWEEP" --steps 50 --warmup 10 \
  --out "$OUT/scaling.json" --plot "$OUT/scaling.png"

echo "== sample gallery =="
python -m jax_video_flow.sample --config "$CONFIG" \
  --ckpt "$OUT/checkpoints" --step "$STEPS" --out "$OUT/gallery.gif" --num-samples 16

echo "== eval =="
python -m jax_video_flow.eval --config "$CONFIG" \
  --ckpt "$OUT/checkpoints" --step "$STEPS" | tee "$OUT/eval.json"

echo "== done -- artifacts in $OUT/ =="
