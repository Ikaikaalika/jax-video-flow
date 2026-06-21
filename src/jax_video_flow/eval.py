"""Evaluation: temporal-consistency metrics and the Frechet-distance machinery.

Two honest, runnable measurements for generated clips:

* **Temporal consistency** (:func:`temporal_consistency`) -- motion magnitude,
  jerk (second-difference), and brightness flicker. These compare a model's
  *motion statistics* against real data and need no pretrained network.
* **Frechet distance** (:func:`frechet_distance`) -- the exact statistic behind
  FID/FVD: ``||mu_r - mu_f||^2 + Tr(C_r + C_f - 2 (C_r C_f)^{1/2})`` over feature
  sets. :func:`evaluate` applies it to cheap *pooled-pixel* features as a proxy
  (``frechet_pixel``). True **FVD** is this same statistic over **I3D** features;
  wiring an I3D extractor (see :func:`fvd`) is the only remaining piece, and we
  flag that rather than pretending a pixel proxy is FVD.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .sample import generate


def temporal_consistency(clips: np.ndarray) -> dict:
    """Motion/smoothness statistics for ``(N, T, H, W, C)`` clips in ``[-1, 1]``."""
    clips = np.asarray(clips, np.float32)
    d1 = np.diff(clips, axis=1)  # frame-to-frame change
    d2 = np.diff(clips, n=2, axis=1)  # acceleration / jerk
    per_frame_brightness = clips.mean(axis=(2, 3, 4))  # (N, T)
    return {
        "motion_l1": float(np.abs(d1).mean()),  # how much moves per frame
        "jerk_l1": float(np.abs(d2).mean()),  # lower = smoother motion
        "brightness_flicker": float(per_frame_brightness.std(axis=1).mean()),
        "pixel_mean": float(clips.mean()),
        "pixel_std": float(clips.std()),
    }


def frechet_distance(feats_real: np.ndarray, feats_fake: np.ndarray) -> float:
    """Frechet distance between two ``(N, D)`` feature sets (the FID/FVD statistic)."""
    from scipy import linalg

    feats_real, feats_fake = np.asarray(feats_real), np.asarray(feats_fake)
    mu_r, mu_f = feats_real.mean(0), feats_fake.mean(0)
    cov_r = np.cov(feats_real, rowvar=False)
    cov_f = np.cov(feats_fake, rowvar=False)
    covmean = linalg.sqrtm(cov_r @ cov_f)
    if np.iscomplexobj(covmean):  # numerical noise -> drop tiny imaginary part
        covmean = covmean.real
    diff = mu_r - mu_f
    return float(diff @ diff + np.trace(cov_r + cov_f - 2.0 * covmean))


def _pooled_pixel_features(clips: np.ndarray, pool: int = 8) -> np.ndarray:
    """Cheap per-clip feature: average-pool each frame to ``pool x pool``, flatten."""
    clips = np.asarray(clips, np.float32)
    N, T, H, W, C = clips.shape
    ph, pw = H // pool, W // pool
    x = clips[:, :, : ph * pool, : pw * pool, :]
    x = x.reshape(N, T, pool, ph, pool, pw, C).mean(axis=(3, 5))  # (N,T,pool,pool,C)
    return x.reshape(N, -1)


def fvd(real_clips, fake_clips):  # pragma: no cover - intentional hook
    """True FVD = :func:`frechet_distance` over I3D features. Hook, not yet wired.

    Plug a pretrained I3D (e.g. the Kinetics-400 checkpoint used by the FVD paper)
    in as the feature extractor and call ``frechet_distance(i3d(real), i3d(fake))``.
    """
    raise NotImplementedError(
        "FVD needs a pretrained I3D feature extractor; use frechet_distance() with "
        "I3D activations. evaluate() reports a pooled-pixel Frechet proxy instead."
    )


def evaluate(model, params, dataset, num_samples=64, num_steps=50, sampler="heun", seed=0) -> dict:
    """Generate clips and compare their statistics against real data."""
    fake = generate(model, params, dataset, num_samples, num_steps, sampler, seed=seed)
    real = dataset.sample_batch(num_samples, step=10_000 + seed)  # held-out steps

    report = {
        "num_samples": int(num_samples),
        "data_source": dataset.source,
        "temporal": {"real": temporal_consistency(real), "fake": temporal_consistency(fake)},
        "frechet_pixel": frechet_distance(
            _pooled_pixel_features(real), _pooled_pixel_features(fake)
        ),
        "note": "frechet_pixel is a pooled-pixel proxy; true FVD needs I3D features (see eval.fvd).",
    }
    return report


def main():
    ap = argparse.ArgumentParser(description="Evaluate a trained model.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--num-samples", type=int, default=64)
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    from .sample import _load_for_sampling

    _, model, dataset, params = _load_for_sampling(
        args.config, args.ckpt, args.step, allow_download=not args.no_download
    )
    report = evaluate(model, params, dataset, args.num_samples, args.num_steps)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
