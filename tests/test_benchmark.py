"""Tests for the strong-scaling benchmark harness."""

from __future__ import annotations

from jax_video_flow.benchmark import benchmark_step, plot_scaling

SMOKE_CFG = dict(
    seed=0,
    data=dict(name="moving_mnist", num_frames=6, resolution=32, num_digits=2, latent=False),
    model=dict(hidden_size=64, depth=2, num_heads=4, patch_size=4),
    train=dict(batch_size=8, lr=5e-4, warmup_steps=5, total_steps=50, bf16=False),
    sharding=dict(model_parallel=1),
    sample=dict(num_steps=10, cfg_scale=1.0),
)


def test_benchmark_step_returns_sane_metrics():
    m = benchmark_step(SMOKE_CFG, steps=5, warmup=2)
    assert m["devices"] >= 1
    assert m["steps_per_s"] > 0
    assert m["clips_per_s"] == round(m["steps_per_s"] * m["batch_size"], 2)
    assert m["data_parallel"] * m["model_parallel"] == m["devices"]


def test_plot_scaling_writes_png(tmp_path):
    results = [
        {"devices": 1, "steps_per_s": 10.0},
        {"devices": 2, "steps_per_s": 18.0},
        {"devices": 4, "steps_per_s": 32.0},
    ]
    out = tmp_path / "scaling.png"
    plot_scaling(results, out)
    assert out.exists() and out.stat().st_size > 0
