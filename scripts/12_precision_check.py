"""Precision sensitivity: float16 extraction vs float32 extraction.

Loads GPT-2 in both precisions, extracts the same samples, and compares
(a) hidden states layer by layer (relative error, cosine) and (b) the derived
metric vectors. This quantifies the numerical cost of reduced-precision
inference without touching the primary experiments.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from latent_geom.config import AGG_DIR, save_json  # noqa: E402
from latent_geom.data.domains import build_corpus  # noqa: E402
from latent_geom.metrics import trajectory_metrics  # noqa: E402
from latent_geom.models.adapter import ModelAdapter  # noqa: E402
from latent_geom.models.registry import Registry  # noqa: E402

N_SAMPLES = 10


def main() -> None:
    spec = Registry.load().get("gpt2")
    samples = [s for s in build_corpus(n_per_domain=2) if s.kind == "text"][:N_SAMPLES]
    ad16 = ModelAdapter(spec, dtype="float16").load()
    ad32 = ModelAdapter(spec, dtype="float32").load()
    hidden_rows, metric_rows = [], []
    try:
        for s in samples:
            enc16 = ad16.encode(s.text, max_tokens=64)
            enc32 = ad32.encode(s.text, max_tokens=64)
            if enc16 is None or enc32 is None:
                continue
            h16 = ad16.extract(enc16).hidden
            h32 = ad32.extract(enc32).hidden
            for layer in range(min(h16.shape[0], h32.shape[0])):
                a, b = h16[layer].astype(np.float64), h32[layer].astype(np.float64)
                rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
                cos = float(np.mean(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))
                hidden_rows.append({"sample_id": s.sample_id, "layer": layer, "relative_error": rel, "mean_row_cosine": cos})
                m16 = trajectory_metrics(h16[layer])
                m32 = trajectory_metrics(h32[layer])
                common = [k for k in m32 if k in m16]
                v16 = np.array([m16[k] for k in common], dtype=float)
                v32 = np.array([m32[k] for k in common], dtype=float)
                ok = np.isfinite(v16) & np.isfinite(v32)
                denom = np.linalg.norm(v32[ok]) + 1e-12
                metric_rows.append(
                    {
                        "sample_id": s.sample_id,
                        "layer": layer,
                        "metric_vector_relative_error": float(np.linalg.norm(v16[ok] - v32[ok]) / denom),
                        "metric_vector_cosine": float(np.dot(v16[ok], v32[ok]) / (np.linalg.norm(v16[ok]) * np.linalg.norm(v32[ok]) + 1e-12)),
                        "max_metric_relative_error": float(np.max(np.abs(v16[ok] - v32[ok]) / (np.abs(v32[ok]) + 1e-9))),
                    }
                )
    finally:
        ad16.unload()
        ad32.unload()
    hdf, mdf = pd.DataFrame(hidden_rows), pd.DataFrame(metric_rows)
    out_dir = AGG_DIR / "precision"
    out_dir.mkdir(parents=True, exist_ok=True)
    hdf.to_csv(out_dir / "gpt2_hidden_fp16_vs_fp32.csv", index=False)
    mdf.to_csv(out_dir / "gpt2_metrics_fp16_vs_fp32.csv", index=False)
    summary = {
        "model": "gpt2",
        "n_samples": int(hdf.sample_id.nunique()),
        "hidden_relative_error_mean": float(hdf.relative_error.mean()),
        "hidden_relative_error_max": float(hdf.relative_error.max()),
        "hidden_row_cosine_min": float(hdf.mean_row_cosine.min()),
        "metric_vector_relative_error_mean": float(mdf.metric_vector_relative_error.mean()),
        "metric_vector_relative_error_max": float(mdf.metric_vector_relative_error.max()),
        "metric_vector_cosine_mean": float(mdf.metric_vector_cosine.mean()),
        "metric_vector_cosine_min": float(mdf.metric_vector_cosine.min()),
    }
    save_json(out_dir / "gpt2_precision_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
