"""Experiment D: emergence of geometric structure during pretraining.

Uses the Pythia checkpoint suite (same architecture, data order and
hyperparameters, many saved revisions). For a subset of revisions we extract
a small balanced corpus, then track metric profiles against training step.
Random initialization (step 0), partially trained and final checkpoints are
compared on the same relative-depth grid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import AGG_DIR, save_json
from ..extraction import ExtractionConfig, run_extraction
from ..stats import permutation_test
from .common import available, load_table, text_domains_only

CHECKPOINTS = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 143000]
TRACK = ["centered.effective_rank", "centered.two_nn", "centered.curvature_mean", "centered.path_length", "centered.spectral_entropy_norm", "raw.anisotropy_mean_norm", "l2.cos_self_global"]


def checkpoint_key(base: str, step: int) -> str:
    return f"{base}-step{step}"


def download_checkpoints(base: str = "pythia-160m", steps: list[int] | None = None, attempts: int = 3) -> dict:
    """Download checkpoint revisions, retrying transient network failures."""
    import time

    from huggingface_hub import snapshot_download

    from ..models.registry import Registry

    hf_id = base if "/" in base else Registry.load().get(base).hf_id
    steps = steps or CHECKPOINTS
    out = {}
    for step in steps:
        for attempt in range(attempts):
            try:
                out[step] = snapshot_download(
                    hf_id,
                    revision=f"step{step}",
                    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
                )
                break
            except Exception as exc:
                out[step] = f"error: {exc}"
                time.sleep(3)
    return out


def run_checkpoint_extractions(
    base: str = "pythia-160m",
    steps: list[int] | None = None,
    n_per_domain: int = 4,
    corpus_tag: str = "training",
    max_tokens: int = 64,
) -> dict:
    steps = steps or CHECKPOINTS
    infos = {}
    for step in steps:
        key = checkpoint_key(base, step)
        cfg = ExtractionConfig(
            model_key=key,
            registry_key=base,
            revision=f"step{step}",
            corpus_tag=corpus_tag,
            n_per_domain=n_per_domain,
            max_tokens=max_tokens,
        )
        try:
            infos[step] = run_extraction(cfg)
        except Exception as exc:  # missing revision, download failure, ...
            infos[step] = {"error": str(exc)[:300]}
    return infos


def analyze_training_dynamics(
    base: str = "pythia-160m",
    steps: list[int] | None = None,
    corpus_tag: str = "training",
    grid: np.ndarray | None = None,
) -> dict:
    steps = steps or CHECKPOINTS
    grid = grid if grid is not None else np.round(np.arange(0.0, 1.0001, 0.1), 2)
    rows = []
    for step in steps:
        key = checkpoint_key(base, step)
        if not available(key, corpus_tag):
            continue
        df = text_domains_only(load_table(key, corpus_tag, "token_layer_metrics"))
        for m in TRACK:
            if m not in df:
                continue
            for sid, g in df.groupby("sample_id"):
                g = g.sort_values("relative_depth")
                vals = pd.to_numeric(g[m], errors="coerce").to_numpy(dtype=float)
                depth = g["relative_depth"].to_numpy(dtype=float)
                ok = np.isfinite(vals)
                if ok.sum() < 2:
                    continue
                prof = np.interp(grid, depth[ok], vals[ok])
                for d, v in zip(grid, prof):
                    rows.append({"step": step, "metric": m, "depth": float(d), "value": float(v), "sample_id": sid})
    long = pd.DataFrame(rows)
    out_dir = AGG_DIR / "exp_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_dir / f"{base}_{corpus_tag}_long.csv", index=False)
    if long.empty:
        return {"error": "no checkpoint data"}

    mean_prof = long.groupby(["step", "metric", "depth"])["value"].mean().reset_index()
    mean_prof.to_csv(out_dir / f"{base}_{corpus_tag}_profiles.csv", index=False)

    final_step = int(mean_prof["step"].max())
    summary: dict = {"base": base, "steps": sorted(int(s) for s in mean_prof["step"].unique()), "final_step": final_step, "metrics": {}}
    for m in TRACK:
        sub = mean_prof[mean_prof.metric == m]
        if sub.empty:
            continue
        pivot = sub.pivot(index="depth", columns="step", values="value").sort_index()
        final = pivot[final_step]
        conv = {}
        for step in pivot.columns:
            if step == final_step:
                continue
            conv[int(step)] = float(np.corrcoef(pivot[step], final)[0, 1])
        # first step whose profile correlates > 0.9 with the final profile
        emerged = next((s for s, r in sorted(conv.items()) if np.isfinite(r) and r > 0.9), None)
        # step0 vs final permutation test on sample-level mean-over-depth values
        s0 = long[(long.step == min(pivot.columns)) & (long.metric == m)].groupby("sample_id")["value"].mean().to_numpy()
        sf = long[(long.step == final_step) & (long.metric == m)].groupby("sample_id")["value"].mean().to_numpy()
        test = permutation_test(s0, sf, n_perm=5000)
        summary["metrics"][m] = {
            "corr_with_final_by_step": conv,
            "emergence_step_corr90": emerged,
            "step0_vs_final": test,
            "final_depth_profile": final.round(5).to_dict(),
        }
    save_json(out_dir / f"{base}_{corpus_tag}_summary.json", summary)
    return summary
