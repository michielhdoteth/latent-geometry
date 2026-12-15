"""Experiment G: geometry and capabilities.

Three parts, all explicitly exploratory except the ablation control:
  1. Association between sample-level geometric features and LM loss.
  2. Arithmetic probe: prompt-trajectory geometry vs exact-answer accuracy.
  3. Controlled activation intervention: ablate the top principal direction
     of the residual stream at a layer and compare the loss change against
     ablating random directions and the second principal direction.

Correlation is never interpreted as a causal mechanism; part 3 is the only
interventional evidence and is reported separately.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..config import AGG_DIR, save_json
from ..data.domains import build_corpus
from ..metrics import trajectory_metrics
from ..models.adapter import ModelAdapter, _Capture
from ..models.registry import Registry
from ..stats import bh_correction, permutation_test
from .common import available, load_table, primary_columns, sample_layer_features, text_domains_only


# ------------------------------------------------------------------ part 1
def geometry_loss_association(model_key: str, corpus_tag: str = "exploratory") -> dict:
    df = text_domains_only(load_table(model_key, corpus_tag, "token_layer_metrics"))
    cols = primary_columns(df)
    feats = sample_layer_features(df, cols, aggs=("mean", "mid", "slope"))
    y = feats["loss"].to_numpy(dtype=float)
    rows = []
    for c in [c for c in feats.columns if "::" in c]:
        x = feats[c].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 10:
            continue
        r, p = spearmanr(x[ok], y[ok])
        rows.append({"feature": c, "spearman": float(r), "p_value": float(p), "n": int(ok.sum())})
    out = pd.DataFrame(rows)
    if len(out):
        out["q_value"] = bh_correction(out["p_value"].to_numpy())
        out = out.sort_values("spearman")
    out_dir = AGG_DIR / "exp_g"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"{model_key}_{corpus_tag}_geometry_loss.csv", index=False)
    sig = out[out.q_value < 0.05] if len(out) else out
    return {
        "n_features": int(len(out)),
        "n_significant_q05": int(len(sig)),
        "strongest_negative": sig.head(3).to_dict(orient="records") if len(sig) else [],
        "strongest_positive": sig.tail(3).to_dict(orient="records") if len(sig) else [],
    }


# ------------------------------------------------------------------ part 3
def _top_directions(adapter: ModelAdapter, samples, layer: int, k: int = 2) -> np.ndarray:
    pooled = []
    for s in samples:
        enc = adapter.encode(s.text, max_tokens=64)
        if enc is None:
            continue
        ex = adapter.extract(enc)
        pooled.append(ex.hidden[layer])
    P = np.concatenate(pooled, axis=0).astype(np.float64)
    P -= P.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(P, full_matrices=False)
    return Vt[:k]


def _ablate_forward(adapter: ModelAdapter, enc, layer: int, u: np.ndarray):
    import torch

    u_t = torch.as_tensor(u, dtype=torch.float32, device=adapter.device)
    u_t = u_t / u_t.norm()

    def hook(_mod, _args, out):
        t = out[0] if isinstance(out, tuple) else out
        uu = u_t.to(dtype=t.dtype)
        proj = (t @ uu).unsqueeze(-1) * uu
        t2 = t - proj
        return (t2,) + out[1:] if isinstance(out, tuple) else t2

    input_ids = torch.as_tensor(enc.token_ids, dtype=torch.long, device=adapter.device).unsqueeze(0)
    with torch.inference_mode():
        handle = adapter.blocks[layer - 1].register_forward_hook(hook)
        try:
            with _Capture(adapter.blocks) as cap:
                out = adapter.model(input_ids=input_ids, use_cache=False, return_dict=True)
        finally:
            handle.remove()
    hidden = cap.stack()
    loss = adapter._loss(out.logits, input_ids)
    return hidden, loss


def ablation_intervention(model_key: str, n_direction: int = 24, n_eval: int = 12, layer_frac: float = 0.5, n_random: int = 10, seed: int = 0) -> dict:
    spec = Registry.load().get(model_key)
    adapter = ModelAdapter(spec).load()
    rng = np.random.default_rng(seed)
    samples = [s for s in build_corpus(n_per_domain=25) if s.kind == "text"]
    rng.shuffle(samples)
    direction_samples, eval_samples = samples[:n_direction], samples[n_direction : n_direction + n_eval]
    n_layers = adapter.n_layers
    layer = max(1, min(n_layers - 1, int(round(layer_frac * n_layers))))
    try:
        dirs = _top_directions(adapter, direction_samples, layer, k=2)
        u1, u2 = dirs[0], dirs[1]
        eval_encs = [adapter.encode(s.text, max_tokens=64) for s in eval_samples]
        eval_encs = [e for e in eval_encs if e is not None]
        base, pc1, pc2, rnd = [], [], [], {r: [] for r in range(n_random)}
        geometry = {"base": [], "pc1": [], "pc2": []}
        for enc in eval_encs:
            base_ex = adapter.extract(enc)
            base.append(base_ex.loss)
            geometry["base"].append(trajectory_metrics(base_ex.hidden[layer]))
            h1, l1 = _ablate_forward(adapter, enc, layer, u1)
            pc1.append(l1)
            geometry["pc1"].append(trajectory_metrics(h1[layer]))
            h2, l2 = _ablate_forward(adapter, enc, layer, u2)
            pc2.append(l2)
            geometry["pc2"].append(trajectory_metrics(h2[layer]))
            for r in range(n_random):
                v = rng.normal(size=u1.shape)
                v /= np.linalg.norm(v)
                _, lr = _ablate_forward(adapter, enc, layer, v)
                rnd[r].append(lr)
    finally:
        adapter.unload()
    base = np.array(base)
    delta_pc1 = np.array(pc1) - base
    delta_pc2 = np.array(pc2) - base
    delta_rnd = np.array([np.mean(np.array(rnd[r]) - base) for r in range(n_random)])
    summary = {
        "model": model_key,
        "layer": int(layer),
        "relative_depth": layer / (n_layers - 1),
        "n_eval": len(base),
        "base_loss": float(base.mean()),
        "delta_pc1": float(delta_pc1.mean()),
        "delta_pc1_ci": [float(np.quantile(delta_pc1, 0.025)), float(np.quantile(delta_pc1, 0.975))],
        "delta_pc2": float(delta_pc2.mean()),
        "delta_random_mean": float(delta_rnd.mean()),
        "delta_random_ci": [float(np.quantile(delta_rnd, 0.025)), float(np.quantile(delta_rnd, 0.975))],
        "pc1_exceeds_random_max": bool(delta_pc1.mean() > delta_rnd.max()),
        "pc1_exceeds_pc2": bool(delta_pc1.mean() > delta_pc2.mean()),
        "geometry_effect_rank": {
            k: float(np.nanmean([m["centered.effective_rank"] for m in v])) for k, v in geometry.items()
        },
    }
    out_dir = AGG_DIR / "exp_g"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / f"{model_key}_ablation.json", summary)
    return summary


# ------------------------------------------------------------------ part 2
def arithmetic_probe(model_key: str, n_problems: int = 40, seed: int = 0) -> dict:
    spec = Registry.load().get(model_key)
    adapter = ModelAdapter(spec).load()
    rng = np.random.default_rng(seed)
    rows = []
    try:
        for _ in range(n_problems):
            a, b = int(rng.integers(10, 99)), int(rng.integers(10, 99))
            prompt = f"{a} + {b} ="
            enc = adapter.encode(prompt, max_tokens=16, min_tokens=3)
            if enc is None:
                continue
            ex = adapter.extract(enc)
            gen = adapter.generate_trajectory(enc, n_new_tokens=6, greedy=True, seed=int(rng.integers(2**31 - 1)))
            text = adapter.tokenizer.decode(gen["token_ids"])
            m = re.search(r"-?\d+", text)
            parsed = int(m.group()) if m else None
            correct = parsed == a + b
            rec = {"prompt": prompt, "answer": a + b, "parsed": parsed, "correct": bool(correct), "generated": text}
            for layer in range(ex.hidden.shape[0]):
                tm = trajectory_metrics(ex.hidden[layer])
                for k in ("centered.effective_rank", "centered.two_nn", "centered.curvature_mean", "centered.path_length", "l2.cos_self_global"):
                    rec[f"L{layer}.{k}"] = tm[k]
            rows.append(rec)
    finally:
        adapter.unload()
    df = pd.DataFrame(rows)
    out_dir = AGG_DIR / "exp_g"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{model_key}_arithmetic.csv", index=False)
    accuracy = float(df["correct"].mean()) if len(df) else float("nan")
    tests = []
    if df["correct"].nunique() > 1:
        for c in [c for c in df.columns if re.match(r"L\d+\.", str(c))]:
            a = df[df.correct][c].to_numpy(dtype=float)
            b = df[~df.correct][c].to_numpy(dtype=float)
            t = permutation_test(a, b, n_perm=5000)
            t["feature"] = c
            tests.append(t)
    tests_df = pd.DataFrame(tests)
    if len(tests_df):
        tests_df["q_value"] = bh_correction(tests_df["p_value"].to_numpy())
        tests_df.to_csv(out_dir / f"{model_key}_arithmetic_geometry_tests.csv", index=False)
    summary = {
        "model": model_key,
        "accuracy": accuracy,
        "n": int(len(df)),
        "n_significant_q05": int((tests_df.q_value < 0.05).sum()) if len(tests_df) else 0,
        "top_tests": tests_df.sort_values("p_value").head(5).to_dict(orient="records") if len(tests_df) else [],
    }
    save_json(out_dir / f"{model_key}_arithmetic_summary.json", summary)
    return summary
