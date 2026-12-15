"""Experiment F: perturbation and recovery.

Controlled token-level changes to the same base text:
  token_shuffle     global permutation (destroys order, keeps multiset)
  local_shuffle     permutation within windows of four (syntax corruption)
  irrelevant_prefix 16 tokens from a different domain prepended
  contradiction     "It is false that" prepended (semantic reversal marker)

For each base sample and variant we extract hidden states, compute the same
token-trajectory metrics and the LM loss, and report paired deltas with a
sign-flip permutation test across samples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import AGG_DIR, RAW_DIR, save_json
from ..data.domains import TEXT_DOMAINS, build_corpus
from ..metrics import trajectory_metrics
from ..models.adapter import Encoded, ModelAdapter
from ..models.registry import Registry

VARIANTS = ["base", "token_shuffle", "local_shuffle", "irrelevant_prefix", "contradiction"]
TRACK = [
    "centered.path_length",
    "centered.mean_step",
    "centered.curvature_mean",
    "centered.effective_rank",
    "centered.two_nn",
    "centered.spectral_entropy_norm",
    "centered.cos_self_global",
    "l2.cos_self_global",
    "raw.anisotropy_mean_norm",
]


def _enc_from_ids(ids: np.ndarray, tokens: list[str], n_chars: int) -> Encoded:
    T = len(ids)
    return Encoded(
        token_ids=ids.astype(np.int32),
        tokens=tokens,
        offsets=np.zeros((T, 2), dtype=np.int32),
        text="",
        n_chars=n_chars,
    )


def _variants(enc: Encoded, other: Encoded, adapter: ModelAdapter, rng: np.random.Generator) -> dict[str, Encoded]:
    ids = enc.token_ids
    toks = enc.tokens
    out = {"base": enc}
    perm = rng.permutation(len(ids))
    out["token_shuffle"] = _enc_from_ids(ids[perm], [toks[i] for i in perm], enc.n_chars)
    local = ids.copy()
    for start in range(0, len(local), 4):
        window = local[start : start + 4]
        local[start : start + len(window)] = window[rng.permutation(len(window))]
    out["local_shuffle"] = _enc_from_ids(local, [adapter.tokenizer.convert_ids_to_tokens(int(i)) for i in local], enc.n_chars)
    pre = other.token_ids[:16]
    mixed = np.concatenate([pre, ids])[: len(ids)]
    out["irrelevant_prefix"] = _enc_from_ids(mixed, [adapter.tokenizer.convert_ids_to_tokens(int(i)) for i in mixed], enc.n_chars)
    marker = adapter.tokenizer(" It is false that", add_special_tokens=False)["input_ids"]
    contra = np.concatenate([marker, ids])[: len(ids)]
    out["contradiction"] = _enc_from_ids(contra, [adapter.tokenizer.convert_ids_to_tokens(int(i)) for i in contra], enc.n_chars)
    return out


def _signflip_test(d: np.ndarray, n_perm: int = 5000, seed: int = 0) -> dict:
    d = d[np.isfinite(d)]
    if d.size < 3:
        return {"mean": float("nan"), "p_value": float("nan"), "effect": float("nan"), "n": int(d.size)}
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    null = (signs * d[None, :]).mean(axis=1)
    p = float((1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1))
    return {"mean": obs, "p_value": p, "effect": obs / (d.std(ddof=1) + 1e-12), "n": int(d.size)}


def robust_summary(model_key: str, n_perm: int = 5000, seed: int = 0) -> dict:
    """Median-over-layers paired summary, robust to heavy-tailed curvature.

    Curvature divides by the mean segment length and is ill-conditioned when a
    trajectory contains near-stationary consecutive points; a small fraction
    of rows can therefore carry values of order 1e10. The median over layers
    per sample is a stable summary, and the sign-flip test is applied to it.
    """
    path = RAW_DIR / model_key / "perturbation" / "perturbation_metrics.csv"
    df = pd.read_csv(path)
    out: dict = {}
    for variant in [v for v in df.variant.unique() if v != "base"]:
        sub = df[df.variant == variant]
        rec = {}
        for k in TRACK + ["loss"]:
            col = f"delta.{k}" if k != "loss" else "delta.loss"
            per_sample = sub.groupby("sample_id")[col].median().to_numpy()
            rec[k] = _signflip_test(per_sample, n_perm=n_perm, seed=seed)
        out[variant] = rec
    save_json(RAW_DIR / model_key / "perturbation" / "summary_robust.json", out)
    return out


def run_exp_f(model_key: str, n_per_domain: int = 8, max_tokens: int = 64, seed: int = 0) -> dict:
    spec = Registry.load().get(model_key)
    adapter = ModelAdapter(spec).load()
    samples = [s for s in build_corpus(n_per_domain=max(n_per_domain, 10)) if s.kind == "text"]
    by_domain: dict[str, list] = {}
    for s in samples:
        by_domain.setdefault(s.domain, []).append(s)
    chosen = []
    for d in TEXT_DOMAINS:
        chosen.extend(by_domain[d][:n_per_domain])
    out_dir = RAW_DIR / model_key / "perturbation"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(seed)
    try:
        encs = {s.sample_id: adapter.encode(s.text, max_tokens=max_tokens) for s in chosen}
        for i, s in enumerate(chosen):
            enc = encs[s.sample_id]
            if enc is None:
                continue
            other_sample = chosen[(i + 13) % len(chosen)]
            other = encs[other_sample.sample_id] or enc
            variants = _variants(enc, other, adapter, rng)
            base_metrics = None
            for name, e in variants.items():
                p = out_dir / f"{s.sample_id}__{name}.npz"
                if p.exists():
                    with np.load(p, allow_pickle=True) as z:
                        hidden = z["hidden"].astype(np.float32)
                        loss = float(z["loss"])
                else:
                    ex = adapter.extract(e)
                    hidden, loss = ex.hidden, ex.loss
                    np.savez(p, hidden=hidden.astype(np.float16), token_ids=e.token_ids, loss=np.asarray(loss))
                layer_metrics = {layer: trajectory_metrics(hidden[layer]) for layer in range(hidden.shape[0])}
                if name == "base":
                    base_metrics = layer_metrics
                for layer, m in layer_metrics.items():
                    rec = {
                        "sample_id": s.sample_id,
                        "domain": s.domain,
                        "variant": name,
                        "layer": layer,
                        "relative_depth": layer / (hidden.shape[0] - 1),
                        "loss": loss,
                        "n_tokens": hidden.shape[1],
                    }
                    for k in TRACK:
                        rec[k] = m.get(k, np.nan)
                        rec[f"delta.{k}"] = m.get(k, np.nan) - base_metrics[layer].get(k, np.nan) if base_metrics else np.nan
                    rows.append(rec)
    finally:
        adapter.unload()

    df = pd.DataFrame(rows)
    # loss deltas against the base loss per sample
    base_loss = df[df.variant == "base"].groupby("sample_id")["loss"].mean()
    df["delta.loss"] = df["loss"] - df["sample_id"].map(base_loss)
    df.to_csv(out_dir / "perturbation_metrics.csv", index=False)

    # paired tests per variant over samples, averaging over layers within sample
    summary: dict = {}
    for variant in VARIANTS:
        if variant == "base":
            continue
        sub = df[df.variant == variant]
        rec = {}
        for k in TRACK + ["loss"]:
            col = f"delta.{k}" if k != "loss" else "delta.loss"
            per_sample = sub.groupby("sample_id")[col].mean().to_numpy()
            rec[k] = _signflip_test(per_sample, seed=seed)
        summary[variant] = rec
    # per-domain loss sensitivity
    dom = df[df.variant != "base"].groupby(["domain", "variant"])["delta.loss"].mean().unstack()
    dom.to_csv(out_dir / "loss_delta_by_domain.csv")
    save_json(out_dir / "summary.json", summary)
    return summary
