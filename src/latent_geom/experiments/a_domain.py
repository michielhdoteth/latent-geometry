"""Experiment A: do information domains have reproducible geometric signatures?

Design
  - 8 text domains, one row per sample, grouped 5-fold CV by source family.
  - Feature sets: geometry (token trajectories), layer geometry (type-B
    trajectories), surface (format/position statistics), lexical (TF-IDF),
    and combinations.
  - Permutation tests permute domain labels while keeping family groups.
  - The key confirmatory test is the PAIRED gain of geometry over a baseline
    under identical label permutations, which controls for the baseline's
    own above-chance performance.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ..config import AGG_DIR, save_json
from ..data.domains import TEXT_DOMAINS
from ..stats import bh_correction, permutation_test
from .common import (
    available,
    corpus_texts,
    feature_matrix,
    grouped_cv_score,
    load_manifest,
    load_table,
    make_classifier,
    per_class_report,
    primary_columns,
    sample_layer_features,
    text_domains_only,
)


# ------------------------------------------------------------------ surfaces
def surface_features(texts: pd.Series) -> pd.DataFrame:
    rows = []
    for sid, t in texts.items():
        t = t or ""
        words = t.split()
        lines = t.splitlines() or [""]
        n = max(len(t), 1)
        punct = sum(ch in ".,;:!?()[]{}<>-_/\\|@#$%^&*+=" for ch in t)
        rows.append(
            {
                "sample_id": sid,
                "n_chars": len(t),
                "n_words": len(words),
                "n_lines": len(lines),
                "mean_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
                "std_word_len": float(np.std([len(w) for w in words])) if words else 0.0,
                "unique_word_ratio": len(set(words)) / max(len(words), 1),
                "newline_frac": t.count("\n") / n,
                "punct_frac": punct / n,
                "digit_frac": sum(ch.isdigit() for ch in t) / n,
                "alpha_frac": sum(ch.isalpha() for ch in t) / n,
                "space_frac": t.count(" ") / n,
                "mean_line_len": float(np.mean([len(line) for line in lines])),
                "quote_count": t.count('"') + t.count("'"),
                "bracket_count": t.count("(") + t.count("[") + t.count("{"),
                "colon_count": t.count(":"),
            }
        )
    return pd.DataFrame(rows).set_index("sample_id")


# ------------------------------------------------------------------ features
def _geometry_frame(model_key: str, corpus_tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    tl = load_table(model_key, corpus_tag, "token_layer_metrics")
    cols = primary_columns(tl)
    geo = sample_layer_features(tl, cols)
    lt = load_table(model_key, corpus_tag, "layer_token_metrics")
    lt_cols = [c for c in lt.columns if c.startswith("lt.") and c.endswith(".mean")]
    lt_small = lt[["sample_id", "domain", "split", "family"] + lt_cols].copy()
    lt_small = lt_small.rename(columns={c: c.replace("lt.", "ltfeat.").replace(".mean", "") for c in lt_cols})
    return geo, lt_small


def _matrix(df: pd.DataFrame, ids: list[str], prefix: str) -> np.ndarray:
    sub = df.set_index("sample_id").loc[ids]
    cols = [
        c
        for c in sub.columns
        if c.startswith(prefix) and c != "loss" and pd.api.types.is_numeric_dtype(sub[c])
    ]
    return feature_matrix(sub, cols)


def _lexical_pipeline(seed: int = 0) -> Pipeline:
    from sklearn.linear_model import LogisticRegression

    vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=30000)),
        ]
    )
    # TF-IDF output is sparse: no centering scaler, logistic regression handles it.
    return Pipeline([("tfidf", vec), ("clf", LogisticRegression(max_iter=3000, C=1.0, random_state=seed))])


def _score_lexical(texts: list[str], y: np.ndarray, groups: np.ndarray, seed: int) -> float:
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import cross_val_predict, GroupKFold

    cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    pred = cross_val_predict(_lexical_pipeline(seed), texts, y, groups=groups, cv=cv)
    return float(balanced_accuracy_score(y, pred))


def _score_matrix(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> float:
    return grouped_cv_score(X, y, groups, seed=seed)


def run_exp_a(model_key: str, corpus_tag: str = "exploratory", n_perm: int = 50, seed: int = 0) -> dict:
    assert available(model_key, corpus_tag), f"no extraction for {model_key}/{corpus_tag}"
    man = load_manifest(model_key, corpus_tag)
    n_per = man["config"]["n_per_domain"]
    corpus_seed = man["config"].get("corpus_seed", 0)
    texts = corpus_texts(n_per, corpus_seed)
    geo, lt = _geometry_frame(model_key, corpus_tag)
    surf = surface_features(pd.Series(texts))

    geo = text_domains_only(geo)
    lt = text_domains_only(lt)
    ids = sorted(set(geo["sample_id"]) & set(texts) & set(surf.index))
    meta = geo.set_index("sample_id").loc[ids]
    y = meta["domain"].to_numpy()
    groups = meta["family"].to_numpy()
    labels = list(meta["domain"].unique())
    y_code = np.array([labels.index(v) for v in y])
    text_list = [texts[sid] for sid in ids]

    X_geo = _matrix(geo, ids, "")
    X_lt = _matrix(lt, ids, "ltfeat.")
    X_surf = surf.loc[ids].to_numpy(dtype=float)

    feature_sets = {
        "surface": X_surf,
        "geometry": X_geo,
        "layer_geometry": X_lt,
        "surface+geometry": np.hstack([X_surf, X_geo]),
        "geometry+layer_geometry": np.hstack([X_geo, X_lt]),
    }
    results: dict[str, dict] = {}
    for name, X in feature_sets.items():
        score = _score_matrix(X, y_code, groups, seed)
        null = []
        rng = np.random.default_rng(seed)
        for _ in range(n_perm):
            yp = rng.permutation(y_code)
            null.append(_score_matrix(X, yp, groups, seed))
        null = np.array(null)
        results[name] = {
            "score": score,
            "null_mean": float(null.mean()),
            "null_p95": float(np.quantile(null, 0.95)),
            "p_value": float((1 + np.sum(null >= score)) / (n_perm + 1)),
            "gain_over_null": float(score - null.mean()),
        }
    # lexical baseline (text input, TF-IDF inside CV)
    lex_score = _score_lexical(text_list, y_code, groups, seed)
    rng = np.random.default_rng(seed + 1)
    lex_null = np.array([_score_lexical(text_list, rng.permutation(y_code), groups, seed) for _ in range(n_perm)])
    results["lexical"] = {
        "score": lex_score,
        "null_mean": float(lex_null.mean()),
        "null_p95": float(np.quantile(lex_null, 0.95)),
        "p_value": float((1 + np.sum(lex_null >= lex_score)) / (n_perm + 1)),
        "gain_over_null": float(lex_score - lex_null.mean()),
    }

    # paired gain tests: same label permutations for baseline and baseline+geometry
    def paired_gain(base_matrix, aug_matrix, base_lexical=False):
        observed = _score_matrix(aug_matrix, y_code, groups, seed) - (
            _score_lexical(text_list, y_code, groups, seed) if base_lexical else _score_matrix(base_matrix, y_code, groups, seed)
        )
        rng = np.random.default_rng(seed + 2)
        null = []
        for _ in range(n_perm):
            yp = rng.permutation(y_code)
            base = _score_lexical(text_list, yp, groups, seed) if base_lexical else _score_matrix(base_matrix, yp, groups, seed)
            aug = _score_matrix(aug_matrix, yp, groups, seed)
            null.append(aug - base)
        null = np.array(null)
        return {
            "delta": float(observed),
            "null_mean": float(null.mean()),
            "p_value": float((1 + np.sum(null >= observed)) / (n_perm + 1)),
        }

    results["gain_geometry_over_surface"] = paired_gain(X_surf, np.hstack([X_surf, X_geo]))
    results["gain_geometry_over_lexical"] = paired_gain(None, np.hstack([X_geo, X_surf]), base_lexical=True)

    # multiple-comparison correction across the main feature sets
    keys = list(feature_sets) + ["lexical"]
    q = bh_correction([results[k]["p_value"] for k in keys])
    for k, qv in zip(keys, q):
        results[k]["q_value"] = float(qv)

    # per-class report for geometry
    report = per_class_report(X_geo, y_code, groups, seed)
    report["label"] = report["label"].astype(str).map(lambda v: labels[int(v)] if v.isdigit() and int(v) < len(labels) else v)

    out_dir = AGG_DIR / "exp_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / f"{model_key}_{corpus_tag}.json", results)
    report.to_csv(out_dir / f"{model_key}_{corpus_tag}_per_class.csv", index=False)
    return results
