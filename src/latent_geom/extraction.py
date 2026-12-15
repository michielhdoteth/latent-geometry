"""Resumable extraction of hidden-state trajectories and derived metrics.

Raw activations are stored per sample as float16 npz (separate from any
derived quantity). Derived metric tables are stored as parquet when
pyarrow is available, otherwise CSV.

Trajectory types are kept strictly separate:
  A  token trajectory   : positions within one layer        -> token_layer table
  B  layer trajectory   : layers for one token               -> layer_token table
  C  generation trajectory : generated positions within a layer -> generation table
"""
from __future__ import annotations

import gc
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AGG_DIR, RAW_DIR, load_json, save_json, sha256_text, set_determinism
from .data.domains import ALL_DOMAINS, Sample, build_corpus, corpus_manifest
from .metrics import trajectory_metrics
from .models.adapter import Encoded, ModelAdapter
from .models.registry import Registry

try:  # pyarrow presence decides the table format
    import pyarrow  # noqa: F401

    TABLE_FMT = "parquet"
except Exception:  # pragma: no cover
    TABLE_FMT = "csv"


# --------------------------------------------------------------- serialization
def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if TABLE_FMT == "parquet":
        df.to_parquet(path.with_suffix(".parquet"), index=False)
    else:
        df.to_csv(path.with_suffix(".csv"), index=False)


def _read_table(path: Path) -> pd.DataFrame:
    if path.with_suffix(".parquet").exists():
        return pd.read_parquet(path.with_suffix(".parquet"))
    if path.with_suffix(".csv").exists():
        return pd.read_csv(path.with_suffix(".csv"))
    raise FileNotFoundError(path)


def run_dir(model_key: str, corpus_tag: str) -> Path:
    return RAW_DIR / model_key / corpus_tag


def activation_path(model_key: str, corpus_tag: str, sample_id: str) -> Path:
    return run_dir(model_key, corpus_tag) / "activations" / f"{sample_id}.npz"


def save_activation(path: Path, hidden: np.ndarray, enc: Encoded, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        hidden=hidden.astype(np.float16),
        token_ids=enc.token_ids.astype(np.int32),
        offsets=enc.offsets.astype(np.int32),
        tokens=np.asarray(enc.tokens, dtype=object),
        **{k: np.asarray(v) for k, v in extra.items() if isinstance(v, (int, float, str, np.ndarray))},
    )


def load_activation(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- aggregation
def _mean_metrics(rows: list[dict]) -> dict[str, float]:
    df = pd.DataFrame(rows)
    out = {}
    for col in df.columns:
        vals = pd.to_numeric(df[col], errors="coerce")
        out[col] = float(vals.mean(skipna=True)) if vals.notna().any() else float("nan")
    return out


def _nanmean_std(rows: list[dict], key: str) -> tuple[float, float]:
    vals = np.array([r.get(key, np.nan) for r in rows], dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(vals.mean()), float(vals.std())


# ---------------------------------------------------------------- configuration
@dataclass
class ExtractionConfig:
    model_key: str
    corpus_tag: str = "exploratory"
    n_per_domain: int = 25
    max_tokens: int = 64
    min_tokens: int = 16
    dtype: str | None = None
    corpus_seed: int = 0
    overwrite: bool = False
    generation: bool = False
    gen_samples_per_domain: int = 5
    gen_new_tokens: int = 24
    limit: int | None = None
    metrics_sample_limit: int | None = None
    registry_key: str | None = None
    revision: str | None = None


# ------------------------------------------------------------------ procedural
def _materialize(
    adapter: ModelAdapter,
    sample: Sample,
    text_enc: dict[str, Encoded],
    unigram_probs: np.ndarray,
    rng: np.random.Generator,
    max_tokens: int,
) -> Encoded:
    if sample.kind == "text":
        return text_enc[sample.sample_id]
    T = max_tokens
    if sample.kind == "shuffled":
        src = text_enc[sample.source_sample_id]
        ids = src.token_ids[:T].copy()
        perm = rng.permutation(len(ids))
        ids = ids[perm]
        offsets = src.offsets[:T][perm]
        tokens = [src.tokens[i] for i in perm]
        return Encoded(
            token_ids=ids.astype(np.int32),
            tokens=tokens,
            offsets=offsets.astype(np.int32),
            text=src.text,
            n_chars=src.n_chars,
        )
    if sample.kind == "random":
        ids = rng.choice(len(unigram_probs), size=T, p=unigram_probs).astype(np.int32)
        tokens = [str(t) for t in adapter.tokenizer.convert_ids_to_tokens(ids)]
        offsets = np.zeros((T, 2), dtype=np.int32)
        return Encoded(token_ids=ids, tokens=tokens, offsets=offsets, text="", n_chars=0)
    raise ValueError(sample.kind)


# ------------------------------------------------------------------------ run
def run_extraction(cfg: ExtractionConfig) -> dict:
    set_determinism(cfg.corpus_seed)
    reg = Registry.load()
    spec = reg.get(cfg.registry_key or cfg.model_key)
    if cfg.revision:
        from dataclasses import replace

        spec = replace(spec, revision=cfg.revision, key=cfg.model_key)
    out = run_dir(cfg.model_key, cfg.corpus_tag)
    out.mkdir(parents=True, exist_ok=True)

    samples = build_corpus(n_per_domain=cfg.n_per_domain, seed=cfg.corpus_seed)
    manifest = corpus_manifest(samples)
    save_json(out / "corpus_manifest.json", {k: v for k, v in manifest.items() if k != "samples"})
    if cfg.limit:
        samples = samples[: cfg.limit]

    adapter = ModelAdapter(spec, dtype=cfg.dtype).load()
    t_start = time.time()

    # Pre-encode every text sample once (also needed for unigram-matched controls).
    text_enc: dict[str, Encoded] = {}
    unigram = Counter()
    for s in samples:
        if s.kind == "text":
            enc = adapter.encode(s.text, max_tokens=cfg.max_tokens)
            if enc is not None:
                text_enc[s.sample_id] = enc
                unigram.update(int(t) for t in enc.token_ids)
    vocab = len(adapter.tokenizer)
    counts = np.zeros(vocab, dtype=np.float64)
    for tok_id, c in unigram.items():
        if 0 <= tok_id < vocab:
            counts[tok_id] = c
    if counts.sum() == 0:
        counts[:] = 1.0
    unigram_probs = counts / counts.sum()

    tl_rows: list[dict] = []
    lt_rows: list[dict] = []
    gen_rows: list[dict] = []
    summary: list[dict] = []
    n_done = n_skipped = n_failed = 0
    n_metric_resumed = 0
    max_abs_seen = 0.0
    gen_counts: Counter = Counter()

    for si, sample in enumerate(samples):
        apath = activation_path(cfg.model_key, cfg.corpus_tag, sample.sample_id)
        rng = np.random.default_rng(sample.seed)
        try:
            enc = _materialize(adapter, sample, text_enc, unigram_probs, rng, cfg.max_tokens)
        except Exception:
            n_failed += 1
            continue
        if enc is None or len(enc.token_ids) < cfg.min_tokens:
            n_failed += 1
            continue
        metrics_dir = out / "metrics"
        tl_shard = metrics_dir / f"{sample.sample_id}_tl.parquet"
        lt_shard = metrics_dir / f"{sample.sample_id}_lt.parquet"
        gen_shard = metrics_dir / f"{sample.sample_id}_gen.parquet"
        if (
            tl_shard.exists()
            and lt_shard.exists()
            and not cfg.overwrite
            and (not cfg.generation or gen_shard.exists())
        ):
            lt_rows.extend(pd.read_parquet(lt_shard).to_dict("records"))
            tl_rows.extend(pd.read_parquet(tl_shard).to_dict("records"))
            if gen_shard.exists():
                gen_rows.extend(pd.read_parquet(gen_shard).to_dict("records"))
                if sample.kind == "text":
                    gen_counts[sample.domain] += 1
            n_metric_resumed += 1
            if (si + 1) % 25 == 0:
                print(f"[{cfg.model_key}] {si + 1}/{len(samples)} samples "
                      f"(metrics resumed={n_metric_resumed})", flush=True)
            continue
        if apath.exists() and not cfg.overwrite:
            data = load_activation(apath)
            hidden = data["hidden"].astype(np.float32)
            loss = float(data["loss"])
            n_skipped += 1
        else:
            ex = adapter.extract(enc)
            hidden = ex.hidden
            loss = float(ex.loss)
            max_abs_seen = max(max_abs_seen, float(np.abs(hidden).max()))
            save_activation(
                apath,
                hidden,
                enc,
                {
                    "loss": ex.loss,
                    "sample_id": sample.sample_id,
                    "domain": sample.domain,
                    "split": sample.split,
                    "family": sample.family,
                    "n_tokens": ex.n_tokens,
                    "seed": sample.seed,
                    "provenance": str(sample.provenance),
                },
            )
            n_done += 1
        L = hidden.shape[0] - 1
        T = hidden.shape[1]

        # A: token trajectory within each layer
        tl_sample = []
        for layer in range(L + 1):
            m = trajectory_metrics(hidden[layer])
            tl_sample.append(
                {
                    "sample_id": sample.sample_id,
                    "domain": sample.domain,
                    "split": sample.split,
                    "family": sample.family,
                    "layer": layer,
                    "relative_depth": layer / L,
                    "n_tokens": T,
                    "loss": loss,
                    **m,
                }
            )
        # B: layer trajectory for each token, summarized across tokens
        per_token = []
        for t in range(T):
            per_token.append(trajectory_metrics(hidden[:, t, :]))
        agg = _mean_metrics(per_token)
        row = {
            "sample_id": sample.sample_id,
            "domain": sample.domain,
            "split": sample.split,
            "family": sample.family,
            "n_tokens": T,
            "loss": loss,
            "n_layers": L + 1,
        }
        for k, v in agg.items():
            row[f"lt.{k}"] = v
        for key in ("raw.path_length", "centered.path_length", "raw.effective_rank", "centered.effective_rank", "raw.two_nn", "raw.angular_path_length", "raw.curvature_mean", "raw.cos_self_global"):
            mu, sd = _nanmean_std(per_token, key)
            row[f"lt.{key}.mean"] = mu
            row[f"lt.{key}.std"] = sd
        summary.append(
            {
                "sample_id": sample.sample_id,
                "domain": sample.domain,
                "split": sample.split,
                "family": sample.family,
                "kind": sample.kind,
                "n_tokens": T,
                "loss": loss,
                "n_chars": len(sample.text),
                "text_sha256": sha256_text(sample.text) if sample.text else None,
            }
        )

        # C: generation trajectory (separate trajectory definition)
        gen_sample = []
        if cfg.generation and sample.kind == "text" and gen_counts[sample.domain] < cfg.gen_samples_per_domain:
            gen_counts[sample.domain] += 1
            prompt = Encoded(
                token_ids=enc.token_ids[:16],
                tokens=enc.tokens[:16],
                offsets=enc.offsets[:16],
                text=enc.text,
                n_chars=enc.n_chars,
            )
            gen = adapter.generate_trajectory(prompt, n_new_tokens=cfg.gen_new_tokens, greedy=True, seed=sample.seed)
            gpath = run_dir(cfg.model_key, cfg.corpus_tag) / "generations" / f"{sample.sample_id}.npz"
            gpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                gpath,
                hidden=gen["hidden"].astype(np.float16),
                token_ids=gen["token_ids"],
                tokens=np.asarray(gen["tokens"], dtype=object),
                prompt_tokens=gen["prompt_tokens"],
            )
            for layer in range(gen["hidden"].shape[0]):
                m = trajectory_metrics(gen["hidden"][layer].astype(np.float32))
                gen_sample.append(
                    {
                        "sample_id": sample.sample_id,
                        "domain": sample.domain,
                        "layer": layer,
                        "relative_depth": layer / (gen["hidden"].shape[0] - 1),
                        "n_generated": gen["hidden"].shape[1],
                        **m,
                    }
                )

        metrics_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(tl_sample).to_parquet(tl_shard, index=False)
        pd.DataFrame([row]).to_parquet(lt_shard, index=False)
        if cfg.generation:
            pd.DataFrame(gen_sample).to_parquet(gen_shard, index=False)
        tl_rows.extend(tl_sample)
        lt_rows.append(row)
        gen_rows.extend(gen_sample)

        if (si + 1) % 25 == 0:
            print(f"[{cfg.model_key}] {si + 1}/{len(samples)} samples "
                  f"(activations done={n_done}, resumed={n_skipped}, failed={n_failed}, metrics resumed={n_metric_resumed})", flush=True)

    _write_table(pd.DataFrame(tl_rows), out / "token_layer_metrics")
    _write_table(pd.DataFrame(lt_rows), out / "layer_token_metrics")
    _write_table(pd.DataFrame(summary), out / "sample_summary")
    if gen_rows:
        _write_table(pd.DataFrame(gen_rows), out / "generation_metrics")

    info = {
        "model": adapter.describe(),
        "config": cfg.__dict__,
        "corpus_sha256": manifest["corpus_sha256"],
        "n_samples_requested": len(samples),
        "n_processed": n_done,
        "n_resumed": n_skipped,
        "n_metric_resumed": n_metric_resumed,
        "n_failed": n_failed,
        "max_abs_hidden": max_abs_seen,
        "table_format": TABLE_FMT,
        "n_token_layer_rows": len(tl_rows),
        "n_layer_token_rows": len(lt_rows),
        "n_generation_rows": len(gen_rows),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "hidden_range_check": "float16 safe" if max_abs_seen < 60000 else "WARNING: float16 overflow risk",
        "extraction_points": "layer 0 = input to first block; layer l>=1 = output of block l-1; pre-final-norm",
    }
    save_json(out / "manifest.json", info)
    adapter.unload()
    gc.collect()
    return info
