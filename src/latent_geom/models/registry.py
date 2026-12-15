"""Model registry: architecture metadata verified against the Hugging Face Hub."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from ..config import CONFIG_DIR, load_yaml


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    family: str
    generation: str
    params_m: float
    hidden_size: int
    num_layers: int
    num_heads: int | None
    vocab_size: int
    license: str
    architecture: str
    tokenizer: str
    release_date: str | None = None
    revision: str = "main"
    dtype: str = "float16"
    native_dtype: str = "float32"
    notes: str = ""
    status: str = "verified"

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def short(self) -> str:
        return self.key


@dataclass
class Registry:
    models: dict[str, ModelSpec] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Registry":
        path = Path(path) if path else CONFIG_DIR / "models.yaml"
        raw = load_yaml(path)
        models = {}
        for key, entry in raw["models"].items():
            entry = dict(entry)
            entry.setdefault("key", key)
            models[key] = ModelSpec(**entry)
        return cls(models=models)

    def get(self, key: str) -> ModelSpec:
        if key not in self.models:
            raise KeyError(f"unknown model {key!r}; known: {sorted(self.models)}")
        return self.models[key]

    def keys(self):
        return list(self.models)

    def by_family(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for k, spec in self.models.items():
            out.setdefault(spec.family, []).append(k)
        return out
