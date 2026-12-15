"""Architecture-independent Hugging Face model adapter and hidden-state capture.

Extraction points (documented once, used everywhere):
  layer 0     : the input to the first transformer block (post-embedding,
                including any positional embedding added before the block).
  layer l>=1  : the output residual stream of transformer block l-1.
These are pre-final-normalization residual states, so they are comparable
across architectures even when final norms differ.

The adapter never assumes a module layout. It discovers the decoder block
ModuleList by walking named_modules, which handles plain causal LMs
(GPT-2, OPT, Pythia, Qwen2/3) and multimodal wrappers with a nested text
backbone (Qwen3.5) alike.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import torch
from torch import nn

from .registry import ModelSpec


def _first_tensor(out: Any) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, torch.Tensor):
                return item
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    return None


def find_decoder_blocks(model: nn.Module, expected_layers: int | None = None) -> tuple[str, nn.ModuleList]:
    """Locate the transformer block ModuleList without architecture assumptions."""
    candidates: list[tuple[str, nn.ModuleList]] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.ModuleList) or len(module) < 2:
            continue
        # A decoder block list contains modules with attention-like children.
        child = module[0]
        child_names = " ".join(n for n, _ in child.named_children()).lower()
        cls = type(child).__name__.lower()
        if any(k in child_names for k in ("attn", "attention")) or "layer" in cls or "block" in cls:
            candidates.append((name, module))
    if not candidates:
        raise RuntimeError("could not locate decoder blocks in model")
    if expected_layers is not None:
        exact = [c for c in candidates if len(c[1]) == expected_layers]
        if exact:
            candidates = exact
    # Prefer the longest block list (the text backbone, not a vision tower).
    candidates.sort(key=lambda c: len(c[1]), reverse=True)
    return candidates[0]


class _Capture:
    """Forward hooks that record block inputs and outputs."""

    def __init__(self, blocks: nn.ModuleList):
        self.blocks = blocks
        self.inputs: dict[int, torch.Tensor] = {}
        self.outputs: dict[int, torch.Tensor] = {}
        self.handles: list[Any] = []

    def _pre(self, idx: int):
        def hook(_mod, args):
            t = _first_tensor(args)
            if t is not None:
                self.inputs[idx] = t.detach()

        return hook

    def _post(self, idx: int):
        def hook(_mod, _args, out):
            t = _first_tensor(out)
            if t is not None:
                self.outputs[idx] = t.detach()

        return hook

    def __enter__(self):
        for i, block in enumerate(self.blocks):
            self.handles.append(block.register_forward_pre_hook(self._pre(i)))
            self.handles.append(block.register_forward_hook(self._post(i)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def stack(self) -> np.ndarray:
        """Return (n_layers+1, T, d): block-0 input, then each block output."""
        if 0 not in self.inputs:
            raise RuntimeError("first block input was not captured")
        seq = [self.inputs[0]]
        for i in range(len(self.blocks)):
            if i not in self.outputs:
                raise RuntimeError(f"block {i} output was not captured")
            seq.append(self.outputs[i])
        arr = torch.stack([s[0].float().cpu() for s in seq], dim=0)  # (L+1, T, d)
        return arr.numpy()


@dataclass
class Encoded:
    """One tokenized sample under one model."""

    token_ids: np.ndarray  # (T,)
    tokens: list[str]
    offsets: np.ndarray  # (T, 2) character spans in the prepared text
    text: str
    n_chars: int


@dataclass
class Extraction:
    """Hidden states and derived scalars for one sample."""

    hidden: np.ndarray  # (L+1, T, d) float32
    loss: float
    n_tokens: int
    meta: dict = field(default_factory=dict)


class ModelAdapter:
    def __init__(self, spec: ModelSpec, device: str | None = None, dtype: str | None = None):
        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype_name = dtype or spec.dtype
        self.dtype = getattr(torch, self.dtype_name)
        self.model: nn.Module | None = None
        self.tokenizer = None
        self.blocks: nn.ModuleList | None = None
        self.block_path: str | None = None

    # ------------------------------------------------------------------ load
    def load(self) -> "ModelAdapter":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.spec.hf_id, revision=self.spec.revision, trust_remote_code=False
        )
        kwargs = dict(
            revision=self.spec.revision,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.spec.hf_id, **kwargs)
        except Exception:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(self.spec.hf_id, **kwargs)
        self.model.to(self.device)
        self.model.eval()
        self.block_path, self.blocks = find_decoder_blocks(self.model, self.spec.num_layers)
        self.load_seconds = time.time() - t0
        return self

    def unload(self) -> None:
        import gc

        self.model = None
        self.blocks = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @property
    def n_layers(self) -> int:
        return len(self.blocks) if self.blocks is not None else self.spec.num_layers

    @property
    def hidden_size(self) -> int:
        return self.spec.hidden_size

    def describe(self) -> dict:
        return {
            **self.spec.to_dict(),
            "device": self.device,
            "extraction_dtype": self.dtype_name,
            "block_path": self.block_path,
            "discovered_layers": self.n_layers,
        }

    # ------------------------------------------------------------- tokenize
    def encode(self, text: str, max_tokens: int = 64, min_tokens: int = 8) -> Encoded | None:
        tok = self.tokenizer
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = enc["input_ids"]
        offsets = enc.get("offset_mapping")
        if offsets is None:
            offsets = [(0, 0)] * len(ids)
        if len(ids) < min_tokens:
            return None
        ids = ids[:max_tokens]
        offsets = [tuple(o) for o in offsets[:max_tokens]]
        toks = tok.convert_ids_to_tokens(ids)
        return Encoded(
            token_ids=np.asarray(ids, dtype=np.int32),
            tokens=[str(t) for t in toks],
            offsets=np.asarray(offsets, dtype=np.int32),
            text=text,
            n_chars=len(text),
        )

    # -------------------------------------------------------------- forward
    def extract(self, enc: Encoded) -> Extraction:
        assert self.model is not None and self.blocks is not None
        input_ids = torch.as_tensor(enc.token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        attn = torch.ones_like(input_ids)
        with torch.inference_mode(), _Capture(self.blocks) as cap:
            out = self.model(input_ids=input_ids, attention_mask=attn, use_cache=False, return_dict=True)
        hidden = cap.stack()
        loss = self._loss(out.logits, input_ids)
        return Extraction(
            hidden=hidden,
            loss=loss,
            n_tokens=len(enc.token_ids),
            meta={"block_path": self.block_path},
        )

    def _loss(self, logits: torch.Tensor, input_ids: torch.Tensor) -> float:
        logits = logits[0, :-1].float()
        target = input_ids[0, 1:]
        logp = torch.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        return float(nll.mean().item())

    # ------------------------------------------------------------ generation
    def generate_trajectory(
        self, enc: Encoded, n_new_tokens: int = 32, greedy: bool = True, seed: int = 0
    ) -> dict:
        """Autoregressive generation while capturing per-step hidden states.

        Returns hidden (L+1, n_new, d) for the generated positions only, plus
        the generated token ids and their decoded strings.
        """
        assert self.model is not None and self.blocks is not None
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        input_ids = torch.as_tensor(enc.token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        past = None
        generated: list[int] = []
        steps: list[np.ndarray] = []
        cur = input_ids
        for _ in range(n_new_tokens):
            with torch.inference_mode(), _Capture(self.blocks) as cap:
                out = self.model(input_ids=cur, use_cache=True, past_key_values=past, return_dict=True)
            past = out.past_key_values
            steps.append(cap.stack()[:, -1:, :])  # last position only
            logits = out.logits[0, -1].float()
            if greedy:
                nxt = int(torch.argmax(logits))
            else:
                probs = torch.softmax(logits / 0.8, dim=-1).cpu()
                nxt = int(torch.multinomial(probs, 1, generator=g))
            generated.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
        hidden = np.concatenate(steps, axis=1)  # (L+1, n_new, d)
        return {
            "hidden": hidden,
            "token_ids": np.asarray(generated, dtype=np.int32),
            "tokens": [str(t) for t in self.tokenizer.convert_ids_to_tokens(generated)],
            "prompt_tokens": len(enc.token_ids),
        }

    # --------------------------------------------------------------- logits
    def next_token_logprobs(self, enc: Encoded) -> np.ndarray:
        """Log-probabilities of each observed token given its prefix (T,)."""
        assert self.model is not None
        input_ids = torch.as_tensor(enc.token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            out = self.model(input_ids=input_ids, use_cache=False, return_dict=True)
        logp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1).cpu().numpy()
        target = enc.token_ids[1:]
        return logp[np.arange(len(target)), target]
