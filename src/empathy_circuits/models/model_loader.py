"""Unified loader returning a `LoadedLM` that exposes the pieces every analysis needs (layers, dims, encode, logits)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from ..utils.common import get_dtype, load_registry, resolve_device


def find_decoder_layers(model: nn.Module):
    """Largest ModuleList whose children are *DecoderLayer blocks (the language model, not the vision tower)."""
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0 and type(mod[0]).__name__.endswith("DecoderLayer"):
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is None:
        raise RuntimeError("Could not locate decoder layers; unsupported architecture.")
    return best


def find_final_norm(model: nn.Module, layers_path: str):
    parent_path = layers_path.rsplit(".", 1)[0] if "." in layers_path else ""
    parent = model.get_submodule(parent_path) if parent_path else model
    for attr in ("norm", "final_layernorm", "ln_f", "final_layer_norm"):
        if hasattr(parent, attr):
            return getattr(parent, attr)
    return None


def text_config(model: nn.Module):
    cfg = model.config
    return getattr(cfg, "text_config", None) or cfg


def get_dense_weight(linear: nn.Module) -> torch.Tensor:
    """float32 weight of a Linear, dequantising bitsandbytes 4-bit layers when needed."""
    w = linear.weight
    if hasattr(w, "quant_state"):
        import bitsandbytes as bnb  # type: ignore

        return bnb.functional.dequantize_4bit(w.data, w.quant_state).float()
    return w.detach().float()


def _text_of(item) -> str:
    return item if isinstance(item, str) else item["text"]


def format_prompt(tokenizer, text: str, chat: bool = True):
    """Returns (formatted_text, add_special_tokens). With a chat template the BOS is already in the string."""
    if chat and getattr(tokenizer, "chat_template", None):
        s = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return s, False
    return text, True


def encode_text(tokenizer, items, chat: bool, max_length: int, device) -> dict:
    fm = [format_prompt(tokenizer, _text_of(it), chat) for it in items]
    add_special = fm[0][1]
    enc = tokenizer([f for f, _ in fm], return_tensors="pt", padding=True, truncation=True, max_length=max_length,
                    add_special_tokens=add_special)
    return {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}


@dataclass
class LoadedLM:
    name: str
    model: nn.Module
    tokenizer: Any
    layers: nn.ModuleList
    layers_path: str
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: Optional[int]
    device: torch.device
    dtype: torch.dtype
    final_norm: Optional[nn.Module]
    lm_head: Optional[nn.Module]
    family: str = "text"
    processor: Any = None
    encode_fn: Optional[Callable] = None
    chat: bool = True
    max_length: int = 512
    params_b: Optional[float] = None
    _ltk: Optional[bool] = field(default=None, repr=False)

    def encode(self, items) -> dict:
        if self.encode_fn is not None:
            return self.encode_fn(items)
        return encode_text(self.tokenizer, items, self.chat, self.max_length, self.device)

    def last_logits(self, inputs: dict) -> torch.Tensor:
        """float32 logits at the final position, [B, V]. Uses logits_to_keep=1 when the model supports it."""
        if self._ltk is not False:
            try:
                out = self.model(**inputs, use_cache=False, logits_to_keep=1)
                self._ltk = True
                return out.logits[:, -1].float()
            except TypeError as e:
                if "logits_to_keep" not in str(e) and "unexpected keyword" not in str(e):
                    raise
                self._ltk = False
        out = self.model(**inputs, use_cache=False)
        return out.logits[:, -1].float()


def wrap_model(name, model, tokenizer, device, dtype, family="text", processor=None, encode_fn=None, chat=True, params_b=None) -> LoadedLM:
    layers_path, layers = find_decoder_layers(model)
    cfg = text_config(model)
    n_heads = cfg.num_attention_heads
    d_model = cfg.hidden_size
    head_dim = getattr(cfg, "head_dim", None) or d_model // n_heads
    return LoadedLM(
        name=name, model=model, tokenizer=tokenizer, layers=layers, layers_path=layers_path, d_model=d_model,
        n_layers=len(layers), n_heads=n_heads, n_kv_heads=getattr(cfg, "num_key_value_heads", None) or n_heads,
        head_dim=head_dim, d_ff=getattr(cfg, "intermediate_size", None), device=device, dtype=dtype,
        final_norm=find_final_norm(model, layers_path), lm_head=model.get_output_embeddings(), family=family,
        processor=processor, encode_fn=encode_fn, chat=chat, params_b=params_b,
    )


def quant_config(q: Optional[str], dtype: torch.dtype):
    if q in (None, "none"):
        return None
    from transformers import BitsAndBytesConfig

    if q == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                                  bnb_4bit_use_double_quant=True)
    if q == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError(q)


def load_lm(name: str, registry: Optional[dict] = None, device: str = "cuda", dtype: str = "bfloat16",
            quantization: Optional[str] = "auto", attn_implementation: Optional[str] = None, chat: bool = True) -> LoadedLM:
    """`name`: registry key (llms or vlms), a HF id, or a local directory."""
    registry = registry or load_registry()
    if name in registry.get("vlms", {}):
        from .vlm_loader import load_vlm

        return load_vlm(name, registry["vlms"][name], device, dtype, quantization, attn_implementation)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    entry = registry.get("llms", {}).get(name, {})
    hf_id = entry.get("hf_id", name)
    q = entry.get("quantization") if quantization == "auto" else quantization
    dev, dt = resolve_device(device), get_dtype(dtype)
    kwargs: dict = {"torch_dtype": dt}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    qc = quant_config(q, dt)
    if qc is not None:
        kwargs["quantization_config"] = qc
    if dev.type == "cuda":
        kwargs["device_map"] = {"": dev.index or 0}
    model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
    if dev.type != "cuda" and qc is None:
        model.to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    tok.padding_side, tok.truncation_side = "left", "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return wrap_model(name, model, tok, dev, dt, chat=chat, params_b=entry.get("params_b"))


def load_lm_from_cfg(cfg: dict, model_key: str) -> LoadedLM:
    return load_lm(model_key, device=cfg["device"], dtype=cfg["dtype"], quantization=cfg.get("quantization", "auto"),
                   attn_implementation=cfg.get("attn_implementation"))
