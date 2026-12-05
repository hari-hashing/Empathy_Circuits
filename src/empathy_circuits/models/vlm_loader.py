"""Loaders for open vision-language models that use native Hugging Face classes.

Families: llava (LLaVA-1.5 7B/13B), instructblip (InstructBLIP-Vicuna-7B), qwen2_vl (Qwen2-VL-7B-Instruct).
`LoadedLM.encode(items)` accepts items {"text": str, "image": path | PIL.Image | None}; a batch must be homogeneous
(all with images or all text-only). Use batch size 1 if you want zero padding.
"""
from __future__ import annotations

from typing import Optional

import torch

from ..utils.common import get_dtype, resolve_device
from .model_loader import LoadedLM, quant_config, wrap_model


def load_image(ref):
    from PIL import Image

    if ref is None:
        return None
    if isinstance(ref, (str,)) or hasattr(ref, "__fspath__"):
        return Image.open(ref).convert("RGB")
    return ref.convert("RGB")


def _model_class(family: str):
    import transformers as T

    names = {"llava": ["LlavaForConditionalGeneration"],
             "instructblip": ["InstructBlipForConditionalGeneration"],
             "qwen2_vl": ["Qwen2VLForConditionalGeneration"]}.get(family, [])
    names += ["AutoModelForImageTextToText", "AutoModelForVision2Seq"]
    for n in names:
        if hasattr(T, n):
            return getattr(T, n)
    raise RuntimeError(f"No model class available for family {family}")


def _format_prompt(family: str, processor, text: str, has_image: bool) -> str:
    if family in ("llava", "qwen2_vl"):
        content = ([{"type": "image"}] if has_image else []) + [{"type": "text", "text": text}]
        tmpl = getattr(processor, "chat_template", None) or getattr(processor.tokenizer, "chat_template", None)
        if tmpl:
            return processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        return f"USER: {'<image>' if has_image else ''}\n{text} ASSISTANT:"
    return text   # instructblip: plain instruction text


def make_vlm_encoder(family: str, processor, device, dtype, blank_image_for_text: bool = False):
    from PIL import Image

    def encode(items):
        texts, images = [], []
        for it in items:
            it = {"text": it} if isinstance(it, str) else it
            img = load_image(it.get("image"))
            if img is None and blank_image_for_text:
                img = Image.new("RGB", (224, 224), (128, 128, 128))
            texts.append(_format_prompt(family, processor, it["text"], img is not None))
            images.append(img)
        has = [im is not None for im in images]
        if any(has) and not all(has):
            raise ValueError("Mixed image / text-only batch is not supported; split the batch by modality.")
        kw = {"images": images} if all(has) else {}
        enc = processor(text=texts, return_tensors="pt", padding=True, **kw)
        out = {}
        for k, v in enc.items():
            if isinstance(v, torch.Tensor):
                v = v.to(device)
                if v.is_floating_point():
                    v = v.to(dtype)
                out[k] = v
        return out

    return encode


def load_vlm(name: str, entry: dict, device: str = "cuda", dtype: str = "bfloat16", quantization: Optional[str] = "auto",
             attn_implementation: Optional[str] = None) -> LoadedLM:
    from transformers import AutoProcessor

    hf_id, family = entry["hf_id"], entry["family"]
    dev, dt = resolve_device(device), get_dtype(dtype)
    q = entry.get("quantization") if quantization == "auto" else quantization
    processor = AutoProcessor.from_pretrained(hf_id, **entry.get("processor_kwargs", {}))
    kwargs: dict = {"torch_dtype": dt}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    qc = quant_config(q, dt)
    if qc is not None:
        kwargs["quantization_config"] = qc
    if dev.type == "cuda":
        kwargs["device_map"] = {"": dev.index or 0}
    model = _model_class(family).from_pretrained(hf_id, **kwargs)
    if dev.type != "cuda" and qc is None:
        model.to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = processor.tokenizer
    tok.padding_side, tok.truncation_side = "left", "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = make_vlm_encoder(family, processor, dev, dt, entry.get("blank_image_for_text", False))
    return wrap_model(name, model, tok, dev, dt, family=family, processor=processor, encode_fn=enc, params_b=entry.get("params_b"))
