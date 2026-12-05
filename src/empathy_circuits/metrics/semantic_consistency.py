"""Coherence metrics: BERTScore vs un-intervened outputs, and perplexities."""
from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Optional, Sequence

import torch

_BERT_CACHE = {}


def bertscore_f1(cands: Sequence[str], refs: Sequence[str], model_type: str = "roberta-large", device: Optional[str] = None) -> float:
    from bert_score import BERTScorer

    key = (model_type, device)
    if key not in _BERT_CACHE:
        _BERT_CACHE[key] = BERTScorer(model_type=model_type, lang="en", device=device)
    cands = [c if c.strip() else "." for c in cands]
    refs = [r if r.strip() else "." for r in refs]
    _, _, f1 = _BERT_CACHE[key].score(list(cands), list(refs))
    return float(f1.mean())


@torch.no_grad()
def completion_perplexity(lm, items: Sequence, completions: Sequence[str], batch_size: int = 8, ctx=None) -> float:
    """Perplexity of `completions` given the (chat-formatted) prompts. Prompt tokens are left-padded, completions right-padded."""
    tok = lm.tokenizer
    nll, count = 0.0, 0
    for s in range(0, len(items), batch_size):
        chunk, comps = list(items[s:s + batch_size]), list(completions[s:s + batch_size])
        enc = lm.encode(chunk)
        cids = [tok(c, add_special_tokens=False, return_tensors="pt")["input_ids"][0] for c in comps]
        cmax = max(1, max(len(c) for c in cids))
        B, Tp = enc["input_ids"].shape
        pad = tok.pad_token_id
        c_ids = torch.full((B, cmax), pad, dtype=torch.long)
        c_mask = torch.zeros((B, cmax), dtype=torch.long)
        for i, c in enumerate(cids):
            c_ids[i, :len(c)] = c
            c_mask[i, :len(c)] = 1
        c_ids, c_mask = c_ids.to(enc["input_ids"].device), c_mask.to(enc["input_ids"].device)
        inputs = dict(enc)
        inputs["input_ids"] = torch.cat([enc["input_ids"], c_ids], 1)
        inputs["attention_mask"] = torch.cat([enc["attention_mask"], c_mask], 1)
        with (ctx if ctx is not None else nullcontext()):
            logits = lm.model(**inputs, use_cache=False).logits[:, Tp - 1:-1].float()
        logp = torch.log_softmax(logits, -1).gather(-1, c_ids.unsqueeze(-1)).squeeze(-1)
        nll += float(-(logp * c_mask).sum())
        count += int(c_mask.sum())
    return math.exp(nll / max(count, 1))


@torch.no_grad()
def text_perplexity(lm, texts: Sequence[str], batch_size: int = 8, ctx=None) -> float:
    """Perplexity of raw (no chat template) texts, optionally under an intervention. Measures general LM health."""
    tok = lm.tokenizer
    nll, count = 0.0, 0
    for s in range(0, len(texts), batch_size):
        enc = tok(list(texts[s:s + batch_size]), return_tensors="pt", padding=True, truncation=True, max_length=lm.max_length)
        ids, mask = enc["input_ids"].to(lm.device), enc["attention_mask"].to(lm.device)
        with (ctx if ctx is not None else nullcontext()):
            logits = lm.model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float()
        logp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        m = mask[:, 1:].float()
        nll += float(-(logp * m).sum())
        count += int(m.sum())
    return math.exp(nll / max(count, 1))
