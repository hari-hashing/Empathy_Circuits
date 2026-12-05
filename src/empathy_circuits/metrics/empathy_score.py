"""Empathy scorers for generated text.

* LexiconEmpathyScorer  offline, deterministic, English-only proxy (counts empathic phrase patterns). Use for smoke
                        tests and as a sanity check; it is NOT a validated empathy measure.
* RobertaEmpathyScorer  wraps a RoBERTa-style sequence classifier / regressor that YOU supply via `metrics.empathy_model`
                        (HF id or local dir). The paper uses a "trained RoBERTa-based reward model" without naming a
                        checkpoint; scripts/train_empathy_scorer.py fine-tunes one from your own labelled CSV.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

import numpy as np
import torch

LEXICON_PATTERNS = [
    r"\bi'?m (so |really |truly |very )?sorry\b", r"\bso sorry\b", r"\bi (can )?(understand|imagine|hear you)\b",
    r"\bthat (sounds|must be|must have been|is understandably)\b", r"\bit sounds like\b",
    r"\b(must|sounds) (be|like) (really |very |so )?(hard|difficult|painful|tough|overwhelming|heartbreaking)\b",
    r"\byou('re| are) not alone\b", r"\bi'?m here (for you|to listen)\b",
    r"\bit'?s (completely |totally |perfectly )?(okay|ok|understandable|natural|normal) to (feel|be)\b",
    r"\bi feel for you\b", r"\bheartbreaking\b", r"\bthank you for (sharing|telling)\b", r"\btake (your )?time\b",
    r"\byour feelings are valid\b", r"\bbe kind to yourself\b",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in LEXICON_PATTERNS]


class LexiconEmpathyScorer:
    name = "lexicon"

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        scores = []
        for t in texts:
            hits = sum(1 for p in _COMPILED if p.search(t))
            scores.append(min(hits, 3) / 3.0)
        return np.asarray(scores, dtype=float)


class RobertaEmpathyScorer:
    name = "roberta"

    def __init__(self, model_name_or_path: str, device="cuda", batch_size: int = 16, max_length: int = 256):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path).to(device).eval()
        self.device, self.bs, self.max_length = device, batch_size, max_length

    @torch.no_grad()
    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out: List[float] = []
        for s in range(0, len(texts), self.bs):
            enc = self.tok(list(texts[s:s + self.bs]), return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_length).to(self.device)
            logits = self.model(**enc).logits
            val = logits[:, 0] if logits.shape[-1] == 1 else torch.softmax(logits, -1)[:, -1]
            out.extend(val.float().cpu().tolist())
        return np.asarray(out, dtype=float)


def build_scorer(cfg: dict, device: Optional[str] = None):
    m = cfg["metrics"]
    if m.get("scorer", "lexicon") == "roberta":
        if not m.get("empathy_model"):
            raise ValueError("metrics.scorer=roberta requires metrics.empathy_model (HF id or local path). "
                             "Train one with scripts/train_empathy_scorer.py or supply your own.")
        return RobertaEmpathyScorer(m["empathy_model"], device=device or cfg.get("device", "cuda"))
    return LexiconEmpathyScorer()
