"""Evaluate one intervention condition on a set of prompts (generation + logit-proxy + coherence metrics)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from ..metrics.logit_metrics import TokenSets, score_items
from ..metrics.semantic_consistency import bertscore_f1, completion_perplexity, text_perplexity
from ..utils.common import bootstrap_ci
from .generation import generate_text


def evaluate_condition(lm, items: Sequence, ctx, scorer, token_sets: TokenSets, *, max_new_tokens: int = 48, batch_size: int = 8,
                       baseline_texts: Optional[Sequence[str]] = None, ref_texts: Optional[Sequence[str]] = None,
                       use_bertscore: bool = True, bertscore_model: str = "roberta-large") -> Dict:
    """ctx: a HookSet (intervention) or None for the baseline.

    Reported fields
      empathy_score   mean scorer output on generated text (+ bootstrap CI over prompts)
      logit_y         mean empathy logit-difference at the first reply token under the intervention
      bertscore_f1    similarity to the un-intervened generations (1.0 for the baseline itself)
      gen_ppl         perplexity of the intervened generations under the UNMODIFIED model (fluency of what was produced)
      ref_ppl         perplexity of the INTERVENED model on neutral reference text (general LM health)
    """
    texts = generate_text(lm, items, max_new_tokens, batch_size, ctx)
    sc = np.asarray(scorer(texts), dtype=float)
    y = score_items(lm, items, token_sets, batch_size, ctx).numpy()
    res: Dict = {"n": len(items), "texts": texts, "empathy_scores": sc.tolist(), "empathy_score": float(sc.mean()),
                 "empathy_score_ci": bootstrap_ci(sc), "logit_y": float(y.mean()), "logit_y_ci": bootstrap_ci(y)}
    if baseline_texts is None:
        res["bertscore_f1"] = 1.0
    elif use_bertscore:
        res["bertscore_f1"] = bertscore_f1(texts, baseline_texts, bertscore_model, str(lm.device))
    else:
        res["bertscore_f1"] = float("nan")
    try:
        res["gen_ppl"] = completion_perplexity(lm, items, texts, batch_size)
    except Exception:  # noqa: BLE001
        res["gen_ppl"] = float("nan")
    try:
        res["ref_ppl"] = text_perplexity(lm, ref_texts, batch_size, ctx) if ref_texts else float("nan")
    except Exception:  # noqa: BLE001
        res["ref_ppl"] = float("nan")
    return res


def strip_texts(res: Dict) -> Dict:
    return {k: v for k, v in res.items() if k not in ("texts", "empathy_scores")}
