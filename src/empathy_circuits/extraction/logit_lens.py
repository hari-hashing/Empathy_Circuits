"""Logit-lens probing: decode residual states / directions through the final norm and unembedding.

Note: the logit lens reads *pre-final-norm* residuals through `final_norm + lm_head`; it is a known approximate probe
(a tuned lens is more faithful for early layers).
"""
from __future__ import annotations

from typing import Dict, List

import torch

from ..metrics.logit_metrics import TokenSets, empathy_logit_diff


@torch.no_grad()
def logit_lens_curve(lm, acts: torch.Tensor, token_sets: TokenSets, chunk: int = 64) -> List[float]:
    """acts [N, L, d] -> mean empathy logit-difference when each layer's residual is decoded directly. Returns [L]."""
    L = acts.shape[1]
    out = []
    for l in range(L):
        vals = []
        for s in range(0, acts.shape[0], chunk):
            h = acts[s:s + chunk, l].to(lm.device, lm.dtype)
            if lm.final_norm is not None:
                h = lm.final_norm(h)
            logits = lm.lm_head(h).float()
            vals.append(empathy_logit_diff(logits, token_sets).cpu())
        out.append(float(torch.cat(vals).mean()))
    return out


@torch.no_grad()
def vocab_projection(lm, direction: torch.Tensor, top: int = 25) -> Dict[str, List[str]]:
    """Tokens most promoted / suppressed by a unit residual direction (linear read-out, final norm ignored)."""
    w = lm.lm_head.weight.float()
    u = (direction / (direction.norm() + 1e-12)).to(w.device, w.dtype)
    logits = w @ u
    tok = lm.tokenizer
    up = torch.topk(logits, top).indices.tolist()
    dn = torch.topk(-logits, top).indices.tolist()
    return {"promoted": tok.convert_ids_to_tokens(up), "suppressed": tok.convert_ids_to_tokens(dn)}
