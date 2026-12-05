"""Cheap, deterministic proxy for 'probability of an empathic completion' (Y in paper Eq. 8).

Y = logsumexp(logits[empathic first tokens]) - logsumexp(logits[neutral first tokens]) at the position that predicts the
first reply token. The two token sets are LEARNED from the training split (tokens whose next-token probability differs
most between empathic and neutral prompts), so they transfer across tokenizers without hand-picking words. They must
never be learned on the evaluation prompts.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Sequence

import torch


@dataclass
class TokenSets:
    empathic_ids: List[int]
    neutral_ids: List[int]
    empathic_tokens: List[str]
    neutral_tokens: List[str]

    def to_dict(self):
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@torch.no_grad()
def mean_next_token_probs(lm, items: Sequence, batch_size: int = 16) -> torch.Tensor:
    acc, n = None, 0
    for s in range(0, len(items), batch_size):
        chunk = list(items[s:s + batch_size])
        p = torch.softmax(lm.last_logits(lm.encode(chunk)), dim=-1).sum(0).cpu()
        acc = p if acc is None else acc + p
        n += len(chunk)
    return acc / n


def learn_token_sets(lm, emp_items: Sequence, neu_items: Sequence, top: int = 24, batch_size: int = 16) -> TokenSets:
    diff = mean_next_token_probs(lm, emp_items, batch_size) - mean_next_token_probs(lm, neu_items, batch_size)
    top = min(top, diff.numel() // 2)
    e = torch.topk(diff, top).indices.tolist()
    n = torch.topk(-diff, top).indices.tolist()
    tok = lm.tokenizer
    return TokenSets(e, n, tok.convert_ids_to_tokens(e), tok.convert_ids_to_tokens(n))


def empathy_logit_diff(logits: torch.Tensor, ts: TokenSets) -> torch.Tensor:
    e = torch.tensor(ts.empathic_ids, device=logits.device)
    n = torch.tensor(ts.neutral_ids, device=logits.device)
    return torch.logsumexp(logits[:, e], dim=-1) - torch.logsumexp(logits[:, n], dim=-1)


@torch.no_grad()
def score_items(lm, items: Sequence, ts: TokenSets, batch_size: int = 16, ctx=None) -> torch.Tensor:
    """Y for every item, optionally under an intervention context (hook set). Returns [N] on CPU."""
    out = []
    for s in range(0, len(items), batch_size):
        inputs = lm.encode(list(items[s:s + batch_size]))
        with (ctx if ctx is not None else nullcontext()):
            logits = lm.last_logits(inputs)
        out.append(empathy_logit_diff(logits, ts).cpu())
    return torch.cat(out)
