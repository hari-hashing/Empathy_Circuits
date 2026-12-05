"""Greedy batched generation, optionally under an intervention context (hook set)."""
from __future__ import annotations

from contextlib import nullcontext
from typing import List, Sequence

import torch


@torch.no_grad()
def generate_text(lm, items: Sequence, max_new_tokens: int = 48, batch_size: int = 8, ctx=None) -> List[str]:
    outs: List[str] = []
    for s in range(0, len(items), batch_size):
        inputs = lm.encode(list(items[s:s + batch_size]))
        in_len = inputs["input_ids"].shape[1]
        with (ctx if ctx is not None else nullcontext()):
            gen = lm.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=lm.tokenizer.pad_token_id, use_cache=True)
        if gen.shape[1] > in_len and torch.equal(gen[:, :in_len].cpu(), inputs["input_ids"].cpu()):
            gen = gen[:, in_len:]          # decoder-only models return prompt + continuation
        outs.extend(t.strip() for t in lm.tokenizer.batch_decode(gen, skip_special_tokens=True))
    return outs
