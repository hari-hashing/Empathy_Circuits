"""Collect last-prompt-token residual-stream activations at every layer (inputs to paper Eq. 4)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from tqdm import tqdm

from ..models.hook_manager import LastTokenRecorder


@torch.no_grad()
def collect_residuals(lm, items: Sequence, batch_size: int = 16, layers: Optional[Sequence[int]] = None,
                      store_dtype: torch.dtype = torch.float16, progress: bool = True) -> torch.Tensor:
    """Returns [N, L', d] on CPU. Position = final prompt token (the one that predicts the first reply token)."""
    chunks = []
    rng = range(0, len(items), batch_size)
    for s in tqdm(rng, disable=not progress, desc="collect residuals"):
        inputs = lm.encode(list(items[s:s + batch_size]))
        with LastTokenRecorder(lm, resid=True, layers=layers) as rec:
            lm.last_logits(inputs)
        r = rec.resid().float()
        if store_dtype == torch.float16:
            r = r.clamp(-6e4, 6e4)
        chunks.append(r.to(store_dtype).cpu())
    return torch.cat(chunks, dim=0)
