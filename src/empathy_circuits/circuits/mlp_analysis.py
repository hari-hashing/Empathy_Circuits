"""MLP-level analyses: ranking and neuron attribution along the empathy direction."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from ..models.hook_manager import HookSet
from ..models.model_loader import get_dense_weight


def rank_mlp_layers(mlp_nie: torch.Tensor, top: int = 5) -> List[Tuple[int, float]]:
    vals, idx = torch.topk(mlp_nie, min(top, mlp_nie.numel()))
    return [(int(i), float(v)) for v, i in zip(vals, idx)]


@torch.no_grad()
def neuron_attribution(lm, layer: int, emp_items: Sequence, neu_items: Sequence, direction: torch.Tensor,
                       batch_size: int = 16, top: int = 30) -> List[Tuple[int, float]]:
    """Per-neuron contribution of the layer's MLP to the residual component along `direction` at the last token:
    attribution_i = (mean_emp a_i - mean_neu a_i) * (W_down^T direction)_i, where a is the post-activation (down_proj input).
    Returns the top neurons by attribution."""
    down = lm.layers[layer].mlp.down_proj
    Wd = get_dense_weight(down).to(lm.device)                   # [d, d_ff]
    u = (direction / (direction.norm() + 1e-12)).float().to(lm.device)
    gain = Wd.T @ u                                             # [d_ff]
    store = {}

    class Rec(HookSet):
        def _install(self):
            def pre(module, args):
                store["a"] = args[0][:, -1].detach().float()
            self._pre(down, pre)

    def mean_act(items):
        acc, n = 0.0, 0
        with Rec():
            for s in range(0, len(items), batch_size):
                lm.last_logits(lm.encode(list(items[s:s + batch_size])))
                acc = acc + store["a"].sum(0)
                n += store["a"].shape[0]
        return acc / n

    with torch.no_grad():
        attr = (mean_act(emp_items) - mean_act(neu_items)) * gain
    vals, idx = torch.topk(attr, min(top, attr.numel()))
    return [(int(i), float(v)) for v, i in zip(vals.cpu(), idx.cpu())]
