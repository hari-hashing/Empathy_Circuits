"""Empathy-vector injection / steering (paper Eq. 7)."""
from __future__ import annotations

from typing import Dict, Optional

import torch

from ..models.hook_manager import HookSet, pack_layer_output, unpack_layer_output
from ..utils.linalg import unit


class SubspaceInjection(HookSet):
    """h' = h + alpha * s_l * w_hat after the given layers.

    directions: {layer: [d]}.  scales: {layer: s_l}. With alpha_mode='relative' pass s_l = mean last-token residual norm of
    the layer (so alpha is in units of 'fractions of a typical residual'); with 'absolute' s_l = 1 (the paper's literal Eq. 7,
    whose alpha scale is otherwise ambiguous across models).
    """

    def __init__(self, lm, directions: Dict[int, torch.Tensor], alpha: float, scales: Optional[Dict[int, float]] = None, positions: str = "all"):
        super().__init__()
        self.lm, self.alpha, self.positions = lm, float(alpha), positions
        self.dirs = {int(l): unit(v) for l, v in directions.items()}
        self.scales = {int(l): float(s) for l, s in (scales or {}).items()}

    def _install(self):
        for l, w in self.dirs.items():
            s = self.scales.get(l, 1.0)
            self._fwd(self.lm.layers[l], self._make(w, s))

    def _make(self, w, s):
        cache = {}

        def hook(module, args, out):
            h, rest = unpack_layer_output(out)
            if "w" not in cache:
                cache["w"] = w.to(h.device, h.dtype)
            add = self.alpha * s * cache["w"]
            if self.positions == "last":
                h2 = h.clone()
                h2[:, -1] = h[:, -1] + add
            else:
                h2 = h + add
            return pack_layer_output(h2, rest)

        return hook


def residual_scales(acts: torch.Tensor) -> Dict[int, float]:
    """acts [N, L, d] (last-token residuals of neutral prompts) -> {layer: mean L2 norm}."""
    norms = acts.float().norm(dim=-1).mean(0)
    return {i: float(n) for i, n in enumerate(norms)}
