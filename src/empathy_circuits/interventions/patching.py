"""Activation patching at the last token (building block of causal mediation analysis, paper Eq. 8)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from ..models.hook_manager import HookSet, pack_layer_output, unpack_layer_output


@dataclass
class Patch:
    kind: str                      # "head" | "mlp" | "resid"
    layer: int
    value: torch.Tensor            # head: [B, dh]; mlp / resid: [B, d]
    head: Optional[int] = None


class PatchContext(HookSet):
    """Overwrites component activations at one token position (default: last) with cached values."""

    def __init__(self, lm, patches: List[Patch], position: int = -1):
        super().__init__()
        self.lm, self.patches, self.position = lm, patches, position

    def _install(self):
        groups: Dict[tuple, List[Patch]] = {}
        for p in self.patches:
            groups.setdefault((p.kind, p.layer), []).append(p)
        for (kind, layer), ps in groups.items():
            blk = self.lm.layers[layer]
            if kind == "head":
                self._pre(blk.self_attn.o_proj, self._head_hook(ps))
            elif kind == "mlp":
                self._fwd(blk.mlp, self._mlp_hook(ps))
            elif kind == "resid":
                self._fwd(blk, self._resid_hook(ps))
            else:
                raise ValueError(f"unknown patch kind {kind}")

    def _head_hook(self, ps):
        dh, pos = self.lm.head_dim, self.position

        def hook(module, args):
            x = args[0].clone()
            for p in ps:
                x[:, pos, p.head * dh:(p.head + 1) * dh] = p.value.to(x.device, x.dtype)
            return (x,) + tuple(args[1:])
        return hook

    def _mlp_hook(self, ps):
        pos = self.position

        def hook(module, args, out):
            o = out.clone()
            for p in ps:
                o[:, pos] = p.value.to(o.device, o.dtype)
            return o
        return hook

    def _resid_hook(self, ps):
        pos = self.position

        def hook(module, args, out):
            h, rest = unpack_layer_output(out)
            h2 = h.clone()
            for p in ps:
                h2[:, pos] = p.value.to(h2.device, h2.dtype)
            return pack_layer_output(h2, rest)
        return hook
