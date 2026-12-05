"""Subspace ablation (paper Eq. 6) plus head / MLP knock-outs used by the circuit ablations."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from ..models.hook_manager import HookSet, pack_layer_output, unpack_layer_output
from ..utils.linalg import orthonormalize


class SubspaceAblation(HookSet):
    """h' = h - W W^T h applied to the residual stream after the given layers.

    bases: {layer: [d,k]} (use the same tensor for every layer for the paper's shared-subspace variant).
    positions: 'all' (every token, also during generation) or 'last' (final position of each forward call).
    The projection is computed in float32; columns are re-orthonormalised so W W^T is a true projector.
    """

    def __init__(self, lm, bases: Dict[int, torch.Tensor], positions: str = "all"):
        super().__init__()
        self.lm, self.positions = lm, positions
        self.bases = {int(l): orthonormalize(W) for l, W in bases.items()}

    def _install(self):
        for l, W in self.bases.items():
            self._fwd(self.lm.layers[l], self._make(W))

    def _make(self, W):
        cache = {}

        def hook(module, args, out):
            h, rest = unpack_layer_output(out)
            if "W" not in cache:
                cache["W"] = W.to(h.device, torch.float32)
            Wd = cache["W"]
            if self.positions == "last":
                hl = h[:, -1].float()
                h2 = h.clone()
                h2[:, -1] = (hl - (hl @ Wd) @ Wd.T).to(h.dtype)
            else:
                hf = h.float()
                h2 = (hf - (hf @ Wd) @ Wd.T).to(h.dtype)
            return pack_layer_output(h2, rest)

        return hook


@torch.no_grad()
def collect_head_means(lm, items: Sequence, batch_size: int = 16) -> Dict[int, torch.Tensor]:
    """Mean per-head output z over all real tokens: {layer: [H, dh]} (reference for mean-ablation)."""
    L, H, dh = lm.n_layers, lm.n_heads, lm.head_dim
    sums = torch.zeros(L, H, dh)
    state = {"mask": None}

    class Rec(HookSet):
        def _install(self_inner):
            for i in range(L):
                def pre(module, args, i=i):
                    x = args[0]
                    z = x.reshape(x.shape[0], x.shape[1], H, dh).float()
                    m = state["mask"].to(z.device, z.dtype)[:, :, None, None]
                    sums[i] += (z * m).sum((0, 1)).cpu()
                self_inner._pre(lm.layers[i].self_attn.o_proj, pre)

    n_tok = 0
    with Rec():
        for s in range(0, len(items), batch_size):
            inputs = lm.encode(list(items[s:s + batch_size]))
            state["mask"] = inputs["attention_mask"]
            lm.last_logits(inputs)
            n_tok += int(inputs["attention_mask"].sum())
    means = sums / max(n_tok, 1)
    return {i: means[i] for i in range(L)}


@torch.no_grad()
def collect_mlp_means(lm, items: Sequence, batch_size: int = 16) -> Dict[int, torch.Tensor]:
    L, d = lm.n_layers, lm.d_model
    sums = torch.zeros(L, d)
    state = {"mask": None}

    class Rec(HookSet):
        def _install(self_inner):
            for i in range(L):
                def f(module, args, out, i=i):
                    m = state["mask"].to(out.device, out.dtype)[:, :, None]
                    sums[i] += (out.float() * m.float()).sum((0, 1)).cpu()
                self_inner._fwd(lm.layers[i].mlp, f)

    n_tok = 0
    with Rec():
        for s in range(0, len(items), batch_size):
            inputs = lm.encode(list(items[s:s + batch_size]))
            state["mask"] = inputs["attention_mask"]
            lm.last_logits(inputs)
            n_tok += int(inputs["attention_mask"].sum())
    means = sums / max(n_tok, 1)
    return {i: means[i] for i in range(L)}


class HeadKnockout(HookSet):
    """Mean-ablate the output of the listed (layer, head) pairs at every position."""

    def __init__(self, lm, heads: Sequence[Tuple[int, int]], mean_z: Dict[int, torch.Tensor]):
        super().__init__()
        self.lm, self.mean_z = lm, mean_z
        self.by_layer: Dict[int, List[int]] = {}
        for l, h in heads:
            self.by_layer.setdefault(int(l), []).append(int(h))

    def _install(self):
        dh = self.lm.head_dim
        for l, hs in self.by_layer.items():
            def pre(module, args, l=l, hs=hs):
                x = args[0].clone()
                for h in hs:
                    x[..., h * dh:(h + 1) * dh] = self.mean_z[l][h].to(x.device, x.dtype)
                return (x,) + tuple(args[1:])
            self._pre(self.lm.layers[l].self_attn.o_proj, pre)


class MLPKnockout(HookSet):
    """Replace the MLP output of the listed layers by its mean (at every position)."""

    def __init__(self, lm, layers: Sequence[int], mean_mlp: Dict[int, torch.Tensor]):
        super().__init__()
        self.lm, self.layer_ids, self.mean_mlp = lm, list(layers), mean_mlp

    def _install(self):
        for l in self.layer_ids:
            def f(module, args, out, l=l):
                return self.mean_mlp[l].to(out.device, out.dtype).expand_as(out).clone()
            self._fwd(self.lm.layers[l].mlp, f)
