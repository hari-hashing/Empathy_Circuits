"""Forward-hook plumbing on HF decoder stacks (Llama / Mistral / Qwen2 / Vicuna and the LMs inside LLaVA, InstructBLIP, Qwen2-VL).

Hook points (all architecture-agnostic for Llama-style blocks):
  residual stream after block i   -> forward hook on layers[i]           (output may be a tensor or a tuple)
  per-head attention outputs z    -> forward PRE-hook on layers[i].self_attn.o_proj  (input is [B,T,H*dh])
  MLP output                      -> forward hook on layers[i].mlp
Hooks are installed on __enter__ and removed on __exit__, so a context object can be re-entered safely.
Left padding is assumed everywhere, so position -1 is always the last real token.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch


def unpack_layer_output(out):
    if isinstance(out, tuple):
        return out[0], out[1:]
    return out, None


def pack_layer_output(h, rest):
    return (h,) + tuple(rest) if rest is not None else h


class HookSet:
    def __init__(self):
        self._handles: List = []

    def _install(self):
        raise NotImplementedError

    def __enter__(self):
        self.remove()
        self._install()
        return self

    def __exit__(self, *exc):
        self.remove()
        return False

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _fwd(self, module, fn):
        self._handles.append(module.register_forward_hook(fn))

    def _pre(self, module, fn):
        self._handles.append(module.register_forward_pre_hook(fn))


class LastTokenRecorder(HookSet):
    """Records last-token activations: resid (post-block), z (per-head, pre-o_proj), mlp (MLP output)."""

    def __init__(self, lm, resid: bool = True, z: bool = False, mlp: bool = False, layers: Optional[Sequence[int]] = None):
        super().__init__()
        self.lm, self.want_resid, self.want_z, self.want_mlp = lm, resid, z, mlp
        self.layer_ids = list(range(lm.n_layers)) if layers is None else list(layers)
        self.resid_d: Dict[int, torch.Tensor] = {}
        self.z_d: Dict[int, torch.Tensor] = {}
        self.mlp_d: Dict[int, torch.Tensor] = {}

    def _install(self):
        self.resid_d, self.z_d, self.mlp_d = {}, {}, {}
        H, dh = self.lm.n_heads, self.lm.head_dim
        for i in self.layer_ids:
            layer = self.lm.layers[i]
            if self.want_resid:
                def f(module, args, out, i=i):
                    h, _ = unpack_layer_output(out)
                    self.resid_d[i] = h[:, -1].detach()
                self._fwd(layer, f)
            if self.want_z:
                def g(module, args, i=i):
                    x = args[0]
                    self.z_d[i] = x[:, -1].detach().reshape(x.shape[0], H, dh)
                self._pre(layer.self_attn.o_proj, g)
            if self.want_mlp:
                def m(module, args, out, i=i):
                    self.mlp_d[i] = out[:, -1].detach()
                self._fwd(layer.mlp, m)

    def resid(self) -> torch.Tensor:
        """[B, len(layer_ids), d]"""
        return torch.stack([self.resid_d[i] for i in self.layer_ids], dim=1)
