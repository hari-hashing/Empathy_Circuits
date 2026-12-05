"""Causal mediation analysis by single-component activation patching at the last token (paper Eq. 8).

direction='denoise': run on the NEUTRAL prompt, patch one component's activation from the paired EMPATHIC run
                     NIE = mean[ Y(patched) - Y(neutral) ]           (sufficiency; the paper's definition)
direction='noise'  : run on the EMPATHIC prompt, patch in the neutral activation
                     NIE = mean[ Y(empathic) - Y(patched) ]          (necessity)
Y is the empathy logit-difference (metrics/logit_metrics.py). Normalised NIE divides by the total effect
TE = mean[Y(empathic) - Y(neutral)], so 1.0 would mean the single component restores the whole behavioural gap.
Only the last-token output of a component is patched; effects routed through earlier positions are not covered.
Cost: (n_layers * n_heads + n_layers) forward passes per batch -> restrict `layers` / `n_pairs` for big models.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from tqdm import tqdm

from ..interventions.patching import Patch, PatchContext
from ..metrics.logit_metrics import TokenSets, empathy_logit_diff
from ..models.hook_manager import LastTokenRecorder


@dataclass
class CMAResult:
    head_nie: torch.Tensor      # [L, H] normalised by total effect
    mlp_nie: torch.Tensor       # [L]
    head_raw: torch.Tensor
    mlp_raw: torch.Tensor
    total_effect: float
    y_emp: float
    y_neu: float
    n_pairs: int
    direction: str

    def save(self, path):
        torch.save(self.__dict__, path)

    @classmethod
    def load(cls, path):
        return cls(**torch.load(path, map_location="cpu"))


@torch.no_grad()
def run_cma(lm, emp_items: Sequence, neu_items: Sequence, token_sets: TokenSets, batch_size: int = 16,
            layers: Optional[Sequence[int]] = None, direction: str = "denoise", progress: bool = True) -> CMAResult:
    assert direction in ("denoise", "noise")
    L, H = lm.n_layers, lm.n_heads
    layers = list(range(L)) if layers is None else list(layers)
    head_sum, mlp_sum = torch.zeros(L, H), torch.zeros(L)
    te_sum, ye_sum, yn_sum, n = 0.0, 0.0, 0.0, 0

    for s in tqdm(range(0, len(emp_items), batch_size), disable=not progress, desc=f"CMA ({direction})"):
        e_in = lm.encode(list(emp_items[s:s + batch_size]))
        n_in = lm.encode(list(neu_items[s:s + batch_size]))
        B = e_in["input_ids"].shape[0]
        with LastTokenRecorder(lm, resid=False, z=True, mlp=True, layers=layers) as rec_e:
            ye = empathy_logit_diff(lm.last_logits(e_in), token_sets)
        with LastTokenRecorder(lm, resid=False, z=True, mlp=True, layers=layers) as rec_n:
            yn = empathy_logit_diff(lm.last_logits(n_in), token_sets)
        if direction == "denoise":
            base_in, src, y_base = n_in, rec_e, yn
        else:
            base_in, src, y_base = e_in, rec_n, ye

        def effect(y_patched):
            return (y_patched - y_base) if direction == "denoise" else (y_base - y_patched)

        for l in layers:
            for h in range(H):
                with PatchContext(lm, [Patch("head", l, src.z_d[l][:, h], head=h)]):
                    yp = empathy_logit_diff(lm.last_logits(base_in), token_sets)
                head_sum[l, h] += effect(yp).sum().cpu()
            with PatchContext(lm, [Patch("mlp", l, src.mlp_d[l])]):
                yp = empathy_logit_diff(lm.last_logits(base_in), token_sets)
            mlp_sum[l] += effect(yp).sum().cpu()
        te_sum += float((ye - yn).sum())
        ye_sum += float(ye.sum())
        yn_sum += float(yn.sum())
        n += B

    head_raw, mlp_raw, te = head_sum / n, mlp_sum / n, te_sum / n
    denom = te if abs(te) > 1e-8 else 1.0
    return CMAResult(head_raw / denom, mlp_raw / denom, head_raw, mlp_raw, te, ye_sum / n, yn_sum / n, n, direction)
