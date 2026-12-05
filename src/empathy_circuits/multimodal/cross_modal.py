"""Cross-modal comparison of the empathy subspace: does a TEXT-derived subspace also explain IMAGE-driven empathy?"""
from __future__ import annotations

from typing import Dict, List

import torch

from ..extraction.subspace_extractor import separability
from ..universality.procrustes import principal_cosines, random_subspace_baseline


def subspace_overlap(Ea: torch.Tensor, Eb: torch.Tensor, n_null: int = 200, seed: int = 0) -> Dict:
    """Principal-angle cosines between two subspaces of the SAME space, vs random subspaces of equal rank."""
    pc = principal_cosines(Ea, Eb)
    mean, std = random_subspace_baseline(Ea.shape[0], Ea.shape[1], n_null, seed)
    return {"principal_cosines": pc.tolist(), "mean": float(pc.mean()), "top1": float(pc[0]),
            "random_mean": mean, "random_std": std}


def energy_captured(V: torch.Tensor, E: torch.Tensor) -> Dict:
    """Mean fraction of ||v||^2 (v = emp - neu difference vectors) lying inside span(E); chance level is k/d."""
    V = V.float()
    Q = torch.linalg.qr(E.float())[0]
    frac = ((V @ Q) ** 2).sum(1) / (V ** 2).sum(1).clamp(min=1e-12)
    return {"mean_fraction": float(frac.mean()), "chance": Q.shape[1] / Q.shape[0]}


def cross_modal_report(bank_text, bank_image, acts_text: Dict, acts_image: Dict, k: int, layers: List[int] | None = None) -> Dict:
    """Per-layer report. acts_*: dicts with emp_train/neu_train/emp_test/neu_test [N, L, d].
    Subspaces come from the TRAIN split of their modality; separability / energy are measured on the TEST split."""
    L = bank_text.n_layers
    layers = list(range(L)) if layers is None else layers
    rep = {"layers": layers, "overlap_mean_cos": [], "overlap_random_mean": [], "text_dir_on_image_auroc": [],
           "image_dir_on_text_auroc": [], "text_dir_on_image_dprime": [], "energy_text_subspace_on_image_diffs": [],
           "energy_chance": [], "text_dir_on_text_auroc": [], "image_dir_on_image_auroc": []}
    Vi = acts_image["emp_test"].float() - acts_image["neu_test"].float()
    for l in layers:
        Et, Ei = bank_text.basis(l, k), bank_image.basis(l, k)
        ov = subspace_overlap(Et, Ei)
        rep["overlap_mean_cos"].append(ov["mean"])
        rep["overlap_random_mean"].append(ov["random_mean"])
        wt, wi = bank_text.basis(l, 1)[:, 0], bank_image.basis(l, 1)[:, 0]
        s_ti = separability(acts_image["emp_test"][:, l], acts_image["neu_test"][:, l], wt)
        rep["text_dir_on_image_auroc"].append(s_ti["auroc"])
        rep["text_dir_on_image_dprime"].append(s_ti["dprime"])
        rep["image_dir_on_text_auroc"].append(separability(acts_text["emp_test"][:, l], acts_text["neu_test"][:, l], wi)["auroc"])
        rep["text_dir_on_text_auroc"].append(separability(acts_text["emp_test"][:, l], acts_text["neu_test"][:, l], wt)["auroc"])
        rep["image_dir_on_image_auroc"].append(separability(acts_image["emp_test"][:, l], acts_image["neu_test"][:, l], wi)["auroc"])
        en = energy_captured(Vi[:, l], Et)
        rep["energy_text_subspace_on_image_diffs"].append(en["mean_fraction"])
        rep["energy_chance"].append(en["chance"])
    return rep


def head_overlap(nie_a: torch.Tensor, nie_b: torch.Tensor, top: int = 20) -> Dict:
    """Overlap between two [L,H] head-importance maps: Jaccard of the top-k sets and Spearman over all heads."""
    from scipy.stats import spearmanr

    ta = set(torch.topk(nie_a.flatten(), top).indices.tolist())
    tb = set(torch.topk(nie_b.flatten(), top).indices.tolist())
    rho = spearmanr(nie_a.flatten().numpy(), nie_b.flatten().numpy()).correlation
    H = nie_a.shape[1]
    return {"jaccard_topk": len(ta & tb) / max(len(ta | tb), 1), "spearman_all_heads": float(rho) if rho == rho else 0.0,
            "shared_heads": [f"L{i // H}H{i % H}" for i in sorted(ta & tb)], "top": top}
