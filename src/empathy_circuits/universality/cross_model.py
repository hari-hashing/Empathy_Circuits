"""Cross-model universality of the empathy subspace.

Models have different widths, so activations of the SAME prompts are first reduced to a common p-dim PCA space, a
Procrustes rotation is fitted on train rows, and directions are compared after rotation. Reported against two nulls:
(i) rotation fitted on shuffled prompt correspondence, (ii) random subspaces. An alignment-free measure (Spearman
correlation of per-pair empathy scores on held-out prompts) is also returned.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
from scipy.stats import spearmanr

from ..extraction.subspace_extractor import SubspaceBank
from ..utils.common import load_json
from .procrustes import orthogonal_procrustes, pca_reduce, principal_cosines, random_subspace_baseline


@dataclass
class ModelRep:
    name: str
    layer: int
    pairs_hash: str
    emp_train: torch.Tensor
    neu_train: torch.Tensor
    emp_test: torch.Tensor
    neu_test: torch.Tensor
    basis: torch.Tensor          # [d, k]

    @property
    def X_train(self):
        return torch.cat([self.emp_train, self.neu_train]).float()

    @property
    def X_test(self):
        return torch.cat([self.emp_test, self.neu_test]).float()


def load_rep(run_dir, k: int, acts_name: str = "acts.pt", bank_name: str = "bank.pt", summary_name: str = "summary.json") -> ModelRep:
    run_dir = Path(run_dir)
    acts = torch.load(run_dir / acts_name, map_location="cpu")
    bank = SubspaceBank.load(run_dir / bank_name)
    layer = int(load_json(run_dir / summary_name)["layer"])
    return ModelRep(run_dir.parent.name, layer, acts["pairs_hash"], acts["emp_train"][:, layer], acts["neu_train"][:, layer],
                    acts["emp_test"][:, layer], acts["neu_test"][:, layer], bank.basis(layer, k))


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


def align_and_compare(a: ModelRep, b: ModelRep, p: int = 256, n_null: int = 200, seed: int = 0) -> Dict:
    if a.pairs_hash != b.pairs_hash:
        raise ValueError(f"{a.name} and {b.name} were run on different prompt sets; rerun with the same data config / seed.")
    Xa, Xb = a.X_train, b.X_train
    p = int(min(p, Xa.shape[0] - 1, Xa.shape[1], Xb.shape[1]))
    k = a.basis.shape[1]
    Pa, ma = pca_reduce(Xa, p)
    Pb, mb = pca_reduce(Xb, p)
    Za, Zb = (Xa - ma) @ Pa, (Xb - mb) @ Pb
    R = orthogonal_procrustes(Za, Zb)
    g = torch.Generator().manual_seed(seed)
    R_null = orthogonal_procrustes(Za, Zb[torch.randperm(Zb.shape[0], generator=g)])

    Zat, Zbt = (a.X_test - ma) @ Pa, (b.X_test - mb) @ Pb
    rel = lambda Rm: float((Zat @ Rm - Zbt).norm() / (Zbt.norm() + 1e-12))
    Ua, Ub = Pa.T @ a.basis.float(), Pb.T @ b.basis.float()
    cos_top1 = _cos(R.T @ Ua[:, 0], Ub[:, 0])
    cos_top1_null = _cos(R_null.T @ Ua[:, 0], Ub[:, 0])
    pc = principal_cosines(R.T @ Ua, Ub)
    pc_null = principal_cosines(R_null.T @ Ua, Ub)
    rnd_mean, rnd_std = random_subspace_baseline(p, k, n_null, seed)

    sa = (a.emp_test.float() @ a.basis[:, 0].float()) - (a.neu_test.float() @ a.basis[:, 0].float())
    sb = (b.emp_test.float() @ b.basis[:, 0].float()) - (b.neu_test.float() @ b.basis[:, 0].float())
    rho = spearmanr(sa.numpy(), sb.numpy()).correlation
    return {
        "models": [a.name, b.name], "p": p, "k": k,
        "retained_energy_a": float(Ua.norm() ** 2 / a.basis.norm() ** 2), "retained_energy_b": float(Ub.norm() ** 2 / b.basis.norm() ** 2),
        "cos_top1": cos_top1, "cos_top1_shuffled_null": cos_top1_null,
        "mean_principal_cos": float(pc.mean()), "mean_principal_cos_shuffled_null": float(pc_null.mean()),
        "mean_principal_cos_random_subspace": [rnd_mean, rnd_std],
        "heldout_alignment_rel_error": rel(R), "heldout_alignment_rel_error_shuffled": rel(R_null),
        "heldout_pair_score_spearman": float(rho) if rho == rho else 0.0,
    }


def cross_model_matrix(reps: List[ModelRep], p: int = 256, n_null: int = 200, seed: int = 0) -> Dict:
    names = [r.name for r in reps]
    n = len(reps)
    mat = torch.eye(n)
    pairs = {}
    for i in range(n):
        for j in range(i + 1, n):
            res = align_and_compare(reps[i], reps[j], p, n_null, seed)
            pairs[f"{names[i]}|{names[j]}"] = res
            mat[i, j] = mat[j, i] = res["mean_principal_cos"]
    return {"names": names, "matrix_mean_principal_cos": mat.tolist(), "pairs": pairs}


def rep_from_prepared(prep, k: int) -> ModelRep:
    """Build a ModelRep from an in-memory pipeline.Prepared (no disk round-trip)."""
    l = prep.layer
    a = prep.acts
    return ModelRep(prep.model_key, l, prep.pairs_hash, a["emp_train"][:, l], a["neu_train"][:, l],
                    a["emp_test"][:, l], a["neu_test"][:, l], prep.bank.basis(l, k))


def transfer_direction(a: ModelRep, b: ModelRep, w_a: torch.Tensor, p: int = 256) -> torch.Tensor:
    """Map a residual direction of model A into model B's residual space through the shared-prompt Procrustes alignment.
    d_a -> PCA_a (p) -> R -> PCA_b^T (p -> d_b). Components of w_a outside A's top-p PCA space are lost."""
    if a.pairs_hash != b.pairs_hash:
        raise ValueError("models were run on different prompt sets")
    Xa, Xb = a.X_train, b.X_train
    p = int(min(p, Xa.shape[0] - 1, Xa.shape[1], Xb.shape[1]))
    Pa, ma = pca_reduce(Xa, p)
    Pb, mb = pca_reduce(Xb, p)
    R = orthogonal_procrustes((Xa - ma) @ Pa, (Xb - mb) @ Pb)
    return Pb @ (R.T @ (Pa.T @ w_a.float()))
