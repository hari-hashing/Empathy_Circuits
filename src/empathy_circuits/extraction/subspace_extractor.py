"""Empathy-subspace extraction by SVD of contrastive difference vectors (paper Eqs. 4-5) + diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


@dataclass
class SubspaceBank:
    """Per-layer subspaces. bases[l] is an orthonormal [d, K] matrix whose columns are right singular vectors."""
    bases: torch.Tensor        # [L, d, K]
    sigma: torch.Tensor        # [L, K]
    total_energy: torch.Tensor # [L]   sum of ALL squared singular values (denominator for explained variance)
    mean_diff: torch.Tensor    # [L, d]
    centered: bool

    @property
    def n_layers(self) -> int:
        return self.bases.shape[0]

    def basis(self, layer: int, k: int) -> torch.Tensor:
        return self.bases[layer, :, :k]

    def explained(self, layer: int, k: int) -> float:
        return float((self.sigma[layer, :k] ** 2).sum() / self.total_energy[layer])

    def explained_curve(self, layer: int) -> List[float]:
        c = torch.cumsum(self.sigma[layer] ** 2, 0) / self.total_energy[layer]
        return c.tolist()

    def save(self, path):
        torch.save({"bases": self.bases, "sigma": self.sigma, "total_energy": self.total_energy,
                    "mean_diff": self.mean_diff, "centered": self.centered}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu")
        return cls(d["bases"], d["sigma"], d["total_energy"], d["mean_diff"], d["centered"])


def fit_layer(V: torch.Tensor, k_max: int, center: bool = False, device=None) -> Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """V: [N, d] difference vectors (emp - neu). Returns basis [d,K], sigma [K], total energy, mean diff."""
    X = V.float().to(device) if device is not None else V.float()
    mean = X.mean(0)
    Xc = X - mean if center else X
    total = float((Xc ** 2).sum())
    _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    K = min(k_max, S.numel())
    W = Vh[:K].T.contiguous()
    sign = torch.where((X @ W).mean(0) >= 0, 1.0, -1.0)   # make each direction point emp-ward (SVD sign is arbitrary)
    return (W * sign).cpu(), S[:K].cpu(), total, mean.cpu()


def fit_bank(emp: torch.Tensor, neu: torch.Tensor, k_max: int = 50, center: bool = False, device=None) -> SubspaceBank:
    """emp, neu: [N, L, d] paired activations. One SVD per layer."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    L = emp.shape[1]
    B, S, T, M = [], [], [], []
    K = None
    for l in range(L):
        W, s, tot, m = fit_layer(emp[:, l].float() - neu[:, l].float(), k_max, center, device)
        K = W.shape[1] if K is None else K
        B.append(W[:, :K]); S.append(s[:K]); T.append(tot); M.append(m)
    return SubspaceBank(torch.stack(B), torch.stack(S), torch.tensor(T), torch.stack(M), center)


def clarity(sigma: torch.Tensor, top: int = 10) -> float:
    """C = sigma_1^2 / sum_{i<=top} sigma_i^2 (our reading of the paper's 'subspace clarity')."""
    s2 = sigma.float() ** 2
    return float(s2[0] / s2[:top].sum())


def separability(emp: torch.Tensor, neu: torch.Tensor, w: torch.Tensor) -> Dict[str, float]:
    """How well the 1-D projection onto w separates empathic from neutral activations (held-out data)."""
    se = (emp.float() @ w.float()).numpy()
    sn = (neu.float() @ w.float()).numpy()
    y = np.r_[np.ones_like(se), np.zeros_like(sn)]
    s = np.r_[se, sn]
    auc = roc_auc_score(y, s)
    sd = np.sqrt(0.5 * (se.var(ddof=1) + sn.var(ddof=1)) + 1e-12) if len(se) > 1 else 1.0
    return {"auroc": float(auc), "dprime": float((se.mean() - sn.mean()) / sd)}


def linear_probe_accuracy(emp_tr, neu_tr, emp_te, neu_te, basis: torch.Tensor | None = None, C: float = 1.0) -> float:
    """Logistic-regression probe on k-dim projections (or full activations if basis is None); test accuracy."""
    def feats(a):
        a = a.float()
        return (a @ basis.float()).numpy() if basis is not None else a.numpy()
    Xtr = np.vstack([feats(emp_tr), feats(neu_tr)])
    ytr = np.r_[np.ones(len(emp_tr)), np.zeros(len(neu_tr))]
    Xte = np.vstack([feats(emp_te), feats(neu_te)])
    yte = np.r_[np.ones(len(emp_te)), np.zeros(len(neu_te))]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=2000).fit((Xtr - mu) / sd, ytr)
    return float(clf.score((Xte - mu) / sd, yte))


def length_confound(scores: Sequence[float], lengths: Sequence[int]) -> float:
    """Spearman correlation between projection scores and prompt length (a cheap superficial-feature check)."""
    r = spearmanr(scores, lengths).correlation
    return float(r) if r == r else 0.0


def select_layer(emp: torch.Tensor, neu: torch.Tensor, frac: float = 0.2, seed: int = 0, center: bool = False):
    """Pick the layer with the largest held-out d' of the top direction (fit on 1-frac of train, scored on frac)."""
    N, L = emp.shape[0], emp.shape[1]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=g)
    nv = max(2, int(N * frac)) if N >= 6 else max(1, N // 3)
    val, tr = perm[:nv], perm[nv:]
    bank = fit_bank(emp[tr], neu[tr], k_max=1, center=center)
    scores = []
    for l in range(L):
        if len(val) > 1:
            scores.append(separability(emp[val, l], neu[val, l], bank.bases[l, :, 0])["dprime"])
        else:
            scores.append(float((emp[val, l].float() - neu[val, l].float()).mean(0) @ bank.bases[l, :, 0]))
    return int(np.argmax(scores)), scores
