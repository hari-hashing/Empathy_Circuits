"""Orthogonal Procrustes alignment and subspace-similarity measures.

IMPORTANT (see docs/PAPER_NOTES.md): aligning only the two empathy vectors (paper Eq. 9) is vacuous because a rotation
can map any unit vector onto any other, giving cosine 1. Here the rotation is fitted on matched ACTIVATIONS of shared
prompts (train rows) and the empathy directions are compared afterwards, against shuffled-correspondence and
random-subspace nulls.
"""
from __future__ import annotations

from typing import Tuple

import torch

from ..utils.linalg import orthonormalize


def orthogonal_procrustes(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """R minimising ||A R - B||_F over orthogonal R. A, B: [n, p]."""
    U, _, Vh = torch.linalg.svd(A.float().T @ B.float())
    return U @ Vh


def pca_reduce(X: torch.Tensor, p: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-p principal directions P [d,p] and mean [d] of rows of X."""
    X = X.float()
    mean = X.mean(0)
    _, _, Vh = torch.linalg.svd(X - mean, full_matrices=False)
    return Vh[:p].T.contiguous(), mean


def principal_cosines(Ea: torch.Tensor, Eb: torch.Tensor) -> torch.Tensor:
    """Cosines of the principal angles between span(Ea) and span(Eb) (descending)."""
    s = torch.linalg.svdvals(orthonormalize(Ea).T @ orthonormalize(Eb))
    return s.clamp(0, 1)


def random_subspace_baseline(p: int, k: int, n: int = 200, seed: int = 0) -> Tuple[float, float]:
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n):
        a = orthonormalize(torch.randn(p, k, generator=g))
        b = orthonormalize(torch.randn(p, k, generator=g))
        vals.append(float(principal_cosines(a, b).mean()))
    t = torch.tensor(vals)
    return float(t.mean()), float(t.std())
