"""Small linear-algebra helpers shared by interventions and universality code."""
from __future__ import annotations

import torch


def orthonormalize(M: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis (columns) spanning the columns of M, computed in float32."""
    Q, _ = torch.linalg.qr(M.float())
    return Q


def random_orthonormal(d: int, k: int, seed: int = 0, device="cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return orthonormalize(torch.randn(d, k, generator=g)).to(device)


def unit(v: torch.Tensor) -> torch.Tensor:
    v = v.float()
    return v / (v.norm() + 1e-12)
