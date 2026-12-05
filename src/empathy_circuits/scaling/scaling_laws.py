"""Fit subspace-clarity vs model size. N is in BILLIONS of parameters (with raw parameter counts the paper's
C = 0.12 log10(N) + 0.15 would exceed 1 for every model above ~1B; see docs/PAPER_NOTES.md)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def _r2(y, yhat):
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-12
    return 1 - ss_res / ss_tot


def fit_log_law(n_b: Sequence[float], c: Sequence[float]) -> Dict:
    x, y = np.log10(np.asarray(n_b, float)), np.asarray(c, float)
    A = np.c_[x, np.ones_like(x)]
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return {"a": float(a), "b": float(b), "r2": _r2(y, A @ np.array([a, b])), "n_points": len(y)}


def fit_power_law(n_b: Sequence[float], c: Sequence[float]) -> Dict:
    x, y = np.log10(np.asarray(n_b, float)), np.log10(np.asarray(c, float))
    A = np.c_[x, np.ones_like(x)]
    (g, lc), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = 10 ** (A @ np.array([g, lc]))
    return {"gamma": float(g), "c0": float(10 ** lc), "r2": _r2(np.asarray(c, float), pred), "n_points": len(y)}


def leave_one_out(n_b: Sequence[float], c: Sequence[float]) -> Dict:
    n_b, c = np.asarray(n_b, float), np.asarray(c, float)
    errs = []
    for i in range(len(c)):
        m = np.arange(len(c)) != i
        f = fit_log_law(n_b[m], c[m])
        errs.append(float(f["a"] * np.log10(n_b[i]) + f["b"] - c[i]))
    return {"loo_errors": errs, "loo_rmse": float(np.sqrt(np.mean(np.square(errs))))}


def paper_law(n_b, a: float = 0.12, b: float = 0.15):
    return a * np.log10(np.asarray(n_b, float)) + b
