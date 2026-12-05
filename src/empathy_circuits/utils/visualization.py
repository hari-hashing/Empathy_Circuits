"""Matplotlib figures used by the experiments (headless backend)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .common import ensure_dir  # noqa: E402
from pathlib import Path  # noqa: E402


def _save(fig, path):
    ensure_dir(Path(path).parent)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_lines(x: Sequence, ys: Dict[str, Sequence], path, xlabel="", ylabel="", title=None, logx=False, errs: Optional[Dict[str, Sequence]] = None):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, y in ys.items():
        if errs and name in errs:
            ax.errorbar(x, y, yerr=errs[name], marker="o", capsize=3, label=name)
        else:
            ax.plot(x, y, marker="o", label=name)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if len(ys) > 1:
        ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_heatmap(mat, path, xlabel="", ylabel="", title=None, xticks=None, yticks=None, cmap="viridis", annotate=False, vmin=None, vmax=None):
    mat = np.asarray(mat, dtype=float)
    fig, ax = plt.subplots(figsize=(max(4, 0.5 * mat.shape[1] + 2), max(3, 0.35 * mat.shape[0] + 2)))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if xticks is not None:
        ax.set_xticks(range(len(xticks)))
        ax.set_xticklabels(xticks, rotation=45, ha="right")
    if yticks is not None:
        ax.set_yticks(range(len(yticks)))
        ax.set_yticklabels(yticks)
    if annotate:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w")
    _save(fig, path)


def plot_bars(labels: Sequence[str], values: Sequence[float], path, ylabel="", title=None, errs=None):
    fig, ax = plt.subplots(figsize=(max(5, 0.7 * len(labels)), 4))
    ax.bar(range(len(labels)), values, yerr=errs, capsize=3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def plot_scaling(n_billions, clarity, curve_x, curve_y, path, label="fit"):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(n_billions, clarity, zorder=3)
    ax.plot(curve_x, curve_y, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("parameters (billions)")
    ax.set_ylabel("subspace clarity C")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)
