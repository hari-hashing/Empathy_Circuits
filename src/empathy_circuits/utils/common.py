"""Shared helpers: seeding, config / registry loading, JSON IO, logging, small statistics."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import random
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]

_DTYPES = {
    "float32": torch.float32, "fp32": torch.float32,
    "float16": torch.float16, "fp16": torch.float16,
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
}


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_dtype(name) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    return _DTYPES[str(name).lower()]


def resolve_device(device: str = "cuda") -> torch.device:
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA is not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device)


def deep_update(base: Dict[str, Any], new: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(extra: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = load_yaml(REPO_ROOT / "configs" / "base_config.yaml")
    if extra:
        cfg = deep_update(cfg, load_yaml(extra))
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def load_registry(path: Optional[str] = None) -> Dict[str, Any]:
    return load_yaml(path or REPO_ROOT / "configs" / "models.yaml")


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _json_default(o):
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_json(obj, path) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default, ensure_ascii=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def stable_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def safe_name(name: str) -> str:
    return str(name).replace("/", "__").replace(":", "_")


def get_logger(name: str = "empathy_circuits", level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI of the mean."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def pct_change(x: float, base: float) -> float:
    return float("nan") if base == 0 or base != base else 100.0 * (x - base) / abs(base)


def parse_layers(spec, n_layers: int):
    """'all' | 'early' | 'mid' | 'late' | 'a-b' (inclusive) | int | list[int]  ->  sorted list of layer ids.

    early/mid/late split depth at 0.34 / 0.66; 'mid' on a 32-layer model is layers 11..20,
    matching the range reported in the paper.
    """
    if isinstance(spec, (list, tuple)):
        return sorted(int(i) for i in spec)
    if isinstance(spec, int):
        return [spec]
    s = str(spec).lower()
    if s == "all":
        return list(range(n_layers))
    lo, hi = int(round(0.34 * n_layers)), int(round(0.66 * n_layers))
    if s == "early":
        return list(range(0, lo))
    if s == "mid":
        return list(range(lo, hi))
    if s == "late":
        return list(range(hi, n_layers))
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(s)]
