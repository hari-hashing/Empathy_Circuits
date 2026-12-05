"""Shared experiment pipeline: model + prompt pairs + cached activations + per-layer subspaces + learned token sets.

`prepare()` is idempotent: it caches pairs, activations, the subspace bank and token sets in
results/<model>/<tag>/ (keyed by a hash of the prompts), so experiments and ablations can be re-run cheaply and
cross-model scripts can verify that two models were evaluated on identical prompts.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from .data.contrastive_pairs import (PromptPair, build_pairs_from_cfg, pairs_hash, save_pairs, split_pairs)
from .extraction.activation_collector import collect_residuals
from .extraction.subspace_extractor import SubspaceBank, fit_bank, select_layer
from .metrics.logit_metrics import TokenSets, learn_token_sets
from .models.model_loader import LoadedLM, load_lm_from_cfg
from .utils.common import ensure_dir, get_dtype, load_json, safe_name, save_json, set_seed

log = logging.getLogger("empathy_circuits")


@dataclass
class Prepared:
    cfg: Dict[str, Any]
    model_key: str
    out_dir: Path
    lm: LoadedLM
    pairs_train: List[PromptPair]
    pairs_test: List[PromptPair]
    acts: Dict[str, torch.Tensor]      # emp_train, neu_train, emp_test, neu_test: [N, L, d]
    bank: SubspaceBank                 # fitted on the TRAIN split
    layer: int
    layer_scores: List[float]
    token_sets: TokenSets
    pairs_hash: str

    def items(self, split: str, which: str) -> list:
        pairs = self.pairs_train if split == "train" else self.pairs_test
        return [getattr(p, which) for p in pairs]


def run_dir(cfg: Dict[str, Any], model_key: str) -> Path:
    return ensure_dir(Path(cfg["output_dir"]) / safe_name(model_key) / cfg["tag"])


def resolve_layer(spec, n_layers: int, best: Optional[int]) -> int:
    if spec == "best":
        return int(best)
    if isinstance(spec, float) and 0 < spec < 1:
        return min(n_layers - 1, int(round(spec * (n_layers - 1))))
    return int(spec)


def prepare(cfg: Dict[str, Any], model_key: str, lm: Optional[LoadedLM] = None, pairs: Optional[List[PromptPair]] = None,
            prefix: str = "") -> Prepared:
    set_seed(cfg["seed"])
    out = run_dir(cfg, model_key)
    lm = lm or load_lm_from_cfg(cfg, model_key)
    ex, use_cache = cfg["extraction"], cfg.get("cache", True)

    if pairs is None:
        pairs = build_pairs_from_cfg(cfg, lm, out)
        save_pairs(pairs, out / f"{prefix}pairs.jsonl")
    train, test = split_pairs(pairs, cfg["data"]["test_frac"], cfg["seed"])
    ph = pairs_hash(pairs)

    acts_path = out / f"{prefix}acts.pt"
    acts = None
    if use_cache and acts_path.exists():
        cached = torch.load(acts_path, map_location="cpu")
        if cached.get("pairs_hash") == ph and cached.get("model") == model_key:
            acts = {k: cached[k] for k in ("emp_train", "neu_train", "emp_test", "neu_test")}
            log.info("loaded cached activations from %s", acts_path)
    acts_fresh = acts is None
    if acts is None:
        sd = get_dtype(ex.get("store_dtype", "float16"))
        bs = ex["batch_size"]
        acts = {
            "emp_train": collect_residuals(lm, [p.emp for p in train], bs, store_dtype=sd),
            "neu_train": collect_residuals(lm, [p.neu for p in train], bs, store_dtype=sd),
            "emp_test": collect_residuals(lm, [p.emp for p in test], bs, store_dtype=sd),
            "neu_test": collect_residuals(lm, [p.neu for p in test], bs, store_dtype=sd),
        }
        torch.save({**acts, "pairs_hash": ph, "model": model_key,
                    "train_ids": [p.pair_id for p in train], "test_ids": [p.pair_id for p in test]}, acts_path)

    bank_path = out / f"{prefix}bank.pt"
    if use_cache and not acts_fresh and bank_path.exists():
        bank = SubspaceBank.load(bank_path)
        if bank.bases.shape[0] != acts["emp_train"].shape[1] or bank.bases.shape[1] != acts["emp_train"].shape[2]:
            bank = None
    else:
        bank = None
    if bank is None:
        bank = fit_bank(acts["emp_train"], acts["neu_train"], ex["k_max"], ex["center"])
        bank.save(bank_path)

    best, layer_scores = select_layer(acts["emp_train"], acts["neu_train"], seed=cfg["seed"], center=ex["center"])
    layer = resolve_layer(ex["layer"], lm.n_layers, best)

    ts_path = out / f"{prefix}token_sets.json"
    if use_cache and not acts_fresh and ts_path.exists():
        ts = TokenSets.from_dict(load_json(ts_path))
    else:
        ts = learn_token_sets(lm, [p.emp for p in train], [p.neu for p in train], batch_size=min(bs_or(ex), 16))
        save_json(ts.to_dict(), ts_path)

    return Prepared(cfg, model_key, out, lm, train, test, acts, bank, layer, layer_scores, ts, ph)


def bs_or(ex: dict) -> int:
    return int(ex.get("batch_size", 16))
