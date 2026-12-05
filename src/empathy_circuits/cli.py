"""Common command-line interface: every experiment / ablation shares these flags; `--set a.b=value` overrides any config key."""
from __future__ import annotations

import argparse

import yaml

from .utils.common import load_config

_MAP = {
    "tag": "tag", "output_dir": "output_dir", "device": "device", "dtype": "dtype", "quantization": "quantization",
    "seed": "seed", "pairs_source": "data.pairs_source", "n_pairs": "data.n_pairs", "k": "extraction.k",
    "layer": "extraction.layer", "batch_size": "extraction.batch_size", "scorer": "metrics.scorer",
    "empathy_model": "metrics.empathy_model",
}


def base_parser(description: str, default_config: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", required=True, help="registry key (configs/models.yaml), HF id or local path")
    p.add_argument("--config", default=default_config, help="extra YAML merged over configs/base_config.yaml")
    p.add_argument("--tag", default=None)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None, choices=["float32", "float16", "bfloat16"])
    p.add_argument("--quantization", default=None, choices=["auto", "none", "4bit", "8bit"])
    p.add_argument("--pairs_source", default=None, choices=["template", "ed_goemotions", "llm_rewrite", "file"])
    p.add_argument("--n_pairs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--layer", default=None, help="best | <int> | <fraction>")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--scorer", default=None, choices=["lexicon", "roberta"])
    p.add_argument("--empathy_model", default=None)
    p.add_argument("--no_bertscore", action="store_true")
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="dotted overrides, e.g. interventions.alpha_values=[1,2]")
    return p


def _put(d: dict, dotted: str, value):
    cur = d
    parts = dotted.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def build_cfg(args) -> dict:
    ov: dict = {}
    for arg, key in _MAP.items():
        v = getattr(args, arg, None)
        if v is not None:
            if arg == "layer":
                try:
                    v = int(v)
                except ValueError:
                    try:
                        v = float(v)
                    except ValueError:
                        pass
            _put(ov, key, v)
    if getattr(args, "no_bertscore", False):
        _put(ov, "metrics.bertscore", False)
    if getattr(args, "no_cache", False):
        ov["cache"] = False
    for kv in getattr(args, "set", []) or []:
        key, val = kv.split("=", 1)
        _put(ov, key, yaml.safe_load(val))
    return load_config(args.config, ov)


def add_vlm_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--image_preset", default="synthetic", help="preset name in configs/multimodal_config.yaml")
    p.add_argument("--n_image_pairs", type=int, default=None)
    return p
