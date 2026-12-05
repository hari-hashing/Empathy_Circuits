"""Build (distress-image, control-image) prompt pairs from a preset in configs/multimodal_config.yaml."""
from __future__ import annotations

from typing import Dict, List, Optional

from ..data.contrastive_pairs import PromptPair
from ..data.multimodal_dataset import build_image_pairs, build_image_set
from ..utils.common import REPO_ROOT, load_yaml


def load_mm_config(path: Optional[str] = None) -> Dict:
    return load_yaml(path or REPO_ROOT / "configs" / "multimodal_config.yaml")


def image_pairs_from_preset(preset: str, n: int, seed: int = 0, mm_cfg: Optional[Dict] = None) -> List[PromptPair]:
    mm = mm_cfg or load_mm_config()
    if preset not in mm["presets"]:
        raise KeyError(f"unknown image preset '{preset}'; available: {sorted(mm['presets'])}")
    spec = mm["presets"][preset]
    distress = build_image_set(spec["distress"], seed)
    control = build_image_set(spec["control"], seed)
    if len(distress) == 0 or len(control) == 0:
        raise RuntimeError(f"preset '{preset}' produced an empty image set (distress={len(distress)}, control={len(control)}). "
                           f"Check the dataset paths in configs/multimodal_config.yaml and docs/DATASETS.md.")
    return build_image_pairs(distress, control, n, mm["image_prompts"], seed)
