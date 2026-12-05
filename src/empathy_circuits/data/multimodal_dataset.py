"""Emotion-image datasets for the VLM analysis, behind one small interface.

Supported sources (see docs/DATASETS.md for how to obtain them):
  folder      <root>/<class>/*.jpg|png  (or flat <root>/*.jpg with flat=true)   -> AffectNet exports, COCO val2017, ...
  emoset      EmoSet-118K layout: <root>/image/<emotion>/*.jpg (+ optional train.json / val.json / test.json lists)
  fer_plus    fer2013.csv (48x48 pixel strings) + FER+ relabel csv (fer2013new.csv), majority-vote label
  hf          any Hugging Face image dataset with an image column and a label column
  synthetic   coloured-noise images; smoke tests only
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .contrastive_pairs import PromptPair

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FERPLUS_COLS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]


@dataclass
class ImageRecord:
    image: Any            # path (str) or PIL.Image
    label: str
    source: str
    image_id: str = ""


class EmotionImageSet:
    def __init__(self, records: List[ImageRecord], name: str = ""):
        self.records, self.name = records, name

    def __len__(self):
        return len(self.records)

    def labels(self):
        return sorted({r.label for r in self.records})

    def filter(self, classes: Optional[Sequence[str]]):
        if not classes:
            return self
        cl = {c.lower() for c in classes}
        return EmotionImageSet([r for r in self.records if r.label.lower() in cl], self.name)

    def sample(self, n: int, seed: int = 0):
        recs = list(self.records)
        random.Random(seed).shuffle(recs)
        return EmotionImageSet(recs[:n], self.name)

    # ---------------------------------------------------------------- constructors
    @classmethod
    def from_folder(cls, root, flat: bool = False, source: str = "folder", classes=None):
        root = Path(root)
        recs: List[ImageRecord] = []
        if flat:
            recs = [ImageRecord(str(p), "none", source, p.stem) for p in sorted(root.glob("*")) if p.suffix.lower() in IMG_EXT]
        else:
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                recs += [ImageRecord(str(p), d.name, source, p.stem) for p in sorted(d.rglob("*")) if p.suffix.lower() in IMG_EXT]
        return cls(recs, source).filter(classes)

    @classmethod
    def from_emoset(cls, root, split: Optional[str] = "train", classes=None):
        root = Path(root)
        lst = root / f"{split}.json" if split else None
        recs: List[ImageRecord] = []
        if lst is not None and lst.exists():
            for entry in json.loads(lst.read_text()):
                label, rel = entry[0], entry[1]
                recs.append(ImageRecord(str(root / rel), label, "emoset", Path(rel).stem))
        else:  # fall back to the folder layout
            base = root / "image" if (root / "image").exists() else root
            recs = cls.from_folder(base, source="emoset").records
        return cls(recs, "emoset").filter(classes)

    @classmethod
    def from_fer_plus(cls, fer_csv, ferplus_csv, classes=None, max_samples: Optional[int] = None):
        import numpy as np
        import pandas as pd
        from PIL import Image

        fer = pd.read_csv(fer_csv)
        new = pd.read_csv(ferplus_csv)
        n = min(len(fer), len(new))
        recs: List[ImageRecord] = []
        for i in range(n):
            votes = [float(new.iloc[i][c]) for c in FERPLUS_COLS]
            if sum(votes) < 5:   # mostly unknown / not-a-face
                continue
            label = FERPLUS_COLS[int(np.argmax(votes))]
            px = np.array(fer.iloc[i]["pixels"].split(), dtype=np.uint8).reshape(48, 48)
            recs.append(ImageRecord(Image.fromarray(px).convert("RGB"), label, "fer_plus", f"fer{i}"))
            if max_samples and len(recs) >= max_samples * 20:
                break
        return cls(recs, "fer_plus").filter(classes)

    @classmethod
    def from_hf(cls, hf_id, split="train", image_col="image", label_col="label", label_names=None, classes=None, max_samples=None):
        from datasets import load_dataset

        ds = load_dataset(hf_id, split=split)
        names = label_names or getattr(ds.features[label_col], "names", None)
        recs = []
        for i, r in enumerate(ds):
            lab = r[label_col]
            lab = names[lab] if names is not None and isinstance(lab, int) else str(lab)
            recs.append(ImageRecord(r[image_col], lab, hf_id, f"{hf_id}:{i}"))
            if max_samples and len(recs) >= max_samples * 20:
                break
        return cls(recs, hf_id).filter(classes)

    @classmethod
    def synthetic(cls, kind: str = "dark", n: int = 64, size: int = 96, seed: int = 0):
        import numpy as np
        from PIL import Image

        rng = np.random.default_rng(seed + (0 if kind == "dark" else 1))
        base = np.array([40, 50, 110]) if kind == "dark" else np.array([230, 200, 80])
        recs = []
        for i in range(n):
            arr = np.clip(base[None, None, :] + rng.normal(0, 25, (size, size, 3)), 0, 255).astype(np.uint8)
            recs.append(ImageRecord(Image.fromarray(arr), kind, "synthetic", f"{kind}{i}"))
        return cls(recs, "synthetic")


def build_image_set(spec: Dict[str, Any], seed: int = 0) -> EmotionImageSet:
    t = spec["type"]
    if t == "folder":
        return EmotionImageSet.from_folder(spec["root"], flat=spec.get("flat", False), classes=spec.get("classes"))
    if t == "emoset":
        return EmotionImageSet.from_emoset(spec["root"], spec.get("split", "train"), spec.get("classes"))
    if t == "fer_plus":
        return EmotionImageSet.from_fer_plus(spec["fer_csv"], spec["ferplus_csv"], spec.get("classes"))
    if t == "hf":
        return EmotionImageSet.from_hf(spec["hf_id"], spec.get("split", "train"), spec.get("image_col", "image"),
                                       spec.get("label_col", "label"), spec.get("label_names"), spec.get("classes"))
    if t == "synthetic":
        return EmotionImageSet.synthetic(spec.get("kind", "dark"), spec.get("n", 64), seed=seed)
    raise ValueError(f"unknown image source type {t}")


def build_image_pairs(distress: EmotionImageSet, control: EmotionImageSet, n: int, prompts: Sequence[str], seed: int = 0) -> List[PromptPair]:
    """Each pair shares ONE emotionally neutral text prompt; only the image differs."""
    rng = random.Random(seed)
    d = distress.sample(n, seed).records
    c = control.sample(n, seed + 1).records
    m = min(len(d), len(c), n)
    pairs = []
    for i in range(m):
        text = prompts[rng.randrange(len(prompts))]
        emp = {"text": text, "image": d[i].image, "image_id": d[i].image_id}
        neu = {"text": text, "image": c[i].image, "image_id": c[i].image_id}
        pairs.append(PromptPair(i, emp, neu, group=f"img{i}", source=f"{d[i].source}|{c[i].source}", neu_kind="image_control",
                                meta={"emp_label": d[i].label, "neu_label": c[i].label}))
    return pairs
