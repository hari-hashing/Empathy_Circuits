"""Text dataset loaders (EmpatheticDialogues, GoEmotions) with offline fallbacks.

Hosting / formats of public datasets change; if a Hub id below stops working, point `local_dir` at a local copy
(see docs/DATASETS.md) or override the id via the `hf_id` argument.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional

NEGATIVE_EMOTIONS = {
    "afraid", "angry", "annoyed", "anxious", "apprehensive", "ashamed", "devastated", "disappointed", "disgusted",
    "embarrassed", "furious", "guilty", "jealous", "lonely", "sad", "terrified",
}


def _fix(text: str) -> str:
    return str(text).replace("_comma_", ",").strip()


def load_empathetic_dialogues(split: str = "train", max_samples: Optional[int] = None, hf_id: str = "facebook/empathetic_dialogues",
                              local_dir: Optional[str] = None, seed: int = 0) -> List[Dict]:
    """Returns [{conv_id, emotion, situation, speaker_utt, listener_utt}] (first exchange of each dialogue)."""
    rows = None
    if local_dir is not None:
        import pandas as pd

        f = Path(local_dir) / f"{split}.csv"
        rows = pd.read_csv(f, on_bad_lines="skip").to_dict("records")
    else:
        from datasets import load_dataset

        ds = None
        for kwargs in ({}, {"revision": "refs/convert/parquet"}):
            try:
                ds = load_dataset(hf_id, split=split, **kwargs)
                break
            except Exception as e:  # noqa: BLE001
                err = e
        if ds is None:
            raise RuntimeError(f"Could not load {hf_id}: {err}. Download EmpatheticDialogues manually and pass local_dir "
                               f"(CSV with columns conv_id, utterance_idx, context, prompt, speaker_idx, utterance).")
        rows = [dict(r) for r in ds]
    by_conv: Dict[str, Dict[int, Dict]] = {}
    for r in rows:
        by_conv.setdefault(str(r["conv_id"]), {})[int(r["utterance_idx"])] = r
    out = []
    for cid, turns in by_conv.items():
        if 1 in turns and 2 in turns:
            out.append({"conv_id": cid, "emotion": str(turns[1]["context"]), "situation": _fix(turns[1]["prompt"]),
                        "speaker_utt": _fix(turns[1]["utterance"]), "listener_utt": _fix(turns[2]["utterance"])})
    random.Random(seed).shuffle(out)
    return out[:max_samples] if max_samples else out


def load_go_emotions(split: str = "train", max_samples: Optional[int] = None, hf_id: str = "google-research-datasets/go_emotions",
                     seed: int = 0) -> List[Dict]:
    """Returns [{text, labels: [emotion names]}]."""
    from datasets import load_dataset

    ds = load_dataset(hf_id, "simplified", split=split)
    names = ds.features["labels"].feature.names
    rows = [{"text": r["text"], "labels": [names[i] for i in r["labels"]]} for r in ds]
    random.Random(seed).shuffle(rows)
    return rows[:max_samples] if max_samples else rows
