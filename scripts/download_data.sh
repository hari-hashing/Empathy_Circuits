#!/usr/bin/env bash
# Data helper. Text datasets are fetched by `datasets` on first use. Image datasets are mostly gated: this script only
# fetches the ones that are openly downloadable and prints instructions for the rest. See docs/DATASETS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
echo "[text] EmpatheticDialogues / GoEmotions are loaded through Hugging Face datasets at runtime (needs internet once)."
if [ "${FETCH_COCO:-0}" = "1" ]; then
  echo "[images] downloading COCO val2017 (~800 MB) as the neutral-scene control ..."
  mkdir -p data/coco
  curl -L -o data/coco/val2017.zip http://images.cocodataset.org/zips/val2017.zip
  unzip -q -o data/coco/val2017.zip -d data/coco
else
  echo "[images] set FETCH_COCO=1 to download COCO val2017 (neutral-scene control for the emoset_vs_coco preset)."
fi
cat <<'TXT'
[images] Manual steps (access terms apply; check the licence of each dataset before use):
  EmoSet-118K : request access from the EmoSet authors' project page, unpack to data/EmoSet-118K/
  FER2013+FER+: FER+ relabels (microsoft/FERPlus on GitHub) + fer2013.csv (Kaggle) -> data/FERPlus/fer2013new.csv, data/fer2013/fer2013.csv
  AffectNet   : request from the AffectNet authors; export folder-per-class to data/AffectNet/train/<class>/
TXT
