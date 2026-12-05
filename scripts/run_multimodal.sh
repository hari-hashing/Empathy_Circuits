#!/usr/bin/env bash
# VLM empathy analysis. IMAGE_PRESET must exist in configs/multimodal_config.yaml and its data must be on disk (docs/DATASETS.md).
# "synthetic" is a smoke test only (coloured noise images).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
PRESET="${IMAGE_PRESET:-synthetic}"
SCORER="${SCORER:---scorer lexicon}"
VLMS=(${VLMS:-llava-1.5-7b qwen2-vl-7b instructblip-vicuna-7b})   # llava-1.5-13b also fits an A100-40GB in bf16

for m in "${VLMS[@]}"; do
  echo "=== VLM analysis: $m ($PRESET) ==="
  python multimodal/vlm_empathy_analysis.py --model "$m" --image_preset "$PRESET" --pairs_source template --seed 42 --tag vlm $SCORER
done
RUNS=(); for m in "${VLMS[@]}"; do RUNS+=("results/$m/vlm"); done
python multimodal/vlm_exp3_universality.py models --runs "${RUNS[@]}"
