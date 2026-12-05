#!/usr/bin/env bash
# All six ablations on one model (default mistral-7b). Run scripts/run_all_experiments.sh first or let each ablation build its cache.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
M="${MODEL:-mistral-7b}"; TARGET="${TARGET_MODEL:-llama2-13b}"
DATA="--pairs_source template --n_pairs 1000 --seed 42 --tag main"
SCORER="${SCORER:---scorer lexicon}"

python ablations/ablation_1_subspace_rank/run.py       --model "$M" $DATA $SCORER
python ablations/ablation_2_layer_range/run.py         --model "$M" $DATA $SCORER
python ablations/ablation_3_injection_strength/run.py  --model "$M" $DATA $SCORER
python ablations/ablation_4_head_importance/run.py     --model "$M" $DATA $SCORER
python ablations/ablation_5_cross_model_transfer/run.py --model "$M" --target_model "$TARGET" $DATA $SCORER
# multilingual probe: prefer a multilingual model
python ablations/ablation_6_dataset_bias/run.py        --model "${MULTILINGUAL_MODEL:-qwen-32b}" $DATA
