#!/usr/bin/env bash
# Core LLM experiments sized for ONE A100. Edit MODELS to what fits your card (see docs/COMPUTE_A100.md).
#   A100-40GB: tinyllama mistral-7b llama2-13b qwen-32b      (qwen-32b runs in NF4)
#   A100-80GB: add llama2-70b                                  (NF4, ~36-40 GB of weights)
# Every model must see IDENTICAL prompts: keep the data flags below the same for all of them.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

MODELS=(${MODELS:-tinyllama mistral-7b llama2-13b qwen-32b})
DATA="--pairs_source template --n_pairs 1000 --seed 42 --tag main"
SCORER="${SCORER:---scorer lexicon}"      # use e.g. "--scorer roberta --empathy_model path/to/your/model" for real runs

for m in "${MODELS[@]}"; do
  echo "=== exp1 $m ==="; python experiments/exp1_subspace_extraction.py --model "$m" $DATA
done
for m in "${MODELS[@]}"; do
  echo "=== exp2 $m ==="; python experiments/exp2_causal_intervention.py --model "$m" $DATA $SCORER
done
# Causal mediation is O(layers x heads) forward passes: run it on the models you care about (paper uses Mistral-7B).
for m in mistral-7b; do
  echo "=== exp3 $m ==="; python experiments/exp3_circuit_localization.py --model "$m" $DATA
done
RUNS=(); for m in "${MODELS[@]}"; do RUNS+=("results/$m/main"); done
python experiments/exp4_universality.py --runs "${RUNS[@]}" --output_dir results/universality
python experiments/exp5_scaling_laws.py --runs "${RUNS[@]}" --output_dir results/scaling
