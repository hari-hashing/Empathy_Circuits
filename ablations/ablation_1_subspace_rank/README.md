# Ablation 1 - Subspace rank (k)

**Question.** Is the empathy signal really low-rank (k << d)? How does the behavioural effect of ablation grow with k, and
is it larger than removing k random directions?

**Run.** `python ablations/ablation_1_subspace_rank/run.py --model mistral-7b` (edit `config.yaml` for the k grid).

**Outputs** (`results/<model>/<tag>/ablation_1_subspace_rank/`): `results.json`, `rank_vs_variance.png`, `rank_vs_effect.png`.

**Read it as.** The causal claim needs `ablate top-k` to exceed `ablate random-k` by a clear margin at small k. Variance explained
alone does not show causal relevance. No results are shipped with this repo; run it to obtain them.
