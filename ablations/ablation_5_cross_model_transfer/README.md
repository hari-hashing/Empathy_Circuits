# Ablation 5 - Cross-model transfer of the empathy direction

**Question.** If the empathy subspace is "universal", a direction found in model A, translated into model B's coordinates by an
alignment fitted on *shared prompts* (not on the direction itself), should steer B almost as well as B's own direction and clearly
better than a random direction.

**Run.** `python ablations/ablation_5_cross_model_transfer/run.py --model mistral-7b --target_model llama2-13b`
(`--model` is the source). Both models must use identical data flags (same `--pairs_source/--n_pairs/--seed/--tag`).

**Outputs.** `results.json` with cosines (transferred vs native vs random) and the steering effect of each direction.

**Notes.** The map goes through a p-dimensional PCA space (`ablation.p`), so direction components outside the top-p PCs are lost;
check `cos_transferred_vs_native` before interpreting steering results. The source model is moved to CPU and released before the
target loads, so a single A100 suffices.
