# Ablation 4 - Head and MLP importance

**Question.** Do the heads / MLP layers with the highest natural indirect effect (exp3) actually carry the behaviour, i.e. does
knocking out the top-n heads reduce empathic output more than knocking out n random heads?

**Run.** `python ablations/ablation_4_head_importance/run.py --model mistral-7b`
(re-uses `cma.pt` from `exp3_circuit_localization.py`; otherwise runs CMA first).

**Outputs.** `results.json`, `head_knockout.png`.

**Notes.** Knock-out = replace the component's output by its mean over neutral-train tokens at every position. Patching (exp3)
tests sufficiency at the last token; knock-out tests necessity everywhere, so the two need not agree. Redundant heads can make
single-head knock-outs look weak (self-repair) - the cumulative curve over n is the informative quantity.
