# Ablation 2 - Layer range

**Question.** The paper reports that early layers have negligible effect, mid layers carry the attention-side effect and late
layers the MLP-side effect. Does intervening only in early / mid / late layers reproduce that picture, and does a per-layer
subspace behave differently from the single subspace broadcast to every layer (paper Eq. 6)?

**Run.** `python ablations/ablation_2_layer_range/run.py --model mistral-7b`
(`--set ablation.single_layer_sweep=true` adds a per-layer sweep.)

**Outputs.** `results.json`, `range_ablation.png`, optionally `single_layer_sweep.png`.

**Caveat.** With a shared basis, the subspace is estimated at one layer and reused elsewhere; the residual-stream basis can drift
across layers, so per-layer mode is the more conservative check.
