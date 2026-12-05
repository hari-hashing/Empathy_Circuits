# Running on one A100

Weights-only memory (approximate; hooks, activations and CUDA context need headroom):

| Model | dtype | weights | A100-40GB | A100-80GB |
|---|---|---|---|---|
| TinyLlama-1.1B | bf16 | ~2.2 GB | yes | yes |
| Mistral-7B / Vicuna-7B / LLaVA-7B / Qwen2-VL-7B / InstructBLIP-7B | bf16 | ~14-17 GB | yes | yes |
| Llama-2-13B / LLaVA-13B | bf16 | ~26 GB | yes (small batches) | yes |
| Qwen1.5-32B | NF4 | ~18-20 GB | yes | yes |
| Llama-2-70B | NF4 | ~36-40 GB | no (not enough headroom) | yes, small batches |

Practical settings
* Run models **sequentially**; every script loads one model (ablation 5 releases the source before loading the target).
* Quantised (NF4) models perturb the residual stream: report them as such. Use `--skip_ov` in exp3 if dequantising weights is slow.
* Causal mediation costs about `n_layers x n_heads` forward passes per batch. Use it on <=13B models, start with
  `--set cma.n_pairs=32`, then raise it. The paper runs CMA on Mistral-7B only.
* Subspace extraction + interventions are cheap by comparison. `extraction.batch_size` 32 is fine for text; the VLM config uses 4.
* Cached activations are `[N, L, d]` float16 per split (e.g. 7B, 1000 pairs: roughly 0.5 GB per side). Delete `results/*/*/acts.pt` to reclaim space.
* `--device cpu --dtype float32` works for TinyLlama and for the embedded tests.
