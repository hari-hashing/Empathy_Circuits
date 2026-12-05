# Empathy Circuits in LLMs and VLMs

Code for a mechanistic study of empathy in language models, following *"Empathy Circuits in Large Language Models: A Mechanistic,
Causal, and Universal Representation"* (A. Ashok, IIT Kharagpur), plus a multimodal extension to public vision-language models.
Sized to run on **one A100**.

> **Status.** The code has been written against the Hugging Face / PyTorch APIs but **has not been executed end-to-end by its
> author**; it was only syntax-checked. An embedded test suite (`tests/`, CPU, offline, randomly initialised tiny Llama) is
> included - run `pytest` first. **No experimental results are included or claimed.** All numbers must come from your own runs.
> Read `docs/PAPER_NOTES.md` for places where this code deliberately departs from, or adds controls to, the paper.

## What is implemented

| Paper section | Module / script | What it does |
|---|---|---|
| §5 subspace extraction (Eqs. 4-5) | `extraction/`, `experiments/exp1_*` | last-token residuals at every layer, per-layer SVD of (empathic - neutral) differences, held-out AUROC / probe / length-confound checks, logit lens |
| §6 causal interventions (Eqs. 6-7) | `interventions/`, `experiments/exp2_*` | subspace ablation, empathy-vector injection, **random-subspace / random-direction controls**, empathy score + BERTScore + perplexities |
| §7 circuit localisation (Eq. 8) | `circuits/`, `experiments/exp3_*` | causal mediation per head and MLP, OV-circuit alignment with the subspace, MLP neuron attribution, attention to emotion words |
| §8 universality (Eq. 9) | `universality/`, `experiments/exp4_*` | shared-prompt Procrustes in a common PCA space, principal angles, shuffled / random nulls, alignment-free score correlation |
| §9 scaling | `scaling/`, `experiments/exp5_*` | clarity vs model size (N in billions), leave-one-out error, power-law comparison |
| extension | `multimodal/`, `src/empathy_circuits/multimodal/` | the same analysis for VLMs, with image-driven contrasts and text->image transfer |

## Layout

```
configs/      base_config.yaml, models.yaml (LLM + VLM registry), multimodal_config.yaml (image presets)
src/empathy_circuits/   data/ models/ extraction/ interventions/ circuits/ universality/ scaling/ metrics/ multimodal/ utils/
                        cli.py (shared flags)   pipeline.py (cached model+pairs+activations+subspaces)
experiments/  exp1_subspace_extraction.py ... exp5_scaling_laws.py
ablations/    ablation_1_subspace_rank/  ablation_2_layer_range/  ablation_3_injection_strength/
              ablation_4_head_importance/  ablation_5_cross_model_transfer/  ablation_6_dataset_bias/
              (each folder: run.py, config.yaml, README.md)
multimodal/   vlm_empathy_analysis.py, vlm_exp1_subspace.py, vlm_exp2_intervention.py, vlm_exp3_universality.py
scripts/      run_all_experiments.sh, run_ablations.sh, run_multimodal.sh, download_data.sh, train_empathy_scorer.py
tests/        embedded unit + end-to-end plumbing tests (offline, CPU)
docs/         DATASETS.md, COMPUTE_A100.md, PAPER_NOTES.md
```

## Setup

```bash
conda env create -f environment.yml && conda activate empathy_circuits     # or: pip install -r requirements.txt && pip install -e .
huggingface-cli login            # needed for gated models (Llama-2)
pytest                           # embedded tests (no downloads, CPU)
```

## Quick start

```bash
# 1. subspace (caches activations / subspaces under results/<model>/<tag>/)
python experiments/exp1_subspace_extraction.py --model mistral-7b --n_pairs 1000 --k 10 --tag main
# 2. causal interventions with controls
python experiments/exp2_causal_intervention.py --model mistral-7b --tag main --scorer lexicon
# 3. circuits (start small: --set cma.n_pairs=32)
python experiments/exp3_circuit_localization.py --model mistral-7b --tag main
# 4-5. across models (run exp1 for each with the SAME data flags first)
python experiments/exp4_universality.py --runs results/mistral-7b/main results/llama2-13b/main
python experiments/exp5_scaling_laws.py --runs results/tinyllama/main results/mistral-7b/main results/llama2-13b/main
# all LLM experiments / all ablations / the VLM analysis
bash scripts/run_all_experiments.sh;  bash scripts/run_ablations.sh;  IMAGE_PRESET=emoset_vs_coco bash scripts/run_multimodal.sh
```
Any config key can be overridden: `--set interventions.alpha_values=[1,2] cma.n_pairs=64`. Hardware guidance: `docs/COMPUTE_A100.md`.

## Ablation studies (one folder each)

1. **Subspace rank** - behavioural and diagnostic effect of k vs random-k.
2. **Layer range** - early / mid / late / all, shared vs per-layer basis, optional single-layer sweep.
3. **Injection strength** - alpha sweep (relative or absolute), coherence cut-offs, random-direction control.
4. **Head importance** - knock out top-n heads / MLP layers by NIE vs random.
5. **Cross-model transfer** - map one model's direction into another and steer with it (sequential loading for one GPU).
6. **Dataset / language bias** - neutral-control type, es / hi / zh template sets, EmpatheticDialogues-vs-GoEmotions.

## Multimodal (VLM) analysis

Public VLMs: LLaVA-1.5-7B/13B, InstructBLIP-Vicuna-7B, Qwen2-VL-7B-Instruct. Image datasets (presets): EmoSet, FER+/FER2013,
AffectNet (gated), COCO val2017 as neutral scenes, plus a synthetic smoke-test preset - see `docs/DATASETS.md`.
Per image pair the text prompt is identical and emotionally neutral; only the image differs. The analysis asks:
(i) does an image-driven empathy subspace exist, (ii) does the **text-derived** subspace separate image pairs and steer
image-prompted generations (cross-modal transfer, with chance levels and random controls), (iii) do the same heads mediate text
and image contrasts, (iv) is the text subspace shared across VLMs and their language backbones.

```bash
python multimodal/vlm_empathy_analysis.py --model llava-1.5-7b --image_preset emoset_vs_coco --tag vlm
```

## Metrics and caveats

* Empathy score: `--scorer lexicon` is an offline English phrase-pattern **proxy**, not a validated measure. For real runs supply a
  RoBERTa scorer (`--scorer roberta --empathy_model <path>`; `scripts/train_empathy_scorer.py` trains one from your labelled CSV).
* `logit_y` (empathic vs neutral first-token logit gap, token sets learned on the train split) is a cheap behavioural proxy that
  complements, not replaces, scored generations.
* 32B / 70B models run in NF4 on one A100. Hook-based CMA only patches the last token.
* Dual use: steering empathy up or down can enable manipulation (see the paper's Broader Impact). Do not deploy steered models in
  sensitive settings without disclosure.
