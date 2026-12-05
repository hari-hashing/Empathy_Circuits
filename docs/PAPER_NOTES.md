# Notes on the paper, and how this code handles them

Observations made while implementing the paper (arithmetic is from the paper's own tables). None changes what is implemented
faithfully; they change what the code *controls for* or *how it reports*.

1. **Headline numbers differ.** Abstract: injection improves resonance by 22.1%; Table 3: +20.9% (alpha=1.5). The ablation (-35.4%)
   and strong-injection (+35.4%, alpha=3.0, incoherent) figures coincide. Recompute from your own runs; `exp2` writes both.
2. **"Three fundamental properties"** are announced but four are listed.
3. **Eq. 9 is vacuous when applied to two vectors.** An orthogonal map can send any unit vector to any other, so cosine = 1 after
   fitting R on `w_A, w_B` alone. Models also have different widths (4096 / 5120 / 8192), where a square orthogonal R does not exist.
   Here R is fitted on matched *activations of shared prompts* in a common PCA space and the directions are compared afterwards,
   against shuffled-correspondence and random-subspace nulls (`universality/`).
4. **Scaling law units.** With N in raw parameters, `C = 0.12 log10(N) + 0.15` exceeds 1 for every model above ~1B although C is a
   ratio <= 1; with N in billions it gives ~0.16 / 0.25 / 0.37 for 1.1 / 7 / 70B, whereas the ratios implied by Table 2
   (k=1 over k=10 explained variance) are ~0.29 / 0.33 / 0.38. Three points cannot pin down a law; `exp5` uses billions, reports
   leave-one-out error and a power-law comparison.
5. **"Vast majority within k in [5,15]"** vs Table 2: 45-67% at k=5, 62-83% at k=10. Ablation 1 sweeps k explicitly.
6. **Eq. 4 uses `h_L`** (single layer) while Eq. 6 ablates at every layer with one `W_E`. The code extracts a subspace per layer,
   selects a layer on held-out data, and supports both a shared basis (paper) and per-layer bases (`interventions.basis_mode`).
7. **Uncentred SVD of difference vectors** is dominated by the mean-difference direction, so linear separability of matched pairs is
   largely guaranteed by construction. The code reports held-out separability, a prompt-length confound check, two kinds of neutral
   control (`affect_removed` vs `unrelated`) and random-subspace / random-direction controls for every intervention. The paper
   reports no such controls.
8. **Units of alpha (Eq. 7)** are unspecified; `alpha_mode: relative` (multiples of the layer's mean residual norm) or `absolute`.
9. **Empathy scorer** ("trained RoBERTa reward model") is unnamed. The repo ships an offline lexicon proxy (not validated) and a
   training script for a scorer from data you supply; no checkpoint is bundled.
10. **Citations.** [5] (tuned lens) is cited for causal mediation and [9] (Attention Is All You Need) for superposition; the logit
    lens is named in the abstract but no logit-lens result appears. This repo implements a logit lens (`extraction/logit_lens.py`).
11. **Strong wording** ("proving", "guaranteed emotional guardrails", "universality") rests on 5 models, cosine > 0.7 without a null, and
    an automatic scorer. Treat any conclusion as provisional until the nulls and controls here are run.
12. **Precision.** The 32B / 70B models run in NF4 in this repo's A100 configuration.
