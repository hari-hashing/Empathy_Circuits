# Ablation 3 - Injection strength (alpha)

**Question.** Paper Eq. 7 adds `alpha * w1/||w1||` to the residual stream but does not say in what units alpha is measured.
Here alpha is relative to the mean residual norm of each layer (`alpha_mode: relative`) or raw (`absolute`). Where does
steering raise empathy, and where does coherence (BERTScore) / LM health (reference perplexity) collapse?

**Run.** `python ablations/ablation_3_injection_strength/run.py --model mistral-7b`

**Outputs.** `results.json` (incl. `max_safe_alpha` under the thresholds in `config.yaml`), `alpha_empathy_*.png`, `alpha_coherence_*.png`.

**Control.** Every alpha is also run with a random direction of equal norm: an effect that a random direction reproduces is not
evidence for an empathy-specific direction.
