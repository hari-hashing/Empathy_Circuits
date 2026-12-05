"""Ablation 3 - Injection strength alpha: where does steering stop being 'more empathic' and start breaking the model?
Empathy-vector injection vs a random direction of equal norm, scored for empathy, coherence (BERTScore) and LM health (ref PPL).
Run:  python ablations/ablation_3_injection_strength/run.py --model mistral-7b
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from empathy_circuits.cli import base_parser, build_cfg  # noqa: E402
from empathy_circuits.interventions.evaluate import evaluate_condition, strip_texts  # noqa: E402
from empathy_circuits.interventions.injection import SubspaceInjection, residual_scales  # noqa: E402
from empathy_circuits.interventions.suite import add_deltas, dirs_for  # noqa: E402
from empathy_circuits.metrics.empathy_score import build_scorer  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.utils.common import parse_layers, save_json  # noqa: E402
from empathy_circuits.utils.linalg import random_orthonormal  # noqa: E402
from empathy_circuits.utils.visualization import plot_lines  # noqa: E402


def main(argv=None):
    args = base_parser(__doc__, str(HERE / "config.yaml")).parse_args(argv)
    cfg = build_cfg(args)
    prep = prepare(cfg, args.model)
    lm, iv, ab = prep.lm, cfg["interventions"], cfg["ablation"]
    pairs = prep.pairs_test[: iv["n_eval_prompts"]]
    neu = [p.neu for p in pairs]
    ref_texts = [x if isinstance(x, str) else x["text"] for x in neu[:64]]
    scorer, scales = build_scorer(cfg), residual_scales(prep.acts["neu_train"])
    layers = parse_layers(iv["inject_layers"], lm.n_layers)
    kw = dict(max_new_tokens=iv["max_new_tokens"], batch_size=iv["gen_batch_size"], ref_texts=ref_texts,
              use_bertscore=cfg["metrics"]["bertscore"], bertscore_model=cfg["metrics"]["bertscore_model"])
    base = evaluate_condition(lm, neu, None, scorer, prep.token_sets, **kw)
    out_dir = prep.out_dir / "ablation_3_injection_strength"
    results = {"baseline": strip_texts(base), "layers": layers, "modes": {}}
    for mode in ab["alpha_modes"]:
        sc = scales if mode == "relative" else {i: 1.0 for i in range(lm.n_layers)}
        dirs = dirs_for(prep.bank, prep.layer, layers, iv["basis_mode"])
        rnd = {i: random_orthonormal(lm.d_model, 1, 2000)[:, 0] for i in layers}
        rows = []
        for a in ab["alphas"]:
            r = add_deltas(evaluate_condition(lm, neu, SubspaceInjection(lm, dirs, a, sc, iv["positions"]), scorer, prep.token_sets,
                                              baseline_texts=base["texts"], **kw), base)
            c = add_deltas(evaluate_condition(lm, neu, SubspaceInjection(lm, rnd, a, sc, iv["positions"]), scorer, prep.token_sets,
                                              baseline_texts=base["texts"], **kw), base)
            safe = (r["bertscore_f1"] >= ab["bertscore_floor"] if r["bertscore_f1"] == r["bertscore_f1"] else True) and \
                   (r["ref_ppl"] <= ab["ppl_factor"] * base["ref_ppl"] if r["ref_ppl"] == r["ref_ppl"] else True)
            rows.append({"alpha": a, "empathy_vector": strip_texts(r), "random_direction": strip_texts(c), "safe": bool(safe)})
            print(f"[{mode}] alpha={a}: empathy={r['empathy_score']:.3f} (random {c['empathy_score']:.3f})  "
                  f"BERTScore={r['bertscore_f1']:.3f}  refPPL={r['ref_ppl']:.2f}  safe={safe}")
        safe_alphas = [r["alpha"] for r in rows if r["safe"]]
        results["modes"][mode] = {"rows": rows, "max_safe_alpha": max(safe_alphas) if safe_alphas else None}
        xs = [r["alpha"] for r in rows]
        plot_lines(xs, {"empathy (vector)": [r["empathy_vector"]["empathy_score"] for r in rows],
                        "empathy (random)": [r["random_direction"]["empathy_score"] for r in rows]},
                   out_dir / f"alpha_empathy_{mode}.png", "alpha", "empathy score")
        plot_lines(xs, {"BERTScore": [r["empathy_vector"]["bertscore_f1"] for r in rows]}, out_dir / f"alpha_coherence_{mode}.png", "alpha", "BERTScore F1")
    save_json(results, out_dir / "results.json")


if __name__ == "__main__":
    main()
