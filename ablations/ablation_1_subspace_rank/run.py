"""Ablation 1 - Subspace rank k: how many directions carry the empathy signal, and how much does removing k directions hurt?

For each k: variance explained (train), held-out probe accuracy on the k-dim projection, energy of held-out difference
vectors inside the subspace (chance = k/d), and the behavioural effect of ablating k directions vs k RANDOM directions.
Run:  python ablations/ablation_1_subspace_rank/run.py --model mistral-7b
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from empathy_circuits.cli import base_parser, build_cfg  # noqa: E402
from empathy_circuits.extraction.subspace_extractor import linear_probe_accuracy  # noqa: E402
from empathy_circuits.interventions.ablation import SubspaceAblation  # noqa: E402
from empathy_circuits.interventions.evaluate import evaluate_condition, strip_texts  # noqa: E402
from empathy_circuits.interventions.suite import add_deltas, bases_for, random_bases  # noqa: E402
from empathy_circuits.metrics.empathy_score import build_scorer  # noqa: E402
from empathy_circuits.multimodal.cross_modal import energy_captured  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.utils.common import parse_layers, save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_lines  # noqa: E402


def main(argv=None):
    args = base_parser(__doc__, str(HERE / "config.yaml")).parse_args(argv)
    cfg = build_cfg(args)
    prep = prepare(cfg, args.model)
    lm, iv, a, l = prep.lm, cfg["interventions"], prep.acts, prep.layer
    ks = [k for k in cfg["ablation"]["k_values"] if k <= prep.bank.bases.shape[2]]
    pairs = prep.pairs_test[: iv["n_eval_prompts"]]
    emp = [p.emp for p in pairs]
    scorer = build_scorer(cfg)
    layers = parse_layers(iv["ablate_layers"], lm.n_layers)
    kw = dict(max_new_tokens=iv["max_new_tokens"], batch_size=iv["gen_batch_size"], use_bertscore=cfg["metrics"]["bertscore"],
              bertscore_model=cfg["metrics"]["bertscore_model"])
    base = evaluate_condition(lm, emp, None, scorer, prep.token_sets, **kw)
    V = a["emp_test"][:, l].float() - a["neu_test"][:, l].float()
    rows = []
    for k in ks:
        W = prep.bank.basis(l, k)
        ab = SubspaceAblation(lm, bases_for(prep.bank, l, layers, iv["basis_mode"], k), iv["positions"])
        r = add_deltas(evaluate_condition(lm, emp, ab, scorer, prep.token_sets, baseline_texts=base["texts"], **kw), base)
        ctrl = []
        for s in range(iv["n_random_controls"]):
            rb = SubspaceAblation(lm, random_bases(lm.d_model, k, layers, 1000 + s), iv["positions"])
            ctrl.append(add_deltas(evaluate_condition(lm, emp, rb, scorer, prep.token_sets, baseline_texts=base["texts"], **kw), base))
        rows.append({"k": k, "explained_train": prep.bank.explained(l, k),
                     "probe_acc_heldout": linear_probe_accuracy(a["emp_train"][:, l], a["neu_train"][:, l], a["emp_test"][:, l], a["neu_test"][:, l], W),
                     "energy_heldout": energy_captured(V, W), "ablate": strip_texts(r),
                     "random_control_d_empathy_pct": [c["d_empathy_pct"] for c in ctrl],
                     "random_control_d_logit_y": [c["d_logit_y"] for c in ctrl]})
        print(f"k={k}: explained={rows[-1]['explained_train']:.3f}  d_empathy={r['d_empathy_pct']:+.1f}%  d_logitY={r['d_logit_y']:+.3f}")
    out = prep.out_dir / "ablation_1_subspace_rank"
    save_json({"baseline": strip_texts(base), "layer": l, "rows": rows}, out / "results.json")
    xs = [r["k"] for r in rows]
    plot_lines(xs, {"variance explained": [r["explained_train"] for r in rows], "probe acc": [r["probe_acc_heldout"] for r in rows]},
               out / "rank_vs_variance.png", "k", "fraction", logx=True)
    plot_lines(xs, {"ablate top-k": [r["ablate"]["d_logit_y"] for r in rows],
                    "ablate random-k (mean)": [sum(r["random_control_d_logit_y"]) / len(r["random_control_d_logit_y"]) for r in rows]},
               out / "rank_vs_effect.png", "k", "change in logit-Y", logx=True)


if __name__ == "__main__":
    main()
