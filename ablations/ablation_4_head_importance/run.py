"""Ablation 4 - Head / MLP importance: mean-ablate the top-n heads ranked by NIE (from causal mediation) vs n RANDOM heads,
and the top-m MLP layers vs random MLP layers.  Measures the drop in empathic behaviour on held-out empathic prompts.
Reuses cma.pt from exp3 if present, otherwise runs CMA first (set --set cma.n_pairs=32 for a quick pass).
Run:  python ablations/ablation_4_head_importance/run.py --model mistral-7b
"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from empathy_circuits.circuits.attention_analysis import rank_heads  # noqa: E402
from empathy_circuits.circuits.causal_mediation import CMAResult, run_cma  # noqa: E402
from empathy_circuits.cli import base_parser, build_cfg  # noqa: E402
from empathy_circuits.interventions.ablation import (HeadKnockout, MLPKnockout, collect_head_means, collect_mlp_means)  # noqa: E402
from empathy_circuits.interventions.evaluate import evaluate_condition, strip_texts  # noqa: E402
from empathy_circuits.interventions.suite import add_deltas  # noqa: E402
from empathy_circuits.metrics.empathy_score import build_scorer  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.utils.common import save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_lines  # noqa: E402


def main(argv=None):
    args = base_parser(__doc__, str(HERE / "config.yaml")).parse_args(argv)
    cfg = build_cfg(args)
    prep = prepare(cfg, args.model)
    lm, iv, ab, c = prep.lm, cfg["interventions"], cfg["ablation"], cfg["cma"]
    cma_path = prep.out_dir / "cma.pt"
    if cma_path.exists() and cfg.get("cache", True):
        cma = CMAResult.load(cma_path)
    else:
        pairs = prep.pairs_test[: c["n_pairs"]]
        cma = run_cma(lm, [p.emp for p in pairs], [p.neu for p in pairs], prep.token_sets, c["batch_size"], direction=c["direction"])
        cma.save(cma_path)

    pairs = prep.pairs_test[: iv["n_eval_prompts"]]
    emp = [p.emp for p in pairs]
    ref_items = prep.items("train", "neu")[:128]
    mean_z, mean_mlp = collect_head_means(lm, ref_items), collect_mlp_means(lm, ref_items)
    scorer = build_scorer(cfg)
    kw = dict(max_new_tokens=iv["max_new_tokens"], batch_size=iv["gen_batch_size"], use_bertscore=cfg["metrics"]["bertscore"],
              bertscore_model=cfg["metrics"]["bertscore_model"])
    base = evaluate_condition(lm, emp, None, scorer, prep.token_sets, **kw)
    ranked = [(l, h) for l, h, _ in rank_heads(cma.head_nie, max(ab["top_n_heads"]))]
    all_heads = [(l, h) for l in range(lm.n_layers) for h in range(lm.n_heads)]
    rows = []
    for n in ab["top_n_heads"]:
        top = ranked[:n]
        r = add_deltas(evaluate_condition(lm, emp, HeadKnockout(lm, top, mean_z), scorer, prep.token_sets, baseline_texts=base["texts"], **kw), base)
        rnd = []
        for s in range(ab["n_random_draws"]):
            heads = random.Random(100 + s).sample(all_heads, min(n, len(all_heads)))
            rnd.append(add_deltas(evaluate_condition(lm, emp, HeadKnockout(lm, heads, mean_z), scorer, prep.token_sets, baseline_texts=base["texts"], **kw), base))
        rows.append({"n_heads": n, "heads": top, "top": strip_texts(r), "random_d_logit_y": [x["d_logit_y"] for x in rnd],
                     "random_d_empathy_pct": [x["d_empathy_pct"] for x in rnd]})
        print(f"top-{n} heads: d_logitY={r['d_logit_y']:+.3f} d_empathy={r['d_empathy_pct']:+.1f}% | random mean d_logitY="
              f"{sum(x['d_logit_y'] for x in rnd) / len(rnd):+.3f}")
    mlp_rows = []
    if ab.get("include_mlp", True):
        order = [int(i) for i in cma.mlp_nie.argsort(descending=True)]
        for m in ab["top_m_mlp_layers"]:
            r = add_deltas(evaluate_condition(lm, emp, MLPKnockout(lm, order[:m], mean_mlp), scorer, prep.token_sets, baseline_texts=base["texts"], **kw), base)
            rnd = []
            for s in range(ab["n_random_draws"]):
                ls = random.Random(200 + s).sample(range(lm.n_layers), m)
                rnd.append(add_deltas(evaluate_condition(lm, emp, MLPKnockout(lm, ls, mean_mlp), scorer, prep.token_sets, baseline_texts=base["texts"], **kw), base))
            mlp_rows.append({"m_layers": m, "layers": order[:m], "top": strip_texts(r), "random_d_logit_y": [x["d_logit_y"] for x in rnd]})
    out_dir = prep.out_dir / "ablation_4_head_importance"
    save_json({"baseline": strip_texts(base), "head_rows": rows, "mlp_rows": mlp_rows, "note": "knock-out = replace by mean over neutral train tokens"},
              out_dir / "results.json")
    xs = [r["n_heads"] for r in rows]
    plot_lines(xs, {"top-n by NIE": [r["top"]["d_logit_y"] for r in rows],
                    "random-n (mean)": [sum(r["random_d_logit_y"]) / len(r["random_d_logit_y"]) for r in rows]},
               out_dir / "head_knockout.png", "number of heads knocked out", "change in logit-Y", logx=True)


if __name__ == "__main__":
    main()
