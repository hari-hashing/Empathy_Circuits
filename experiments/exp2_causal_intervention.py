"""Exp 2 - Causal interventions: subspace ablation (Eq. 6) and empathy-vector injection (Eq. 7), WITH random controls.

Outputs: interventions.json, intervention_table.md, generations.json in results/<model>/<tag>/.
Run:  python experiments/exp2_causal_intervention.py --model mistral-7b --k 10
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from empathy_circuits.cli import base_parser, build_cfg  # noqa: E402
from empathy_circuits.interventions.evaluate import strip_texts  # noqa: E402
from empathy_circuits.interventions.injection import residual_scales  # noqa: E402
from empathy_circuits.interventions.suite import markdown_table, run_intervention_suite  # noqa: E402
from empathy_circuits.metrics.empathy_score import build_scorer  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.utils.common import save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_lines  # noqa: E402


def main(argv=None):
    args = base_parser(__doc__).parse_args(argv)
    cfg = build_cfg(args)
    prep = prepare(cfg, args.model)
    n = cfg["interventions"]["n_eval_prompts"]
    pairs = prep.pairs_test[:n]
    emp, neu = [p.emp for p in pairs], [p.neu for p in pairs]
    scorer = build_scorer(cfg)
    scales = residual_scales(prep.acts["neu_train"])
    ref_texts = [x if isinstance(x, str) else x["text"] for x in neu[:64]]
    res = run_intervention_suite(prep.lm, prep.bank, prep.layer, emp, neu, prep.token_sets, scorer, cfg, scales, ref_texts=ref_texts)

    save_json({"cfg": cfg["interventions"], "scorer": scorer.name, "results": {
        "layer": res["layer"], "k": res["k"], "ablate_layers": res["ablate_layers"], "inject_layers": res["inject_layers"],
        "baseline_emp": strip_texts(res["baseline_emp"]), "baseline_neu": strip_texts(res["baseline_neu"]),
        "ablate": strip_texts(res["ablate"]), "ablate_random": [strip_texts(r) for r in res["ablate_random"]],
        "inject": {a: strip_texts(r) for a, r in res["inject"].items()},
        "inject_random": {a: strip_texts(r) for a, r in res["inject_random"].items()}}}, prep.out_dir / "interventions.json")
    save_json({"baseline_emp": res["baseline_emp"]["texts"], "ablate": res["ablate"]["texts"],
               "baseline_neu": res["baseline_neu"]["texts"], "inject": {a: r["texts"] for a, r in res["inject"].items()}},
              prep.out_dir / "generations.json")
    table = markdown_table(res)
    (prep.out_dir / "intervention_table.md").write_text(table, encoding="utf-8")
    alphas = list(res["inject"].keys())
    plot_lines([float(a) for a in alphas],
               {"empathy vector": [res["inject"][a]["empathy_score"] for a in alphas],
                "random direction": [res["inject_random"][a]["empathy_score"] for a in alphas]},
               prep.out_dir / "figures" / "injection_sweep.png", "alpha", "empathy score", "Injection on neutral prompts")
    print(table)


if __name__ == "__main__":
    main()
