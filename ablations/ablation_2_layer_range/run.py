"""Ablation 2 - Which layers matter? Apply ablation / injection only in early, mid, late or all layers, with a shared
(paper) or per-layer subspace.  Optional single-layer sweep using the cheap logit-Y metric.
Run:  python ablations/ablation_2_layer_range/run.py --model mistral-7b
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from empathy_circuits.cli import base_parser, build_cfg  # noqa: E402
from empathy_circuits.interventions.ablation import SubspaceAblation  # noqa: E402
from empathy_circuits.interventions.evaluate import evaluate_condition, strip_texts  # noqa: E402
from empathy_circuits.interventions.injection import SubspaceInjection, residual_scales  # noqa: E402
from empathy_circuits.interventions.suite import add_deltas, bases_for, dirs_for  # noqa: E402
from empathy_circuits.metrics.empathy_score import build_scorer  # noqa: E402
from empathy_circuits.metrics.logit_metrics import score_items  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.utils.common import parse_layers, save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_bars, plot_lines  # noqa: E402


def main(argv=None):
    args = base_parser(__doc__, str(HERE / "config.yaml")).parse_args(argv)
    cfg = build_cfg(args)
    prep = prepare(cfg, args.model)
    lm, iv, k, l = prep.lm, cfg["interventions"], cfg["extraction"]["k"], prep.layer
    pairs = prep.pairs_test[: iv["n_eval_prompts"]]
    emp, neu = [p.emp for p in pairs], [p.neu for p in pairs]
    scorer, scales = build_scorer(cfg), residual_scales(prep.acts["neu_train"])
    kw = dict(max_new_tokens=iv["max_new_tokens"], batch_size=iv["gen_batch_size"], use_bertscore=cfg["metrics"]["bertscore"],
              bertscore_model=cfg["metrics"]["bertscore_model"])
    base_e = evaluate_condition(lm, emp, None, scorer, prep.token_sets, **kw)
    base_n = evaluate_condition(lm, neu, None, scorer, prep.token_sets, **kw)
    alpha = iv["default_alpha"]
    sc = scales if iv["alpha_mode"] == "relative" else {i: 1.0 for i in range(lm.n_layers)}
    rows = []
    for mode in cfg["ablation"]["basis_modes"]:
        for rng in cfg["ablation"]["ranges"]:
            layers = parse_layers(rng, lm.n_layers)
            ab = SubspaceAblation(lm, bases_for(prep.bank, l, layers, mode, k), iv["positions"])
            ra = add_deltas(evaluate_condition(lm, emp, ab, scorer, prep.token_sets, baseline_texts=base_e["texts"], **kw), base_e)
            inj = SubspaceInjection(lm, dirs_for(prep.bank, l, layers, mode), alpha, {i: sc[i] for i in layers}, iv["positions"])
            ri = add_deltas(evaluate_condition(lm, neu, inj, scorer, prep.token_sets, baseline_texts=base_n["texts"], **kw), base_n)
            rows.append({"basis_mode": mode, "range": rng, "layers": layers, "ablate": strip_texts(ra), "inject": strip_texts(ri)})
            print(f"[{mode:9s}] {rng:5s}: ablate d_logitY={ra['d_logit_y']:+.3f}  inject d_logitY={ri['d_logit_y']:+.3f}")
    out_dir = prep.out_dir / "ablation_2_layer_range"
    res = {"baseline_emp": strip_texts(base_e), "baseline_neu": strip_texts(base_n), "alpha": alpha, "layer": l, "rows": rows}
    if cfg["ablation"].get("single_layer_sweep"):
        y0 = float(score_items(lm, emp, prep.token_sets, 16).mean())
        sweep = []
        for i in range(lm.n_layers):
            ab = SubspaceAblation(lm, bases_for(prep.bank, l, [i], iv["basis_mode"], k), iv["positions"])
            sweep.append(float(score_items(lm, emp, prep.token_sets, 16, ab).mean()) - y0)
        res["single_layer_ablation_d_logit_y"] = sweep
        plot_lines(list(range(lm.n_layers)), {"ablate single layer": sweep}, out_dir / "single_layer_sweep.png", "layer", "change in logit-Y")
    save_json(res, out_dir / "results.json")
    shared = [r for r in rows if r["basis_mode"] == iv["basis_mode"]]
    plot_bars([r["range"] for r in shared], [r["ablate"]["d_logit_y"] for r in shared], out_dir / "range_ablation.png", "change in logit-Y",
              "Ablation by layer range")


if __name__ == "__main__":
    main()
