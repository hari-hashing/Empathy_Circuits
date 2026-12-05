"""Ablation 5 - Cross-model transfer: take the empathy direction of a SOURCE model, map it into a TARGET model through the
shared-prompt Procrustes alignment, and steer the target with it.  Compared with the target's own direction, a random
direction, and (same-width models only) the un-mapped source vector.
One A100: the two models are loaded one after the other (source is freed before the target is loaded).
Run:  python ablations/ablation_5_cross_model_transfer/run.py --model mistral-7b --target_model llama2-13b
"""
import gc
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import torch  # noqa: E402

from empathy_circuits.cli import base_parser, build_cfg  # noqa: E402
from empathy_circuits.interventions.evaluate import evaluate_condition, strip_texts  # noqa: E402
from empathy_circuits.interventions.injection import SubspaceInjection, residual_scales  # noqa: E402
from empathy_circuits.interventions.suite import add_deltas  # noqa: E402
from empathy_circuits.metrics.empathy_score import build_scorer  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.universality.cross_model import rep_from_prepared, transfer_direction  # noqa: E402
from empathy_circuits.utils.common import parse_layers, save_json  # noqa: E402
from empathy_circuits.utils.linalg import random_orthonormal  # noqa: E402


def main(argv=None):
    p = base_parser(__doc__, str(HERE / "config.yaml"))
    p.add_argument("--target_model", required=True)
    args = p.parse_args(argv)
    cfg = build_cfg(args)
    k = cfg["extraction"]["k"]

    src = prepare(cfg, args.model)                     # --model is the SOURCE
    rep_s, w_src = rep_from_prepared(src, k), src.bank.basis(src.layer, 1)[:, 0].clone()
    try:
        src.lm.model.to("cpu")          # fails for bitsandbytes-quantised models; they are simply released below
    except Exception:  # noqa: BLE001
        pass
    del src
    gc.collect()
    torch.cuda.empty_cache()

    tgt = prepare(cfg, args.target_model)
    rep_t = rep_from_prepared(tgt, k)
    lm, iv, ab = tgt.lm, cfg["interventions"], cfg["ablation"]
    w_nat = tgt.bank.basis(tgt.layer, 1)[:, 0]
    w_tr = transfer_direction(rep_s, rep_t, w_src, ab["p"])
    cos = lambda a, b: float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))
    layers = parse_layers(iv["inject_layers"], lm.n_layers)
    scales = residual_scales(tgt.acts["neu_train"])
    sc = scales if iv["alpha_mode"] == "relative" else {i: 1.0 for i in range(lm.n_layers)}
    pairs = tgt.pairs_test[: iv["n_eval_prompts"]]
    neu = [x.neu for x in pairs]
    scorer = build_scorer(cfg)
    kw = dict(max_new_tokens=iv["max_new_tokens"], batch_size=iv["gen_batch_size"], use_bertscore=cfg["metrics"]["bertscore"],
              bertscore_model=cfg["metrics"]["bertscore_model"])
    base = evaluate_condition(lm, neu, None, scorer, tgt.token_sets, **kw)
    dirs = {"native": w_nat, "transferred": w_tr, "random": random_orthonormal(lm.d_model, 1, 4242)[:, 0]}
    if w_src.shape[0] == lm.d_model:
        dirs["unmapped_source"] = w_src
    res = {"source": args.model, "target": args.target_model, "layer_source": rep_s.layer, "layer_target": rep_t.layer,
           "cos_transferred_vs_native": cos(w_tr, w_nat), "cos_random_vs_native": cos(dirs["random"], w_nat),
           "baseline": strip_texts(base), "alphas": {}}
    if "unmapped_source" in dirs:
        res["cos_unmapped_vs_native"] = cos(w_src, w_nat)
    for a in ab["alphas"]:
        res["alphas"][str(a)] = {}
        for name, d in dirs.items():
            r = add_deltas(evaluate_condition(lm, neu, SubspaceInjection(lm, {i: d for i in layers}, a, {i: sc[i] for i in layers}, iv["positions"]),
                                              scorer, tgt.token_sets, baseline_texts=base["texts"], **kw), base)
            res["alphas"][str(a)][name] = strip_texts(r)
            print(f"alpha={a} {name:16s} d_logitY={r['d_logit_y']:+.3f} d_empathy={r['d_empathy_pct']:+.1f}%")
    save_json(res, tgt.out_dir / f"ablation_5_transfer_{args.model}_to_{args.target_model}".replace("/", "__") / "results.json")


if __name__ == "__main__":
    main()
