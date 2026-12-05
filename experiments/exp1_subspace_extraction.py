"""Exp 1 - Empathy-subspace extraction and diagnostics (paper Sections 5, 9).

Outputs in results/<model>/<tag>/: acts.pt, bank.pt, token_sets.json, summary.json, per_layer.json, figures/*.png
Run:  python experiments/exp1_subspace_extraction.py --model mistral-7b --n_pairs 1000 --k 10
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from empathy_circuits.cli import base_parser, build_cfg  # noqa: E402
from empathy_circuits.extraction.logit_lens import logit_lens_curve, vocab_projection  # noqa: E402
from empathy_circuits.extraction.subspace_extractor import (clarity, length_confound, linear_probe_accuracy, separability)  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.utils.common import ensure_dir, save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_lines  # noqa: E402


def _lengths(lm, items):
    tok = lm.tokenizer
    return [len(tok(it if isinstance(it, str) else it["text"], add_special_tokens=False)["input_ids"]) for it in items]


def main(argv=None):
    args = base_parser(__doc__).parse_args(argv)
    cfg = build_cfg(args)
    prep = prepare(cfg, args.model)
    lm, bank, layer, k, a = prep.lm, prep.bank, prep.layer, cfg["extraction"]["k"], prep.acts
    out, figs = prep.out_dir, ensure_dir(prep.out_dir / "figures")
    L = bank.n_layers
    ks = [x for x in (1, 5, 10, 20, 50) if x <= bank.bases.shape[2]]

    per_layer = {"explained": {str(x): [bank.explained(l, x) for l in range(L)] for x in ks}, "auroc": [], "dprime": []}
    for l in range(L):
        s = separability(a["emp_test"][:, l], a["neu_test"][:, l], bank.bases[l, :, 0])
        per_layer["auroc"].append(s["auroc"]); per_layer["dprime"].append(s["dprime"])
    save_json(per_layer, out / "per_layer.json")
    plot_lines(list(range(L)), {f"k={x}": per_layer["explained"][str(x)] for x in ks}, figs / "explained_variance_by_layer.png",
               "layer", "variance explained (train)", "Variance explained by top-k directions")
    plot_lines(list(range(L)), {"held-out AUROC": per_layer["auroc"]}, figs / "heldout_auroc_by_layer.png", "layer", "AUROC (top direction)")

    W = bank.basis(layer, k)
    w1 = bank.basis(layer, 1)[:, 0]
    probe_k = linear_probe_accuracy(a["emp_train"][:, layer], a["neu_train"][:, layer], a["emp_test"][:, layer], a["neu_test"][:, layer], W)
    probe_full = linear_probe_accuracy(a["emp_train"][:, layer], a["neu_train"][:, layer], a["emp_test"][:, layer], a["neu_test"][:, layer], None)
    sc_e = (a["emp_test"][:, layer].float() @ w1).numpy()
    sc_n = (a["neu_test"][:, layer].float() @ w1).numpy()
    conf_e = length_confound(sc_e, _lengths(lm, prep.items("test", "emp")))
    conf_n = length_confound(sc_n, _lengths(lm, prep.items("test", "neu")))

    lens = logit_lens_curve(lm, torch.cat([a["emp_test"], a["neu_test"]]), prep.token_sets)
    lens_e = logit_lens_curve(lm, a["emp_test"], prep.token_sets)
    lens_n = logit_lens_curve(lm, a["neu_test"], prep.token_sets)
    plot_lines(list(range(L)), {"empathic prompts": lens_e, "neutral prompts": lens_n}, figs / "logit_lens.png", "layer", "empathy logit-diff Y")
    vocab = vocab_projection(lm, w1)

    summary = {
        "model": args.model, "tag": cfg["tag"], "layer": layer, "k": k, "n_layers": L, "d_model": lm.d_model, "params_b": lm.params_b,
        "n_train_pairs": len(prep.pairs_train), "n_test_pairs": len(prep.pairs_test), "pairs_hash": prep.pairs_hash,
        "explained_train": {str(x): bank.explained(layer, x) for x in ks},
        "clarity_top10": clarity(bank.sigma[layer], cfg["scaling"]["top"]),
        "heldout_separability": separability(a["emp_test"][:, layer], a["neu_test"][:, layer], w1),
        "probe_acc_k_dims": probe_k, "probe_acc_full_activations": probe_full,
        "length_confound_spearman": {"empathic": conf_e, "neutral": conf_n},
        "logit_lens_Y_by_layer": lens, "vocab_projection_top_tokens": vocab,
        "learned_token_sets": {"empathic": prep.token_sets.empathic_tokens[:12], "neutral": prep.token_sets.neutral_tokens[:12]},
        "layer_selection_dprime": prep.layer_scores,
        "caveat": "Separability of a difference-in-means direction on matched pairs is expected by construction; "
                  "see controls (length confound, neutral_kind variants, random-subspace interventions) before claiming 'empathy'.",
    }
    save_json(summary, out / "summary.json")
    print(f"layer={layer}  explained@k={summary['explained_train']}  AUROC={summary['heldout_separability']['auroc']:.3f}")


if __name__ == "__main__":
    main()
