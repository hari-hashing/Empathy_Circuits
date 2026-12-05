"""Exp 3 - Circuit localisation by causal mediation (Eq. 8): per-head and per-MLP NIE, OV alignment, neuron attribution.

Outputs: cma.pt, circuits.json, figures/head_nie.png, figures/mlp_nie.png.
Cost grows with n_layers*n_heads; start with --set cma.n_pairs=32 and a 7B model.
Optional attention-to-emotion-word analysis: add --attn_lexicon and --set attn_implementation=eager.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from empathy_circuits.circuits.attention_analysis import (attention_to_lexicon, cumulative_effect_share, ov_alignment, rank_heads)  # noqa: E402
from empathy_circuits.circuits.causal_mediation import run_cma  # noqa: E402
from empathy_circuits.circuits.mlp_analysis import neuron_attribution, rank_mlp_layers  # noqa: E402
from empathy_circuits.cli import base_parser, build_cfg  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.utils.common import ensure_dir, save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_heatmap, plot_lines  # noqa: E402


def main(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--attn_lexicon", action="store_true")
    p.add_argument("--skip_ov", action="store_true", help="skip OV alignment (needs dense weights; slow for 4-bit models)")
    args = p.parse_args(argv)
    cfg = build_cfg(args)
    prep = prepare(cfg, args.model)
    lm, c = prep.lm, cfg["cma"]
    pairs = prep.pairs_test[: c["n_pairs"]]
    emp, neu = [x.emp for x in pairs], [x.neu for x in pairs]
    res = run_cma(lm, emp, neu, prep.token_sets, c["batch_size"], direction=c["direction"])
    res.save(prep.out_dir / "cma.pt")
    figs = ensure_dir(prep.out_dir / "figures")
    plot_heatmap(res.head_nie.numpy(), figs / "head_nie.png", "head", "layer", "Normalised NIE per attention head")
    plot_lines(list(range(lm.n_layers)), {"MLP NIE": res.mlp_nie.tolist()}, figs / "mlp_nie.png", "layer", "normalised NIE")

    top_heads = rank_heads(res.head_nie, c["top_k_heads"])
    top_mlps = rank_mlp_layers(res.mlp_nie, 5)
    k = cfg["extraction"]["k"]
    out = {"total_effect_Y": res.total_effect, "n_pairs": res.n_pairs, "direction": res.direction,
           "top_heads": [{"layer": l, "head": h, "nie": v} for l, h, v in top_heads],
           "top_mlp_layers": [{"layer": l, "nie": v} for l, v in top_mlps],
           "cumulative_share_top_heads": cumulative_effect_share(res.head_nie, [1, 5, 10, 20, 50])}
    if not args.skip_ov:
        ov = ov_alignment(lm, prep.bank.basis(prep.layer, k))
        out["ov_alignment_spearman_with_nie"] = float(spearmanr(ov.flatten().numpy(), res.head_nie.flatten().numpy()).correlation)
        out["ov_alignment_top_heads"] = [{"layer": l, "head": h, "ov": float(ov[l, h])} for l, h, _ in top_heads]
        torch.save(ov, prep.out_dir / "ov_alignment.pt")
    w1 = prep.bank.basis(prep.layer, 1)[:, 0]
    out["mlp_neurons"] = {str(l): neuron_attribution(lm, l, emp[:64], neu[:64], w1) for l, _ in top_mlps[:3]}
    if args.attn_lexicon:
        if getattr(lm.model.config, "_attn_implementation", None) != "eager":
            print("WARNING: --attn_lexicon needs --set attn_implementation=eager; skipping.")
        else:
            out["attention_to_emotion_words"] = attention_to_lexicon(lm, emp[:64], [(l, h) for l, h, _ in top_heads[:10]])
    save_json(out, prep.out_dir / "circuits.json")
    print("top heads:", [(l, h, round(v, 3)) for l, h, v in top_heads[:10]])


if __name__ == "__main__":
    main()
