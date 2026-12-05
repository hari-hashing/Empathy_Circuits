"""Exp 4 - Cross-model universality of the empathy subspace.

Run exp1 first for every model with IDENTICAL data flags (same --pairs_source/--n_pairs/--seed/--tag), then:
  python experiments/exp4_universality.py --runs results/mistral-7b/default results/llama2-13b/default results/qwen-32b/default
Models of different widths are compared in a shared p-dim PCA space (see universality/cross_model.py).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from empathy_circuits.universality.cross_model import cross_model_matrix, load_rep  # noqa: E402
from empathy_circuits.utils.common import ensure_dir, load_config, save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_heatmap  # noqa: E402


def main(argv=None):
    base = load_config()["universality"]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=base["k"])
    ap.add_argument("--p", type=int, default=base["p"])
    ap.add_argument("--n_null", type=int, default=base["n_null"])
    ap.add_argument("--acts_name", default="acts.pt")
    ap.add_argument("--bank_name", default="bank.pt")
    ap.add_argument("--output_dir", default="results/universality")
    args = ap.parse_args(argv)
    reps = [load_rep(r, args.k, args.acts_name, args.bank_name) for r in args.runs]
    res = cross_model_matrix(reps, args.p, args.n_null)
    out = ensure_dir(args.output_dir)
    save_json(res, out / "universality.json")
    plot_heatmap(res["matrix_mean_principal_cos"], out / "universality_matrix.png", title="Mean principal-angle cosine (after Procrustes)",
                 xticks=res["names"], yticks=res["names"], annotate=True, vmin=0, vmax=1)
    for key, r in res["pairs"].items():
        print(f"{key}: top1={r['cos_top1']:.3f} (null {r['cos_top1_shuffled_null']:.3f})  "
              f"mean-pc={r['mean_principal_cos']:.3f} (random {r['mean_principal_cos_random_subspace'][0]:.3f})  "
              f"score-rho={r['heldout_pair_score_spearman']:.3f}")


if __name__ == "__main__":
    main()
