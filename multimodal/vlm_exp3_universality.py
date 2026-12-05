"""VLM Exp 3 - Universality for VLMs.

  models : cross-model comparison of the TEXT-pair empathy subspace across runs (VLMs and/or text LLMs, e.g. a VLM and its
           language backbone), using shared-prompt Procrustes in a common PCA space.
           python multimodal/vlm_exp3_universality.py models --runs results/llava-1.5-7b/default results/vicuna-7b/default \
               --acts_names text_acts.pt acts.pt --bank_names text_bank.pt bank.pt
  heads  : on ONE VLM, causal-mediation head maps for the text contrast and the image contrast and their overlap.
           python multimodal/vlm_exp3_universality.py heads --model llava-1.5-7b --image_preset emoset_vs_coco
All runs must use identical text-pair data flags (same --pairs_source/--n_pairs/--seed) so prompt sets match.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from empathy_circuits.circuits.attention_analysis import rank_heads  # noqa: E402
from empathy_circuits.circuits.causal_mediation import run_cma  # noqa: E402
from empathy_circuits.multimodal.cross_modal import head_overlap  # noqa: E402
from empathy_circuits.universality.cross_model import cross_model_matrix, load_rep  # noqa: E402
from empathy_circuits.utils.common import ensure_dir, load_config, save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_heatmap  # noqa: E402


def run_models(argv):
    base = load_config()["universality"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--acts_names", nargs="+", default=None)
    ap.add_argument("--bank_names", nargs="+", default=None)
    ap.add_argument("--summary_names", nargs="+", default=None)
    ap.add_argument("--k", type=int, default=base["k"])
    ap.add_argument("--p", type=int, default=base["p"])
    ap.add_argument("--output_dir", default="results/vlm_universality")
    a = ap.parse_args(argv)
    n = len(a.runs)
    acts = a.acts_names or ["text_acts.pt"] * n
    banks = a.bank_names or ["text_bank.pt"] * n
    sums = a.summary_names or ["summary.json"] * n
    reps = [load_rep(r, a.k, acts[i], banks[i], sums[i]) for i, r in enumerate(a.runs)]
    res = cross_model_matrix(reps, a.p, base["n_null"])
    out = ensure_dir(a.output_dir)
    save_json(res, out / "vlm_universality.json")
    plot_heatmap(res["matrix_mean_principal_cos"], out / "vlm_universality.png", title="Mean principal cosine after Procrustes",
                 xticks=res["names"], yticks=res["names"], annotate=True, vmin=0, vmax=1)
    for key, r in res["pairs"].items():
        print(f"{key}: top1={r['cos_top1']:.3f} (null {r['cos_top1_shuffled_null']:.3f}) mean-pc={r['mean_principal_cos']:.3f}")


def run_heads(argv):
    from Empathy_Circuits.multimodal.vlm_exp1_subspace import build
    args, cfg, lm, prep_t, prep_i = build(argv)
    c = cfg["cma"]
    pt, pi = prep_t.pairs_test[: c["n_pairs"]], prep_i.pairs_test[: c["n_pairs"]]
    cma_t = run_cma(lm, [p.emp for p in pt], [p.neu for p in pt], prep_t.token_sets, c["batch_size"], direction=c["direction"])
    cma_i = run_cma(lm, [p.emp for p in pi], [p.neu for p in pi], prep_i.token_sets, c["batch_size"], direction=c["direction"])
    cma_t.save(prep_t.out_dir / "text_cma.pt")
    cma_i.save(prep_t.out_dir / "image_cma.pt")
    res = head_overlap(cma_t.head_nie, cma_i.head_nie, c["top_k_heads"])
    res["top_text_heads"] = rank_heads(cma_t.head_nie, 10)
    res["top_image_heads"] = rank_heads(cma_i.head_nie, 10)
    save_json(res, prep_t.out_dir / "head_overlap_text_vs_image.json")
    print(res)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("models", "heads"):
        raise SystemExit(__doc__)
    (run_models if argv[0] == "models" else run_heads)(argv[1:])


if __name__ == "__main__":
    main()
