"""VLM Exp 1 - Empathy subspace in a vision-language model, from TEXT contrasts and from IMAGE contrasts, and how they relate.

  text pairs : empathic vs neutral user text, no image (same recipe as the LLM experiments)
  image pairs: IDENTICAL neutral text, distress image vs control image (the image is the only difference)
Reports per layer: text/image subspace overlap vs random, text-direction -> image AUROC (cross-modal transfer),
image-direction -> text AUROC, and energy of image difference vectors inside the text subspace (chance = k/d).
Run:  python multimodal/vlm_exp1_subspace.py --model llava-1.5-7b --image_preset emoset_vs_coco
Outputs in results/<model>/<tag>/: text_*.pt, image_*.pt, summary.json (text), image_summary.json, cross_modal.json, figures/
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from empathy_circuits.cli import add_vlm_args, base_parser, build_cfg  # noqa: E402
from empathy_circuits.extraction.subspace_extractor import clarity, separability  # noqa: E402
from empathy_circuits.models.model_loader import load_lm_from_cfg  # noqa: E402
from empathy_circuits.multimodal.cross_modal import cross_modal_report  # noqa: E402
from empathy_circuits.multimodal.pairs import image_pairs_from_preset  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.utils.common import ensure_dir, save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_lines  # noqa: E402

DEFAULT_CFG = str(ROOT / "configs" / "multimodal_config.yaml")


def build(argv=None, lm=None):
    p = add_vlm_args(base_parser(__doc__, DEFAULT_CFG))
    args = p.parse_args(argv)
    cfg = build_cfg(args)
    lm = lm or load_lm_from_cfg(cfg, args.model)
    prep_t = prepare(cfg, args.model, lm=lm, prefix="text_")
    n_img = args.n_image_pairs or cfg["data"]["n_pairs"]
    ipairs = image_pairs_from_preset(args.image_preset, n_img, cfg["seed"], cfg)
    prep_i = prepare(cfg, args.model, lm=lm, pairs=ipairs, prefix="image_")
    return args, cfg, lm, prep_t, prep_i


def summary_of(prep, cfg, args, kind):
    a, l, k = prep.acts, prep.layer, cfg["extraction"]["k"]
    return {"model": args.model, "kind": kind, "layer": l, "k": k, "n_layers": prep.lm.n_layers, "d_model": prep.lm.d_model,
            "params_b": prep.lm.params_b, "pairs_hash": prep.pairs_hash, "n_train_pairs": len(prep.pairs_train),
            "n_test_pairs": len(prep.pairs_test), "explained_train": {str(x): prep.bank.explained(l, x) for x in (1, 5, 10) if x <= prep.bank.bases.shape[2]},
            "clarity_top10": clarity(prep.bank.sigma[l], cfg["scaling"]["top"]),
            "heldout_separability": separability(a["emp_test"][:, l], a["neu_test"][:, l], prep.bank.basis(l, 1)[:, 0]),
            "learned_token_sets": {"empathic": prep.token_sets.empathic_tokens[:12], "neutral": prep.token_sets.neutral_tokens[:12]}}


def main(argv=None):
    args, cfg, lm, prep_t, prep_i = build(argv)
    k = cfg["extraction"]["k"]
    rep = cross_modal_report(prep_t.bank, prep_i.bank, prep_t.acts, prep_i.acts, k)
    out = prep_t.out_dir
    save_json(rep, out / "cross_modal.json")
    save_json(summary_of(prep_t, cfg, args, "text"), out / "summary.json")
    save_json(summary_of(prep_i, cfg, args, "image"), out / "image_summary.json")
    figs = ensure_dir(out / "figures")
    xs = rep["layers"]
    plot_lines(xs, {"text dir on image pairs": rep["text_dir_on_image_auroc"], "image dir on image pairs": rep["image_dir_on_image_auroc"],
                    "image dir on text pairs": rep["image_dir_on_text_auroc"], "text dir on text pairs": rep["text_dir_on_text_auroc"]},
               figs / "cross_modal_auroc.png", "layer", "held-out AUROC")
    plot_lines(xs, {"text/image subspace overlap": rep["overlap_mean_cos"], "random-subspace expectation": rep["overlap_random_mean"]},
               figs / "subspace_overlap.png", "layer", "mean principal cosine")
    l = prep_t.layer
    i = rep["layers"].index(l)
    print(f"layer {l}: overlap={rep['overlap_mean_cos'][i]:.3f} (random {rep['overlap_random_mean'][i]:.3f}); "
          f"text-dir->image AUROC={rep['text_dir_on_image_auroc'][i]:.3f}; image-dir->text AUROC={rep['image_dir_on_text_auroc'][i]:.3f}")


if __name__ == "__main__":
    main()
