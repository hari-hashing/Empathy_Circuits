"""Ablation 6 - Dataset / language bias of the empathy subspace (paper Limitations: "Western empathy").

Builds a subspace from each data source (English templates with two neutral controls, small Spanish / Hindi / Chinese
template sets, optionally EmpatheticDialogues-vs-GoEmotions), then measures (i) principal-angle overlap between the
subspaces and (ii) cross-source transfer: AUROC of source-i's direction on source-j's held-out pairs.
Language is NOT culture: this probes linguistic and data-construction sensitivity only. Use a multilingual model
(e.g. qwen-32b) for es/hi/zh.  Run:  python ablations/ablation_6_dataset_bias/run.py --model qwen-32b
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import numpy as np  # noqa: E402

from empathy_circuits.cli import base_parser, build_cfg  # noqa: E402
from empathy_circuits.data.contrastive_pairs import (build_ed_goemotions_pairs, build_multilingual_pairs, build_template_pairs)  # noqa: E402
from empathy_circuits.extraction.subspace_extractor import separability  # noqa: E402
from empathy_circuits.models.model_loader import load_lm_from_cfg  # noqa: E402
from empathy_circuits.multimodal.cross_modal import subspace_overlap  # noqa: E402
from empathy_circuits.pipeline import prepare  # noqa: E402
from empathy_circuits.utils.common import ensure_dir, save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_heatmap  # noqa: E402


def make_pairs(name, n, n_ml, seed):
    if name == "template_en":
        return build_template_pairs(n, seed, "affect_removed")
    if name == "template_en_unrelated":
        return build_template_pairs(n, seed, "unrelated")
    if name.startswith("template_"):
        return build_multilingual_pairs(name.split("_")[1], n_ml, seed)
    if name == "ed_goemotions":
        return build_ed_goemotions_pairs(n, seed)
    raise ValueError(name)


def main(argv=None):
    args = base_parser(__doc__, str(HERE / "config.yaml")).parse_args(argv)
    cfg = build_cfg(args)
    lm = load_lm_from_cfg(cfg, args.model)
    k, ab = cfg["extraction"]["k"], cfg["ablation"]
    preps, skipped = {}, {}
    for name in ab["sources"]:
        try:
            pairs = make_pairs(name, cfg["data"]["n_pairs"], ab["n_pairs_multilingual"], cfg["seed"])
            if len(pairs) < 6:
                raise ValueError("too few pairs")
            preps[name] = prepare(cfg, args.model, lm=lm, pairs=pairs, prefix=f"{name}_")
        except Exception as e:  # noqa: BLE001  (e.g. datasets unavailable offline)
            skipped[name] = str(e)
            print(f"skipping {name}: {e}")
    names = list(preps)
    if not names:
        raise SystemExit("no source could be built")
    layer = preps[names[0]].layer          # one common layer so subspaces live in comparable coordinates
    n = len(names)
    overlap, transfer = np.zeros((n, n)), np.zeros((n, n))
    for i, a in enumerate(names):
        wi = preps[a].bank.basis(layer, 1)[:, 0]
        for j, b in enumerate(names):
            overlap[i, j] = subspace_overlap(preps[a].bank.basis(layer, k), preps[b].bank.basis(layer, k))["mean"]
            transfer[i, j] = separability(preps[b].acts["emp_test"][:, layer], preps[b].acts["neu_test"][:, layer], wi)["auroc"]
    out = ensure_dir(preps[names[0]].out_dir / "ablation_6_dataset_bias")
    save_json({"sources": names, "skipped": skipped, "layer": layer, "k": k, "subspace_overlap_mean_cos": overlap.tolist(),
               "transfer_auroc_row_direction_on_column_data": transfer.tolist(),
               "n_test_pairs": {s: len(preps[s].pairs_test) for s in names}}, out / "results.json")
    plot_heatmap(overlap, out / "overlap.png", title="Subspace overlap (mean principal cosine)", xticks=names, yticks=names, annotate=True, vmin=0, vmax=1)
    plot_heatmap(transfer, out / "transfer_auroc.png", title="Direction of row, evaluated on column's held-out pairs (AUROC)",
                 xticks=names, yticks=names, annotate=True, vmin=0.4, vmax=1)
    print("overlap:\n", np.round(overlap, 2), "\ntransfer AUROC:\n", np.round(transfer, 2))


if __name__ == "__main__":
    main()
