"""Full VLM empathy analysis in one command (subspace -> cross-modal transfer -> interventions -> head overlap).

Run:  python multimodal/vlm_empathy_analysis.py --model llava-1.5-7b --image_preset emoset_vs_coco [--skip_heads]
Public VLMs wired up (native HF classes, no remote code): llava-1.5-7b, llava-1.5-13b, instructblip-vicuna-7b, qwen2-vl-7b.
Image datasets: see docs/DATASETS.md and configs/multimodal_config.yaml (presets). `--image_preset synthetic` is a smoke test only.
The model is loaded once and re-used by every stage.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from empathy_circuits.circuits.attention_analysis import rank_heads  # noqa: E402
from empathy_circuits.circuits.causal_mediation import run_cma  # noqa: E402
from empathy_circuits.interventions.injection import residual_scales  # noqa: E402
from empathy_circuits.interventions.suite import markdown_table, run_intervention_suite, strip_suite  # noqa: E402
from empathy_circuits.metrics.empathy_score import build_scorer  # noqa: E402
from empathy_circuits.multimodal.cross_modal import cross_modal_report, head_overlap  # noqa: E402
from empathy_circuits.utils.common import save_json  # noqa: E402
from Empathy_Circuits.multimodal.vlm_exp1_subspace import build, summary_of  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    skip_heads = "--skip_heads" in argv
    argv = [a for a in argv if a != "--skip_heads"]
    args, cfg, lm, prep_t, prep_i = build(argv)
    out, k = prep_t.out_dir, cfg["extraction"]["k"]

    rep = cross_modal_report(prep_t.bank, prep_i.bank, prep_t.acts, prep_i.acts, k)
    save_json(rep, out / "cross_modal.json")
    save_json(summary_of(prep_t, cfg, args, "text"), out / "summary.json")
    save_json(summary_of(prep_i, cfg, args, "image"), out / "image_summary.json")

    n = cfg["interventions"]["n_eval_prompts"]
    pairs = prep_i.pairs_test[:n]
    emp, neu = [p.emp for p in pairs], [p.neu for p in pairs]
    scorer, scales = build_scorer(cfg), residual_scales(prep_i.acts["neu_train"])
    for name, bank in (("text_subspace", prep_t.bank), ("image_subspace", prep_i.bank)):
        res = run_intervention_suite(lm, bank, prep_t.layer, emp, neu, prep_i.token_sets, scorer, cfg, scales)
        (out / f"vlm_intervention_{name}.md").write_text(markdown_table(res), encoding="utf-8")
        save_json(strip_suite(res), out / f"vlm_intervention_{name}.json")
    if not skip_heads:
        c = cfg["cma"]
        pt, pi = prep_t.pairs_test[: c["n_pairs"]], prep_i.pairs_test[: c["n_pairs"]]
        ct = run_cma(lm, [p.emp for p in pt], [p.neu for p in pt], prep_t.token_sets, c["batch_size"], direction=c["direction"])
        ci = run_cma(lm, [p.emp for p in pi], [p.neu for p in pi], prep_i.token_sets, c["batch_size"], direction=c["direction"])
        ho = head_overlap(ct.head_nie, ci.head_nie, c["top_k_heads"])
        ho["top_text_heads"], ho["top_image_heads"] = rank_heads(ct.head_nie, 10), rank_heads(ci.head_nie, 10)
        save_json(ho, out / "head_overlap_text_vs_image.json")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
