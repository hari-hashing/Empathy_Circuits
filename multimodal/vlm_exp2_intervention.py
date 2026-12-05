"""VLM Exp 2 - Causal test on image prompts: does the TEXT-derived empathy subspace control image-driven empathy?

On held-out image prompts (identical neutral text; distress vs control image):
  * ablate the text-derived subspace E_T and the image-derived subspace E_I from distress-image prompts (should lower empathy),
  * inject the text-derived / image-derived direction into control-image prompts (should raise it),
  each against random-subspace / random-direction controls. Both banks are applied at the text-selected layer.
Run:  python multimodal/vlm_exp2_intervention.py --model llava-1.5-7b --image_preset emoset_vs_coco
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from empathy_circuits.interventions.injection import residual_scales  # noqa: E402
from empathy_circuits.interventions.suite import markdown_table, run_intervention_suite, strip_suite  # noqa: E402
from empathy_circuits.metrics.empathy_score import build_scorer  # noqa: E402
from empathy_circuits.utils.common import save_json  # noqa: E402
from Empathy_Circuits.multimodal.vlm_exp1_subspace import build  # noqa: E402


def main(argv=None):
    args, cfg, lm, prep_t, prep_i = build(argv)
    n = cfg["interventions"]["n_eval_prompts"]
    pairs = prep_i.pairs_test[:n]
    emp, neu = [p.emp for p in pairs], [p.neu for p in pairs]
    scorer = build_scorer(cfg)
    scales = residual_scales(prep_i.acts["neu_train"])
    layer = prep_t.layer
    results = {}
    for name, bank in (("text_subspace", prep_t.bank), ("image_subspace", prep_i.bank)):
        res = run_intervention_suite(lm, bank, layer, emp, neu, prep_i.token_sets, scorer, cfg, scales)
        results[name] = strip_suite(res)
        (prep_t.out_dir / f"vlm_intervention_{name}.md").write_text(markdown_table(res), encoding="utf-8")
        print(f"== {name} ==\n{markdown_table(res)}\n")
    save_json({"layer": layer, "scorer": scorer.name, "results": results}, prep_t.out_dir / "vlm_interventions.json")


if __name__ == "__main__":
    main()
