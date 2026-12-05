"""Runs the experiment scripts end-to-end on the tiny random model (CPU, a few seconds). Numbers are meaningless; this checks plumbing."""
import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]


def _load(rel):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flags(tiny_dir, out):
    return ["--model", str(tiny_dir), "--device", "cpu", "--dtype", "float32", "--quantization", "none", "--n_pairs", "30",
            "--output_dir", str(out), "--tag", "t", "--no_bertscore", "--k", "2",
            "--set", "extraction.batch_size=4", "extraction.k_max=5", "interventions.n_eval_prompts=4",
            "interventions.max_new_tokens=4", "interventions.alpha_values=[1.0]", "interventions.n_random_controls=1",
            "interventions.gen_batch_size=2", "cma.n_pairs=4", "cma.batch_size=2", "cma.top_k_heads=3"]


def test_exp1_exp2_exp3(tiny_dir, tmp_path):
    flags = _flags(tiny_dir, tmp_path)
    _load("experiments/exp1_subspace_extraction.py").main(flags)
    run = next(tmp_path.glob("*/t"))
    summ = json.loads((run / "summary.json").read_text())
    assert 0 <= summ["layer"] < 4 and (run / "bank.pt").exists() and (run / "acts.pt").exists()
    _load("experiments/exp2_causal_intervention.py").main(flags)
    assert (run / "interventions.json").exists() and (run / "intervention_table.md").exists()
    _load("experiments/exp3_circuit_localization.py").main(flags)
    assert json.loads((run / "circuits.json").read_text())["top_heads"]


def test_exp4_exp5_on_two_runs(tiny_dir, tmp_path):
    for tag in ("a", "b"):
        f = _flags(tiny_dir, tmp_path / tag)
        f[f.index("--tag") + 1] = "t"
        _load("experiments/exp1_subspace_extraction.py").main(f)
    runs = [str(next((tmp_path / t).glob("*/t"))) for t in ("a", "b")]
    # same model twice under different dirs -> identical prompt sets, so universality must run (and be ~1 for identical models)
    _load("experiments/exp4_universality.py").main(["--runs", *runs, "--k", "2", "--p", "16", "--n_null", "5", "--output_dir", str(tmp_path / "u")])
    assert (tmp_path / "u" / "universality.json").exists()
