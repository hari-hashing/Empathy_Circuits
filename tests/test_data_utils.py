from empathy_circuits.cli import base_parser, build_cfg
from empathy_circuits.data.contrastive_pairs import (MULTILINGUAL, build_multilingual_pairs, build_template_pairs, load_pairs,
                                                     pairs_hash, save_pairs, split_pairs)
from empathy_circuits.metrics.empathy_score import LexiconEmpathyScorer
from empathy_circuits.scaling.scaling_laws import fit_log_law, paper_law
from empathy_circuits.utils.common import bootstrap_ci, parse_layers, pct_change


def test_template_pairs_are_unique_and_differ():
    pairs = build_template_pairs(100, seed=1)
    assert len({p.emp for p in pairs}) == 100
    assert all(p.emp != p.neu for p in pairs)


def test_neutral_kinds():
    assert all(p.neu_kind == "unrelated" for p in build_template_pairs(10, 0, "unrelated"))
    assert {p.neu_kind for p in build_template_pairs(20, 0, "mixed")} == {"affect_removed", "unrelated"}


def test_split_is_group_disjoint():
    pairs = build_template_pairs(200, seed=0)
    tr, te = split_pairs(pairs, 0.3, seed=0)
    assert {p.group for p in tr}.isdisjoint({p.group for p in te})
    assert len(tr) + len(te) == len(pairs)


def test_multilingual_sets():
    for lang in MULTILINGUAL:
        ps = build_multilingual_pairs(lang, 24, 0)
        assert len(ps) == 24 and all(p.emp != p.neu for p in ps)


def test_pairs_roundtrip_and_hash(tmp_path):
    pairs = build_template_pairs(10, 0)
    save_pairs(pairs, tmp_path / "p.jsonl")
    back = load_pairs(tmp_path / "p.jsonl")
    assert pairs_hash(back) == pairs_hash(pairs)


def test_parse_layers_matches_paper_mid_range():
    assert parse_layers("mid", 32) == list(range(11, 21))
    assert parse_layers("all", 4) == [0, 1, 2, 3]
    assert parse_layers("2-4", 8) == [2, 3, 4]


def test_lexicon_scorer_orders_text():
    s = LexiconEmpathyScorer()(["I'm so sorry to hear that, it sounds really hard.", "The capital of France is Paris."])
    assert s[0] > s[1] == 0


def test_scaling_fit_and_units():
    n = [1.1, 7, 13, 32, 70]
    c = 0.12 * __import__("numpy").log10(n) + 0.15
    f = fit_log_law(n, c)
    assert abs(f["a"] - 0.12) < 1e-6 and abs(f["b"] - 0.15) < 1e-6
    assert paper_law([70]).max() < 1.0          # N in billions keeps C <= 1
    assert paper_law([70e9]).max() > 1.0        # raw parameter counts would not


def test_cli_overrides():
    args = base_parser("x").parse_args(["--model", "m", "--k", "7", "--layer", "0.5", "--set", "interventions.alpha_values=[1,2]"])
    cfg = build_cfg(args)
    assert cfg["extraction"]["k"] == 7 and cfg["extraction"]["layer"] == 0.5 and cfg["interventions"]["alpha_values"] == [1, 2]


def test_stats_helpers():
    lo, hi = bootstrap_ci([1.0, 1.0, 1.0])
    assert lo == hi == 1.0
    assert pct_change(110, 100) == 10.0
