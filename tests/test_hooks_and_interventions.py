"""Hook-level correctness on a tiny random Llama (CPU)."""
import pytest
import torch

from empathy_circuits.circuits.causal_mediation import run_cma
from empathy_circuits.data.contrastive_pairs import build_template_pairs
from empathy_circuits.extraction.activation_collector import collect_residuals
from empathy_circuits.interventions.ablation import HeadKnockout, MLPKnockout, SubspaceAblation, collect_head_means, collect_mlp_means
from empathy_circuits.interventions.generation import generate_text
from empathy_circuits.interventions.injection import SubspaceInjection
from empathy_circuits.interventions.patching import Patch, PatchContext
from empathy_circuits.metrics.logit_metrics import learn_token_sets, score_items
from empathy_circuits.metrics.semantic_consistency import completion_perplexity, text_perplexity
from empathy_circuits.models.hook_manager import LastTokenRecorder
from empathy_circuits.utils.linalg import orthonormalize, random_orthonormal

pytestmark = pytest.mark.slow


def _items(n=6):
    ps = build_template_pairs(n, seed=3)
    return [p.emp for p in ps], [p.neu for p in ps]


def test_recorder_matches_hf_hidden_states(tiny_lm):
    emp, _ = _items(3)
    inp = tiny_lm.encode(emp)
    with LastTokenRecorder(tiny_lm, resid=True) as rec:
        out = tiny_lm.model(**inp, output_hidden_states=True, use_cache=False)
    for i in range(tiny_lm.n_layers - 1):           # last HF hidden state is post-final-norm
        assert torch.allclose(rec.resid_d[i], out.hidden_states[i + 1][:, -1], atol=1e-5)


def test_full_resid_patch_at_last_layer_restores_logits(tiny_lm):
    emp, neu = _items(4)
    ie, inn = tiny_lm.encode(emp), tiny_lm.encode(neu)
    L = tiny_lm.n_layers - 1
    with LastTokenRecorder(tiny_lm, resid=True, layers=[L]) as rec:
        ye = tiny_lm.last_logits(ie)
    with PatchContext(tiny_lm, [Patch("resid", L, rec.resid_d[L])]):
        yp = tiny_lm.last_logits(inn)
    assert torch.allclose(ye, yp, atol=1e-4)


def test_patching_a_head_with_its_own_value_is_identity(tiny_lm):
    emp, _ = _items(3)
    inp = tiny_lm.encode(emp)
    with LastTokenRecorder(tiny_lm, resid=False, z=True, mlp=True) as rec:
        base = tiny_lm.last_logits(inp)
    with PatchContext(tiny_lm, [Patch("head", 1, rec.z_d[1][:, 2], head=2), Patch("mlp", 2, rec.mlp_d[2])]):
        patched = tiny_lm.last_logits(inp)
    assert torch.allclose(base, patched, atol=1e-5)


def test_ablation_removes_subspace_component(tiny_lm):
    emp, _ = _items(4)
    W = random_orthonormal(tiny_lm.d_model, 3, seed=0)
    with SubspaceAblation(tiny_lm, {1: W}), LastTokenRecorder(tiny_lm, resid=True, layers=[1]) as rec:
        tiny_lm.last_logits(tiny_lm.encode(emp))
    assert (rec.resid_d[1] @ orthonormalize(W)).abs().max() < 1e-4


def test_injection_adds_exact_vector(tiny_lm):
    emp, _ = _items(3)
    inp = tiny_lm.encode(emp)
    with LastTokenRecorder(tiny_lm, resid=True, layers=[0]) as r0:
        tiny_lm.last_logits(inp)
    w = torch.randn(tiny_lm.d_model)
    with SubspaceInjection(tiny_lm, {0: w}, alpha=2.0, scales={0: 3.0}), LastTokenRecorder(tiny_lm, resid=True, layers=[0]) as r1:
        tiny_lm.last_logits(inp)
    expected = 2.0 * 3.0 * w / w.norm()
    assert torch.allclose(r1.resid_d[0] - r0.resid_d[0], expected.expand(3, -1), atol=1e-4)


def test_knockouts_run_and_change_output(tiny_lm):
    emp, neu = _items(4)
    mz, mm = collect_head_means(tiny_lm, neu, 2), collect_mlp_means(tiny_lm, neu, 2)
    inp = tiny_lm.encode(emp)
    base = tiny_lm.last_logits(inp)
    with HeadKnockout(tiny_lm, [(0, 0), (1, 1)], mz):
        a = tiny_lm.last_logits(inp)
    with MLPKnockout(tiny_lm, [1], mm):
        b = tiny_lm.last_logits(inp)
    assert not torch.allclose(base, a) and not torch.allclose(base, b)


def test_hooks_are_removed_after_context(tiny_lm):
    emp, _ = _items(2)
    inp = tiny_lm.encode(emp)
    base = tiny_lm.last_logits(inp)
    with SubspaceAblation(tiny_lm, {0: random_orthonormal(tiny_lm.d_model, 2)}):
        pass
    assert torch.allclose(base, tiny_lm.last_logits(inp))


def test_generation_metrics_and_cma_shapes(tiny_lm):
    emp, neu = _items(6)
    assert len(generate_text(tiny_lm, emp, max_new_tokens=3, batch_size=2)) == 6
    ts = learn_token_sets(tiny_lm, emp, neu, top=5, batch_size=3)
    assert len(ts.empathic_ids) == 5 and not set(ts.empathic_ids) & set(ts.neutral_ids)
    assert score_items(tiny_lm, emp, ts, 3).shape == (6,)
    assert completion_perplexity(tiny_lm, emp[:2], ["ab cd", "ef"], 2) > 1
    assert text_perplexity(tiny_lm, neu[:2], 2) > 1
    res = run_cma(tiny_lm, emp[:4], neu[:4], ts, batch_size=2, progress=False)
    assert res.head_nie.shape == (4, 4) and res.mlp_nie.shape == (4,) and torch.isfinite(res.head_nie).all()
    acts = collect_residuals(tiny_lm, emp, 3, progress=False)
    assert acts.shape == (6, 4, 64)
