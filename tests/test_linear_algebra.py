import torch

from empathy_circuits.extraction.subspace_extractor import clarity, fit_bank, fit_layer, separability
from empathy_circuits.universality.cross_model import ModelRep, align_and_compare, transfer_direction
from empathy_circuits.universality.procrustes import orthogonal_procrustes, principal_cosines, random_subspace_baseline
from empathy_circuits.utils.linalg import orthonormalize


def _planted(n=200, d=32, scale=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(d, generator=g); u /= u.norm()
    neu = torch.randn(n, d, generator=g)
    emp = neu + scale * u + 0.1 * torch.randn(n, d, generator=g)
    return emp, neu, u


def test_fit_layer_recovers_planted_direction_with_positive_sign():
    emp, neu, u = _planted()
    W, S, total, _ = fit_layer(emp - neu, k_max=5)
    assert float(W[:, 0] @ u) > 0.95            # sign-oriented emp-ward
    assert torch.allclose(W.T @ W, torch.eye(5), atol=1e-4)
    assert S[0] > 5 * S[1] and 0 < (S ** 2).sum() / total <= 1.0 + 1e-6


def test_bank_explained_curve_and_clarity():
    emp, neu, _ = _planted()
    bank = fit_bank(emp[:, None, :].repeat(1, 2, 1), neu[:, None, :].repeat(1, 2, 1), k_max=6, device="cpu")
    curve = bank.explained_curve(0)
    assert all(b >= a for a, b in zip(curve, curve[1:]))
    assert 0 < clarity(bank.sigma[0], 5) <= 1


def test_separability_high_on_planted_direction():
    emp, neu, u = _planted()
    s = separability(emp, neu, u)
    assert s["auroc"] > 0.99 and s["dprime"] > 2


def test_procrustes_recovers_rotation():
    g = torch.Generator().manual_seed(1)
    Q = orthonormalize(torch.randn(16, 16, generator=g))
    A = torch.randn(100, 16, generator=g)
    R = orthogonal_procrustes(A, A @ Q)
    assert torch.allclose(R, Q, atol=1e-4)


def test_principal_cosines_and_random_baseline():
    E = orthonormalize(torch.randn(20, 3))
    assert torch.allclose(principal_cosines(E, E), torch.ones(3), atol=1e-4)
    mean, _ = random_subspace_baseline(64, 3, n=50)
    assert mean < 0.5


def test_cross_width_alignment_recovers_direction_and_beats_shuffled_null():
    g = torch.Generator().manual_seed(2)
    emp, neu, u = _planted(n=60, d=24, scale=4.0)
    Q = orthonormalize(torch.randn(24, 40, generator=g).T).T      # [24, 40] orthonormal columns -> widths differ (24 vs 40)
    wb = Q.T @ u
    mk = lambda X, w, name: ModelRep(name, 0, "h", X[0][:40], X[1][:40], X[0][40:], X[1][40:], w[:, None])
    a = mk((emp, neu), u, "a")
    b = mk((emp @ Q, neu @ Q), wb, "b")
    res = align_and_compare(a, b, p=24, n_null=20)
    assert res["cos_top1"] > 0.9 and res["cos_top1"] > res["cos_top1_shuffled_null"] + 0.2
    w_tr = transfer_direction(a, b, u, p=24)
    assert float(torch.dot(w_tr, wb) / (w_tr.norm() * wb.norm())) > 0.9


def test_cross_model_rejects_different_prompt_sets():
    emp, neu, u = _planted(n=20, d=8)
    mk = lambda h: ModelRep("m", 0, h, emp[:10], neu[:10], emp[10:], neu[10:], u[:, None])
    try:
        align_and_compare(mk("x"), mk("y"), p=4, n_null=2)
        assert False
    except ValueError:
        pass
