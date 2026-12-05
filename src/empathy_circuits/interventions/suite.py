"""Ablation + injection suite with random-subspace / random-direction controls (shared by exp2 and several ablations)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

from ..utils.common import pct_change
from ..utils.linalg import random_orthonormal
from .ablation import SubspaceAblation
from .evaluate import evaluate_condition
from .injection import SubspaceInjection


def bases_for(bank, layer: int, layers: Sequence[int], mode: str, k: int) -> Dict[int, torch.Tensor]:
    if mode == "shared":
        W = bank.basis(layer, k)
        return {l: W for l in layers}
    return {l: bank.basis(l, k) for l in layers}


def dirs_for(bank, layer: int, layers: Sequence[int], mode: str) -> Dict[int, torch.Tensor]:
    if mode == "shared":
        w = bank.basis(layer, 1)[:, 0]
        return {l: w for l in layers}
    return {l: bank.basis(l, 1)[:, 0] for l in layers}


def random_bases(d: int, k: int, layers: Sequence[int], seed: int) -> Dict[int, torch.Tensor]:
    W = random_orthonormal(d, k, seed)
    return {l: W for l in layers}


def add_deltas(res: Dict, base: Dict) -> Dict:
    res["d_empathy_pct"] = pct_change(res["empathy_score"], base["empathy_score"])
    res["d_logit_y"] = res["logit_y"] - base["logit_y"]
    return res


def run_intervention_suite(lm, bank, layer: int, emp_items: Sequence, neu_items: Sequence, token_sets, scorer, cfg: dict,
                           scales: Dict[int, float], ref_texts: Optional[Sequence[str]] = None, k: Optional[int] = None,
                           alphas: Optional[Sequence[float]] = None) -> Dict:
    """Ablation is applied to empathic prompts (should LOWER empathy); injection to neutral prompts (should RAISE it).
    Every effect is paired with a random-subspace / random-direction control of the same size and strength."""
    iv, ex = cfg["interventions"], cfg["extraction"]
    k = k or ex["k"]
    alphas = alphas if alphas is not None else iv["alpha_values"]
    from ..utils.common import parse_layers
    ab_layers = parse_layers(iv["ablate_layers"], lm.n_layers)
    in_layers = parse_layers(iv["inject_layers"], lm.n_layers)
    kw = dict(max_new_tokens=iv["max_new_tokens"], batch_size=iv["gen_batch_size"], ref_texts=ref_texts,
              use_bertscore=cfg["metrics"]["bertscore"], bertscore_model=cfg["metrics"]["bertscore_model"])
    pos = iv["positions"]
    out: Dict = {"layer": layer, "k": k, "ablate_layers": ab_layers, "inject_layers": in_layers, "alpha_mode": iv["alpha_mode"]}

    base_e = evaluate_condition(lm, emp_items, None, scorer, token_sets, **kw)
    out["baseline_emp"] = base_e
    ab = SubspaceAblation(lm, bases_for(bank, layer, ab_layers, iv["basis_mode"], k), pos)
    out["ablate"] = add_deltas(evaluate_condition(lm, emp_items, ab, scorer, token_sets, baseline_texts=base_e["texts"], **kw), base_e)
    out["ablate_random"] = []
    for s in range(iv["n_random_controls"]):
        rb = SubspaceAblation(lm, random_bases(lm.d_model, k, ab_layers, 1000 + s), pos)
        out["ablate_random"].append(add_deltas(evaluate_condition(lm, emp_items, rb, scorer, token_sets, baseline_texts=base_e["texts"], **kw), base_e))

    base_n = evaluate_condition(lm, neu_items, None, scorer, token_sets, **kw)
    out["baseline_neu"] = base_n
    dirs = dirs_for(bank, layer, in_layers, iv["basis_mode"])
    sc = scales if iv["alpha_mode"] == "relative" else {l: 1.0 for l in in_layers}
    out["inject"], out["inject_random"] = {}, {}
    for a in alphas:
        inj = SubspaceInjection(lm, dirs, a, sc, pos)
        out["inject"][str(a)] = add_deltas(evaluate_condition(lm, neu_items, inj, scorer, token_sets, baseline_texts=base_n["texts"], **kw), base_n)
        rd = {l: random_orthonormal(lm.d_model, 1, 2000 + int(l))[:, 0] for l in in_layers} if iv["basis_mode"] == "per_layer" \
            else {l: random_orthonormal(lm.d_model, 1, 2000)[:, 0] for l in in_layers}
        rinj = SubspaceInjection(lm, rd, a, sc, pos)
        out["inject_random"][str(a)] = add_deltas(evaluate_condition(lm, neu_items, rinj, scorer, token_sets, baseline_texts=base_n["texts"], **kw), base_n)
    return out


def markdown_table(res: Dict) -> str:
    rows = ["| Condition | Empathy score | Δ% vs baseline | Logit-Y | BERTScore | gen PPL | ref PPL |", "|---|---|---|---|---|---|---|"]

    def row(name, r, base=None):
        d = f"{r.get('d_empathy_pct', 0.0):+.1f}%" if base is not None else "—"
        return (f"| {name} | {r['empathy_score']:.3f} | {d} | {r['logit_y']:.3f} | {r['bertscore_f1']:.3f} | "
                f"{r['gen_ppl']:.2f} | {r['ref_ppl']:.2f} |")
    rows.append(row("Baseline (empathic prompts)", res["baseline_emp"]))
    rows.append(row(f"Ablate empathy subspace (k={res['k']})", res["ablate"], 1))
    for i, r in enumerate(res["ablate_random"]):
        rows.append(row(f"  control: random subspace #{i}", r, 1))
    rows.append(row("Baseline (neutral prompts)", res["baseline_neu"]))
    for a, r in res["inject"].items():
        rows.append(row(f"Inject empathy vector (alpha={a})", r, 1))
        rows.append(row(f"  control: random direction (alpha={a})", res["inject_random"][a], 1))
    return "\n".join(rows)


def strip_suite(res: Dict) -> Dict:
    """JSON-friendly copy of a suite result (generated texts removed)."""
    from .evaluate import strip_texts

    out = {}
    for k, v in res.items():
        if k == "ablate_random":
            out[k] = [strip_texts(x) for x in v]
        elif k in ("inject", "inject_random"):
            out[k] = {a: strip_texts(r) for a, r in v.items()}
        elif isinstance(v, dict) and "texts" in v:
            out[k] = strip_texts(v)
        else:
            out[k] = v
    return out
