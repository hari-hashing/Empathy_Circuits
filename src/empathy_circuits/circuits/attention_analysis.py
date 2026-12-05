"""Head-level analyses: ranking, OV-circuit alignment with the empathy subspace, attention to emotion words."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from ..models.model_loader import get_dense_weight
from ..utils.linalg import orthonormalize


def rank_heads(nie: torch.Tensor, top: int = 20) -> List[Tuple[int, int, float]]:
    L, H = nie.shape
    vals, idx = torch.topk(nie.flatten(), min(top, nie.numel()))
    return [(int(i) // H, int(i) % H, float(v)) for v, i in zip(vals, idx)]


def cumulative_effect_share(nie: torch.Tensor, top_n: Sequence[int]) -> Dict[int, float]:
    """Share of the summed positive NIE carried by the n highest heads (descriptive, not additive in general)."""
    v = torch.sort(nie.clamp(min=0).flatten(), descending=True).values
    tot = float(v.sum()) + 1e-12
    return {int(n): float(v[:n].sum() / tot) for n in top_n}


@torch.no_grad()
def ov_alignment(lm, basis: torch.Tensor, layers: Sequence[int] | None = None) -> torch.Tensor:
    """[L, H]: ||W_E^T W_OV^h||_F / ||W_OV^h||_F  with  W_OV^h = W_O[:, h] W_V[group(h)]  (GQA aware).

    Measures how much of what head h can write lies in the empathy subspace E (independent of the input).
    Computed without forming the d x d product: ||W_OV||_F^2 = tr((Wo^T Wo)(Wv Wv^T)).
    """
    E = orthonormalize(basis).to(lm.device)
    H, Hkv, dh = lm.n_heads, lm.n_kv_heads, lm.head_dim
    group = H // Hkv
    layers = range(lm.n_layers) if layers is None else layers
    out = torch.zeros(lm.n_layers, H)
    for l in layers:
        attn = lm.layers[l].self_attn
        Wo = get_dense_weight(attn.o_proj).to(lm.device)    # [d, H*dh]
        Wv = get_dense_weight(attn.v_proj).to(lm.device)    # [Hkv*dh, d]
        for h in range(H):
            g = h // group
            Wo_h = Wo[:, h * dh:(h + 1) * dh]
            Wv_g = Wv[g * dh:(g + 1) * dh]
            num = ((E.T @ Wo_h) @ Wv_g).norm()
            den2 = ((Wo_h.T @ Wo_h) * (Wv_g @ Wv_g.T)).sum()
            out[l, h] = float(num / (den2.clamp(min=1e-12).sqrt()))
    return out


EMOTION_WORDS = {"sad", "crying", "cry", "cried", "alone", "lonely", "scared", "afraid", "hopeless", "crushed", "ashamed",
                 "anxious", "heartbreaking", "heart", "breaking", "overwhelmed", "sadness", "died", "passed", "lost",
                 "failed", "angry", "terrified", "devastated", "excited", "happy", "joy", "worried"}


@torch.no_grad()
def attention_to_lexicon(lm, items: Sequence, heads: Sequence[Tuple[int, int]], lexicon=EMOTION_WORDS, batch_size: int = 8) -> Dict:
    """Mean fraction of the final token's attention mass that each head places on lexicon tokens.

    Requires eager attention (load with cfg attn_implementation: eager), otherwise HF returns no attention weights.
    """
    tok = lm.tokenizer
    mass = {h: 0.0 for h in heads}
    base_frac, n = 0.0, 0
    for s in range(0, len(items), batch_size):
        inputs = lm.encode(list(items[s:s + batch_size]))
        out = lm.model(**inputs, output_attentions=True, use_cache=False)
        if out.attentions is None or out.attentions[0] is None:
            raise RuntimeError("No attention weights returned; load the model with attn_implementation='eager'.")
        ids = inputs["input_ids"]
        mask = torch.zeros_like(ids, dtype=torch.float32)
        for b in range(ids.shape[0]):
            toks = tok.convert_ids_to_tokens(ids[b].tolist())
            for t, tk in enumerate(toks):
                w = tk.replace("▁", "").replace("Ġ", "").strip().lower()
                if w in lexicon:
                    mask[b, t] = 1.0
        for (l, h) in heads:
            a = out.attentions[l][:, h, -1, :].float()           # [B, T]
            mass[(l, h)] += float((a * mask.to(a.device)).sum())
        base_frac += float((mask.sum(1) / inputs["attention_mask"].sum(1).clamp(min=1).cpu()).sum())
        n += ids.shape[0]
    return {"head_mass": {f"L{l}H{h}": v / n for (l, h), v in mass.items()}, "chance_fraction": base_frac / n}
