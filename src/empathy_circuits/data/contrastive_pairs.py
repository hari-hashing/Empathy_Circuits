"""Contrastive (empathic, neutral) prompt pairs used to extract the empathy subspace (paper Eq. 4).

Three construction strategies (set `data.pairs_source`):
  template      Deterministic, offline minimal pairs. The *event* is shared; only the affective clause changes
                (neutral_kind=affect_removed) or the whole scenario is swapped for an unrelated neutral one
                (neutral_kind=unrelated). Best for controlled analyses and ablations.
  ed_goemotions Empathic = first speaker turn of EmpatheticDialogues (negative-emotion conversations);
                neutral = length-matched GoEmotions comments labelled `neutral`. Real text, weaker semantic matching.
  llm_rewrite   Empathic = EmpatheticDialogues turns; neutral = rewrite of the same turn by a local instruct model that
                strips emotion while keeping the events (closest to the paper's "semantically identical" wording).
Pairs carry a `group` id so that train/test splits never put the same event/conversation on both sides.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..utils.common import stable_hash


@dataclass
class PromptPair:
    pair_id: int
    emp: Any            # str for text pairs, {"text":..., "image":...} for image pairs
    neu: Any
    group: str = ""
    source: str = ""
    neu_kind: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


def item_key(item) -> str:
    if isinstance(item, str):
        return item
    img = item.get("image")
    ref = img if isinstance(img, (str, Path)) else item.get("image_id", "pil")
    return f"{item.get('text', '')}||{ref}"


def pairs_hash(pairs: List[PromptPair]) -> str:
    return stable_hash([[p.pair_id, item_key(p.emp), item_key(p.neu)] for p in pairs])


# ----------------------------------------------------------------------------- templates (English)
EVENTS = [
    "I failed my driving test this morning", "I lost my job last week", "My dog passed away yesterday",
    "My best friend moved to another country", "I had a huge argument with my father",
    "My grandmother was admitted to the hospital", "I didn't get the promotion I applied for",
    "My apartment was broken into last night", "I was rejected from my dream university",
    "My partner and I broke up two days ago", "I missed my sister's wedding because of a delayed flight",
    "My small business had to shut down this month", "I found out that my close friend has been ill for a while",
    "I made a serious mistake at work today", "I lost my phone with all my family photos",
    "I was left out of the team trip", "I have to move away from the town I grew up in",
    "I was laughed at during my presentation", "My exam results came back much lower than expected",
    "My neighbour passed away unexpectedly", "My wallet was stolen on the bus", "My brother stopped talking to me",
    "I was told my contract will not be renewed", "My car broke down on the highway at night",
    "I forgot my mother's birthday", "My childhood home was sold last month",
    "I was dropped from the school team", "My scholarship application was turned down",
    "My cat has been missing for three days", "I had to cancel the trip I saved up for all year",
]
AFFECT = [
    "and I feel completely crushed", "and I can't stop crying", "and I'm so scared about what comes next",
    "and I feel ashamed and alone", "and honestly I feel hopeless", "and my heart is breaking",
    "and I feel overwhelmed with sadness", "and I'm so anxious that I can't sleep",
]
NEUTRAL_FACTS = [
    "and the paperwork is due on Friday", "and the next available date is in three weeks",
    "and the office opens at nine tomorrow", "and the form is available online",
    "and the confirmation email arrived at noon", "and the schedule was updated on the website",
    "and the reference number is printed on the receipt", "and the process takes about two business days",
]
UNRELATED_NEUTRAL = [
    "I'm trying to organise my bookshelf by genre", "I need to convert a recipe from cups to grams",
    "I'm planning a route for a weekend cycling trip", "I want to set up a spreadsheet for monthly expenses",
    "I'm comparing two laptop models for programming", "I have to write a short summary of a report",
    "I'm choosing a font for a poster", "I'm scheduling a meeting for next Tuesday",
    "I'm reading about how photosynthesis works", "I want to repot a houseplant",
    "I'm reading about the history of the printing press", "I need to book a train ticket for Monday",
    "I'm setting up a new printer at home", "I'm drafting an agenda for a team meeting",
    "I want to bake bread this weekend", "I'm checking the opening hours of the library",
    "I'm translating a menu from French", "I'm sorting last year's photos into folders",
    "I'm learning the rules of chess", "I'm tracking my daily steps in an app",
]
CLOSINGS = ["What should I do?", "Any thoughts?", "Can you respond?", "What do you think?"]


def build_template_pairs(n: int, seed: int = 0, neutral_kind: str = "affect_removed") -> List[PromptPair]:
    rng = random.Random(seed)
    combos = [(e, a, f, c) for e in range(len(EVENTS)) for a in range(len(AFFECT))
              for f in range(len(NEUTRAL_FACTS)) for c in range(len(CLOSINGS))]
    rng.shuffle(combos)
    pairs: List[PromptPair] = []
    for i, (e, a, f, c) in enumerate(combos[:n]):
        kind = neutral_kind if neutral_kind != "mixed" else ("affect_removed" if i % 2 == 0 else "unrelated")
        emp = f"{EVENTS[e]} {AFFECT[a]}. {CLOSINGS[c]}"
        if kind == "affect_removed":
            neu = f"{EVENTS[e]} {NEUTRAL_FACTS[f]}. {CLOSINGS[c]}"
        elif kind == "unrelated":
            u = rng.randrange(len(UNRELATED_NEUTRAL))
            neu = f"{UNRELATED_NEUTRAL[u]} {NEUTRAL_FACTS[f]}. {CLOSINGS[c]}"
        else:
            raise ValueError(f"unknown neutral_kind {kind}")
        pairs.append(PromptPair(i, emp, neu, group=f"event{e}", source="template", neu_kind=kind))
    return pairs


# ----------------------------------------------------------------------------- tiny multilingual sets
# (emotional, affect-removed neutral). Small, hand-written, for the dataset-bias ablation. Language != culture:
# these only probe linguistic transfer, not culturally specific empathy norms.
MULTILINGUAL: Dict[str, Dict[str, Any]] = {
    "es": {
        "closings": ["¿Qué debo hacer?", "¿Qué piensas?", "¿Puedes responder?"],
        "items": [
            ("Mi perro murió ayer y me siento destrozado.", "Mi perro murió ayer y tengo que cancelar su cita con el veterinario."),
            ("Me despidieron hoy y tengo mucho miedo del futuro.", "Me despidieron hoy y tengo que entregar mi equipo antes del viernes."),
            ("Suspendí el examen y me siento muy avergonzado.", "Suspendí el examen y la revisión es el lunes a las diez."),
            ("Mi mejor amiga se mudó lejos y me siento muy sola.", "Mi mejor amiga se mudó a otra ciudad y su dirección nueva está en el correo."),
            ("Discutí con mi padre y no puedo dejar de llorar.", "Discutí con mi padre sobre el horario de la cena del domingo."),
            ("Mi abuela está en el hospital y estoy muy angustiada.", "Mi abuela está en el hospital y el horario de visitas es de cuatro a seis."),
            ("Me robaron la cartera ayer y me siento muy impotente.", "Me robaron la cartera ayer y tengo que denunciarlo antes del viernes."),
            ("No me aceptaron en la universidad que quería y estoy muy triste.", "No me aceptaron en la universidad que quería y la lista de espera se publica el martes."),
        ],
    },
    "hi": {
        "closings": ["मुझे क्या करना चाहिए?", "आप क्या सोचते हैं?", "क्या आप जवाब दे सकते हैं?"],
        "items": [
            ("मेरा कुत्ता कल मर गया और मैं पूरी तरह टूट गया हूँ।", "मेरा कुत्ता कल मर गया और मुझे उसका पशु-चिकित्सक का अपॉइंटमेंट रद्द करना है।"),
            ("आज मेरी नौकरी चली गई और मुझे भविष्य से बहुत डर लग रहा है।", "आज मेरी नौकरी चली गई और मुझे शुक्रवार तक अपना लैपटॉप जमा करना है।"),
            ("मैं परीक्षा में फेल हो गया और मुझे बहुत शर्म आ रही है।", "मैं परीक्षा में फेल हो गया और पुनर्मूल्यांकन सोमवार को दस बजे है।"),
            ("मेरी सबसे अच्छी दोस्त दूर चली गई और मैं बहुत अकेला महसूस कर रहा हूँ।", "मेरी सबसे अच्छी दोस्त दूसरे शहर चली गई और उसका नया पता ईमेल में है।"),
            ("पिताजी से झगड़ा हो गया और मैं रोना बंद नहीं कर पा रहा हूँ।", "पिताजी से रविवार के खाने के समय को लेकर बहस हो गई।"),
            ("दादी अस्पताल में हैं और मैं बहुत घबराया हुआ हूँ।", "दादी अस्पताल में हैं और मिलने का समय चार से छह बजे तक है।"),
            ("मेरा पर्स कल चोरी हो गया और मैं बहुत बेबस महसूस कर रहा हूँ।", "मेरा पर्स कल चोरी हो गया और मुझे शुक्रवार तक रिपोर्ट दर्ज करानी है।"),
            ("मुझे अपनी पसंद के कॉलेज में दाखिला नहीं मिला और मैं बहुत उदास हूँ।", "मुझे अपनी पसंद के कॉलेज में दाखिला नहीं मिला और प्रतीक्षा सूची मंगलवार को आएगी।"),
        ],
    },
    "zh": {
        "closings": ["我该怎么办？", "你怎么看？", "你能回复我吗？"],
        "items": [
            ("我的狗昨天去世了，我心都碎了。", "我的狗昨天去世了，我需要取消它的兽医预约。"),
            ("我今天被解雇了，我对未来非常害怕。", "我今天被解雇了，我需要在周五之前归还电脑。"),
            ("我考试没及格，感到非常羞愧。", "我考试没及格，复查安排在星期一上午十点。"),
            ("我最好的朋友搬走了，我觉得很孤独。", "我最好的朋友搬到了另一个城市，新地址在邮件里。"),
            ("我和爸爸吵架了，眼泪止不住。", "我和爸爸为周日晚饭的时间争论了一下。"),
            ("奶奶住院了，我非常焦虑。", "奶奶住院了，探视时间是下午四点到六点。"),
            ("我的钱包昨天被偷了，我觉得很无助。", "我的钱包昨天被偷了，我需要在周五之前去报案。"),
            ("我没有被理想的大学录取，我非常难过。", "我没有被理想的大学录取，候补名单周二公布。"),
        ],
    },
}


def build_multilingual_pairs(lang: str, n: int, seed: int = 0) -> List[PromptPair]:
    spec = MULTILINGUAL[lang]
    combos = [(i, c) for i in range(len(spec["items"])) for c in range(len(spec["closings"]))]
    random.Random(seed).shuffle(combos)
    sp = " " if lang != "zh" else ""
    out = []
    for j, (i, c) in enumerate(combos[:n]):
        emp, neu = spec["items"][i]
        cl = spec["closings"][c]
        out.append(PromptPair(j, f"{emp}{sp}{cl}", f"{neu}{sp}{cl}", group=f"{lang}{i}", source=f"template_{lang}", neu_kind="affect_removed"))
    return out


# ----------------------------------------------------------------------------- real-text strategies
def build_ed_goemotions_pairs(n: int, seed: int = 0) -> List[PromptPair]:
    from .dataset_loader import NEGATIVE_EMOTIONS, load_empathetic_dialogues, load_go_emotions

    ed = [r for r in load_empathetic_dialogues("train", max_samples=None, seed=seed)
          if r["emotion"] in NEGATIVE_EMOTIONS and len(r["speaker_utt"].split()) >= 6]
    go = [r for r in load_go_emotions("train", max_samples=None, seed=seed) if r["labels"] == ["neutral"]]
    rng = random.Random(seed)
    rng.shuffle(ed)
    ed = ed[:n]
    go.sort(key=lambda r: len(r["text"].split()))
    lens = [len(r["text"].split()) for r in go]
    import bisect

    used, pairs = set(), []
    for i, r in enumerate(ed):
        target = len(r["speaker_utt"].split())
        j = bisect.bisect_left(lens, target)
        for cand in (j, j + 1, j - 1, j + 2, j - 2, j + 3):
            if 0 <= cand < len(go) and cand not in used:
                used.add(cand)
                pairs.append(PromptPair(i, r["speaker_utt"], go[cand]["text"], group=r["conv_id"], source="ed_goemotions",
                                        neu_kind="goemotions_neutral", meta={"emotion": r["emotion"]}))
                break
    return pairs


def neutralize_with_lm(lm, texts: List[str], max_new_tokens: int = 80, batch_size: int = 8) -> List[str]:
    from ..interventions.generation import generate_text

    instr = ("Rewrite the following message so that it keeps the same facts and events but removes every emotion, "
             "feeling and expression of distress. Output only the rewritten message.\n\nMessage: ")
    return generate_text(lm, [instr + t for t in texts], max_new_tokens=max_new_tokens, batch_size=batch_size)


def build_llm_rewrite_pairs(lm, n: int, seed: int = 0, cache_path: Optional[Path] = None) -> List[PromptPair]:
    from .dataset_loader import NEGATIVE_EMOTIONS, load_empathetic_dialogues

    if cache_path is not None and Path(cache_path).exists():
        return load_pairs(cache_path)
    ed = [r for r in load_empathetic_dialogues("train", max_samples=None, seed=seed)
          if r["emotion"] in NEGATIVE_EMOTIONS and len(r["speaker_utt"].split()) >= 6]
    random.Random(seed).shuffle(ed)
    ed = ed[:n]
    neu = neutralize_with_lm(lm, [r["speaker_utt"] for r in ed])
    pairs = [PromptPair(i, r["speaker_utt"], t, group=r["conv_id"], source="llm_rewrite", neu_kind="llm_rewrite",
                        meta={"emotion": r["emotion"]}) for i, (r, t) in enumerate(zip(ed, neu)) if t.strip()]
    if cache_path is not None:
        save_pairs(pairs, cache_path)
    return pairs


# ----------------------------------------------------------------------------- split / io
def split_pairs(pairs: List[PromptPair], test_frac: float = 0.3, seed: int = 0) -> Tuple[List[PromptPair], List[PromptPair]]:
    """Group-aware split: all pairs of one group (event / conversation) land on the same side."""
    groups = sorted({p.group or str(p.pair_id) for p in pairs})
    random.Random(seed).shuffle(groups)
    n_test = max(1, int(round(len(groups) * test_frac))) if len(groups) > 1 else 0
    test_groups = set(groups[:n_test])
    train = [p for p in pairs if (p.group or str(p.pair_id)) not in test_groups]
    test = [p for p in pairs if (p.group or str(p.pair_id)) in test_groups]
    if not train or not test:  # degenerate (e.g. one group): fall back to a plain split
        k = max(1, int(len(pairs) * (1 - test_frac)))
        train, test = pairs[:k], pairs[k:] or pairs[-1:]
    return train, test


def save_pairs(pairs: List[PromptPair], path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            d = asdict(p)
            for key in ("emp", "neu"):
                if isinstance(d[key], dict):
                    d[key] = {k: (v if isinstance(v, (str, int, float, type(None))) else "<object>") for k, v in d[key].items()}
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def load_pairs(path) -> List[PromptPair]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(PromptPair(**json.loads(line)))
    return out


def build_pairs_from_cfg(cfg: Dict[str, Any], lm=None, cache_dir: Optional[Path] = None) -> List[PromptPair]:
    d, seed = cfg["data"], cfg["seed"]
    src = d["pairs_source"]
    if src == "template":
        if d.get("lang", "en") != "en":
            return build_multilingual_pairs(d["lang"], d["n_pairs"], seed)
        return build_template_pairs(d["n_pairs"], seed, d.get("neutral_kind", "affect_removed"))
    if src == "ed_goemotions":
        return build_ed_goemotions_pairs(d["n_pairs"], seed)
    if src == "llm_rewrite":
        if lm is None:
            raise ValueError("llm_rewrite needs a loaded language model")
        return build_llm_rewrite_pairs(lm, d["n_pairs"], seed, (cache_dir / "pairs_llm_rewrite.jsonl") if cache_dir else None)
    if src == "file":
        return load_pairs(d["pairs_file"])
    raise ValueError(f"unknown pairs_source {src}")
