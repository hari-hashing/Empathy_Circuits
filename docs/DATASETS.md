# Datasets and models

> Hosting, gating and licences of public datasets change. The Hub ids / URLs below are the ones the code uses or expects; they were
> **not re-verified when this repo was assembled**. Confirm access terms yourself before use, and cite the original dataset papers.

## Text (LLM experiments)

| Dataset | Used for | How the code gets it | Notes |
|---|---|---|---|
| EmpatheticDialogues (Rashkin et al., ACL 2019) | empathic prompts (`ed_goemotions`, `llm_rewrite` pair sources) | `datasets.load_dataset("facebook/empathetic_dialogues")`, then the `refs/convert/parquet` revision, then `local_dir=` CSV (`conv_id, utterance_idx, context, prompt, speaker_idx, utterance`) | Newer `datasets` versions no longer run script-based loaders; if both Hub attempts fail, download the data manually and use the `local_dir` path in `data/dataset_loader.py`. |
| GoEmotions (Demszky et al., ACL 2020) | neutral Reddit comments (length-matched controls) | `load_dataset("google-research-datasets/go_emotions", "simplified")` | only rows labelled `neutral` are used. |
| Built-in template pairs | controlled minimal pairs, all ablations | generated offline (`data/contrastive_pairs.py`) | event shared, only the affective clause changes (`affect_removed`) or the scenario is swapped (`unrelated`). |
| Built-in es / hi / zh sets | dataset-bias ablation | `MULTILINGUAL` in `data/contrastive_pairs.py` | 8 events x 3 closings each, hand-written; language is not culture. |

The paper also mentions a GPT-4-generated synthetic multi-turn set; it is not released, so the repo offers `llm_rewrite`
(a local instruct model strips emotion from real EmpatheticDialogues turns) as the closest reproducible substitute.

## Images (VLM experiments)

Each preset in `configs/multimodal_config.yaml` pairs a **distress** image set with a **control** set; both members of a pair
get the *same* emotionally neutral text prompt, so the image is the only difference.

| Preset | Distress set | Control set | Access / notes |
|---|---|---|---|
| `synthetic` | dark-blue noise | bright-yellow noise | generated; **smoke test only**, not a scientific dataset |
| `emoset_vs_coco` | EmoSet (Yang et al., ICCV 2023): `sadness`, `fear` | COCO val2017 everyday scenes | EmoSet-118K is the labelled subset (access via the authors); COCO is openly downloadable (`FETCH_COCO=1 scripts/download_data.sh`). Domain confound: two different image sources. |
| `emoset_valence` | EmoSet `sadness`, `fear` | EmoSet `contentment`, `amusement` | same source, but the control is positive valence, not neutral. |
| `fer_plus_faces` | FER+ relabels of FER2013: `sadness`, `fear` | FER+ `neutral` | FER+ labels from the Microsoft FERPlus repo; images from fer2013.csv. Cleanest control, but 48x48 faces. |
| `affectnet_faces` | AffectNet `sad`, `fear` | AffectNet `neutral` | AffectNet is distributed on request under research terms; export folder-per-class. |

Other sources can be added through `type: folder` or `type: hf` (any Hub image dataset with image + label columns).
Face datasets: use only for aggregate representation analysis; do not attempt identification; respect the licence.

## VLMs wired up (native Hugging Face classes, no `trust_remote_code`)

| Key | Hub id | Language backbone | Notes |
|---|---|---|---|
| `llava-1.5-7b` | `llava-hf/llava-1.5-7b-hf` | Vicuna-7B v1.5 | primary; text backbone also available as `vicuna-7b` (`lmsys/vicuna-7b-v1.5`) for a VLM-vs-backbone comparison |
| `llava-1.5-13b` | `llava-hf/llava-1.5-13b-hf` | Vicuna-13B | ~26 GB in bf16 |
| `instructblip-vicuna-7b` | `Salesforce/instructblip-vicuna-7b` | Vicuna-7B | text-only items get a constant grey image (Q-Former needs pixels) |
| `qwen2-vl-7b` | `Qwen/Qwen2-VL-7B-Instruct` | Qwen2-7B | visual tokens bounded by `processor_kwargs` |

Not included because they need remote code or older libraries: Qwen-VL-Chat, mPLUG-Owl2, CogVLM. Adding a family means one
entry in `configs/models.yaml` and one branch in `models/vlm_loader.py` (model class + prompt format).

## LLMs

TinyLlama-1.1B-Chat, Mistral-7B-Instruct-v0.1, Llama-2-13B/70B-chat (gated: accept the licence on the Hub and `huggingface-cli login`),
Qwen1.5-32B-Chat. 32B/70B default to NF4 4-bit so they fit one A100 - a deviation from full-precision runs.
