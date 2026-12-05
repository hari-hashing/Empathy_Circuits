"""Shared fixtures. Everything is built OFFLINE: a tiny BPE tokenizer trained on the template corpus and a randomly
initialised 4-layer Llama (GQA: 4 heads / 2 kv-heads), so the suite needs no downloads and runs on CPU."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402

from empathy_circuits.data.contrastive_pairs import AFFECT, CLOSINGS, EVENTS, NEUTRAL_FACTS, UNRELATED_NEUTRAL  # noqa: E402
from empathy_circuits.models.model_loader import wrap_model  # noqa: E402


def make_tokenizer():
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    corpus = EVENTS + AFFECT + NEUTRAL_FACTS + UNRELATED_NEUTRAL + CLOSINGS + ["I'm so sorry to hear that. Here is the answer."]
    tk.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
    fast.chat_template = "{% for m in messages %}[INST] {{ m['content'] }} [/INST]{% endfor %}"
    fast.padding_side, fast.truncation_side = "left", "left"
    return fast


def make_model(vocab_size, pad_id):
    cfg = LlamaConfig(vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512, pad_token_id=pad_id, bos_token_id=1, eos_token_id=2)
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval()


@pytest.fixture(scope="session")
def tiny_lm():
    tok = make_tokenizer()
    return wrap_model("tiny", make_model(len(tok), tok.pad_token_id), tok, torch.device("cpu"), torch.float32)


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_model")
    tok = make_tokenizer()
    make_model(len(tok), tok.pad_token_id).save_pretrained(d)
    tok.save_pretrained(d)
    return d
