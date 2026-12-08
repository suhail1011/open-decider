"""Small rule-based tasks with label noise, one per question type.

They exist so the full pipeline (data -> training -> prediction -> metrics ->
calibration) can be tested offline with a tiny randomly initialised model.
They are not a benchmark.
"""

from __future__ import annotations

import random

from ..schema import Option, TypedItem

COLORS = ["red", "blue", "green", "yellow"]
FILLER = ["the", "a", "cat", "dog", "sat", "on", "mat", "big", "small", "house", "tree", "ran", "under", "near"]
NUMBER_WORDS = [str(n) for n in range(101)]
ALL_WORDS = COLORS + FILLER + NUMBER_WORDS + ["apple"]


def _sentence(rng: random.Random, n: int) -> list[str]:
    return [rng.choice(FILLER) for _ in range(n)]


def color_choice(rng: random.Random, i: int, noise: float) -> TypedItem:
    gold = rng.randrange(len(COLORS))
    words = _sentence(rng, 8)
    words.insert(rng.randrange(len(words) + 1), COLORS[gold])
    label = rng.randrange(len(COLORS)) if rng.random() < noise else gold
    return TypedItem(
        id=f"syn_color-{i}",
        task="syn_color",
        type="choice",
        state=" ".join(words),
        question="Which color is mentioned?",
        options=[Option(name=c) for c in COLORS],
        gold=label,
    )


def number_noul(rng: random.Random, i: int, noise: float) -> TypedItem:
    n = rng.randrange(101)
    words = _sentence(rng, 6)
    words.insert(rng.randrange(len(words) + 1), str(n))
    gold = int(n > 50)
    if rng.random() < noise:
        gold = 1 - gold
    return TypedItem(
        id=f"syn_number-{i}",
        task="syn_number",
        type="noul",
        state=" ".join(words),
        question="Is the number greater than 50?",
        gold=gold,
    )


def apple_score(rng: random.Random, i: int, noise: float) -> TypedItem:
    k = rng.randrange(11)
    words = _sentence(rng, 6) + ["apple"] * k
    rng.shuffle(words)
    gold = min(10.0, max(0.0, k + rng.gauss(0, noise * 5)))
    return TypedItem(
        id=f"syn_apple-{i}",
        task="syn_apple",
        type="score",
        state=" ".join(words),
        question="How many apples are there?",
        score_range=(0.0, 10.0),
        gold=round(gold, 2),
    )


GENERATORS = {"syn_color": color_choice, "syn_number": number_noul, "syn_apple": apple_score}


def make_synthetic(n_per_task: int = 300, noise: float = 0.1, seed: int = 0, tasks=None) -> list[TypedItem]:
    rng = random.Random(seed)
    items = []
    for name in tasks or GENERATORS:
        items += [GENERATORS[name](rng, f"{seed}-{i}", noise) for i in range(n_per_task)]
    return items


def make_tiny_tokenizer():
    """A word-level tokenizer over the synthetic vocabulary (no download needed)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    extra = ["question", "state", "option", "score", "from", "to", "yes", "no", "which", "is", "mentioned",
             "how", "many", "apples", "are", "there", "color", "number", "greater", "than", "50", "10", "0", "-"]
    vocab = {tok: i for i, tok in enumerate(dict.fromkeys(specials + ALL_WORDS + extra))}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace()])
    from tokenizers import normalizers

    tok.normalizer = normalizers.Lowercase()
    cls_id, sep_id = vocab["[CLS]"], vocab["[SEP]"]
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_input_names=["input_ids", "token_type_ids", "attention_mask"],
    )


def make_tiny_encoder(vocab_size: int, hidden: int = 64, layers: int = 2, seed: int = 0):
    """A small randomly initialised BERT encoder for offline tests."""
    import torch
    from transformers import BertConfig, BertModel

    torch.manual_seed(seed)
    cfg = BertConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=4,
        intermediate_size=hidden * 4,
        max_position_embeddings=128,
        type_vocab_size=2,
    )
    return BertModel(cfg)
