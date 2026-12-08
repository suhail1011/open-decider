"""Convert public datasets into TypedItems.

Each converter returns ``{"train": [...], "calib": [...], "test": [...]}``:

* ``test``  - the source's labelled evaluation split (GLUE test labels are
  hidden, so its validation split is used as test).
* ``calib`` - carved from the source train split, never trained on; used
  only to fit temperatures and noul thresholds.
* ``train`` - the rest of the source train split.

Dataset ids are Hugging Face Hub ids; loading needs network access to
huggingface.co.
"""

from __future__ import annotations

import random
from typing import Callable

from ..schema import Option, TypedItem

NLI_OPTIONS = [
    Option(name="entailment", definition="the premise guarantees the hypothesis is true"),
    Option(name="neutral", definition="the premise neither guarantees nor rules out the hypothesis"),
    Option(name="contradiction", definition="the premise rules out the hypothesis"),
]
AG_NEWS_OPTIONS = [
    Option(name="World", definition="international news, politics and conflicts"),
    Option(name="Sports", definition="sport events, teams and athletes"),
    Option(name="Business", definition="companies, markets and the economy"),
    Option(name="Sci/Tech", definition="science, technology and the internet"),
]


def _mnli(row, i, split):
    return TypedItem(
        id=f"mnli-{split}-{i}",
        task="mnli",
        type="choice",
        state=f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}",
        question="How does the hypothesis relate to the premise?",
        options=NLI_OPTIONS,
        gold=int(row["label"]),
    )


def _ag_news(row, i, split):
    return TypedItem(
        id=f"ag_news-{split}-{i}",
        task="ag_news",
        type="choice",
        state=row["text"],
        question="What is the topic of this news article?",
        options=AG_NEWS_OPTIONS,
        gold=int(row["label"]),
    )


def _boolq(row, i, split):
    return TypedItem(
        id=f"boolq-{split}-{i}",
        task="boolq",
        type="noul",
        state=row["passage"],
        question=row["question"].rstrip("?") + "?",
        gold=int(bool(row["answer"])),
    )


def _sst2(row, i, split):
    return TypedItem(
        id=f"sst2-{split}-{i}",
        task="sst2",
        type="noul",
        state=row["sentence"],
        question="Is the sentiment of this review positive?",
        gold=int(row["label"]),
    )


def _stsb(row, i, split):
    return TypedItem(
        id=f"stsb-{split}-{i}",
        task="stsb",
        type="score",
        state=f"Sentence 1: {row['sentence1']}\nSentence 2: {row['sentence2']}",
        question="How similar in meaning are the two sentences?",
        score_range=(0.0, 5.0),
        gold=float(row["label"]),
    )


# task -> (hub id, config, train split, test split, row converter)
TASKS: dict[str, tuple[str, str | None, str, str, Callable]] = {
    "mnli": ("nyu-mll/glue", "mnli", "train", "validation_matched", _mnli),
    "ag_news": ("fancyzhx/ag_news", None, "train", "test", _ag_news),
    "boolq": ("google/boolq", None, "train", "validation", _boolq),
    "sst2": ("nyu-mll/glue", "sst2", "train", "validation", _sst2),
    "stsb": ("nyu-mll/glue", "stsb", "train", "validation", _stsb),
}


def convert(task: str, max_train: int = 20000, n_calib: int = 1000, max_test: int = 1000, seed: int = 0) -> dict[str, list[TypedItem]]:
    from datasets import load_dataset

    hub_id, config, train_split, test_split, fn = TASKS[task]
    ds = load_dataset(hub_id, config)
    rng = random.Random(seed)

    def rows(split: str, n: int, offset: int = 0) -> list[int]:
        idx = list(range(len(ds[split])))
        rng.shuffle(idx)
        return idx[offset : offset + n]

    train_idx = rows(train_split, n_calib + max_train)
    test_idx = rows(test_split, max_test)
    calib = [fn(ds[train_split][i], i, "train") for i in train_idx[:n_calib]]
    train = [fn(ds[train_split][i], i, "train") for i in train_idx[n_calib:]]
    test = [fn(ds[test_split][i], i, "test") for i in test_idx]
    # drop rows with missing labels (some datasets mark them as -1)
    keep = lambda xs: [x for x in xs if not (x.type != "score" and int(x.gold) < 0)]  # noqa: E731
    return {"train": keep(train), "calib": keep(calib), "test": keep(test)}
