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


# ---------------------------------------------------------------- held-out training pool
# Datasets used only to train the held-out-task model. None of them is one of the
# v1 benchmark datasets above; see HELDOUT_FAMILIES for how close each benchmark
# task's nearest relative in the pool is.
DBPEDIA_OPTIONS = [
    Option(name="Company", definition="a business or corporation"),
    Option(name="Educational institution", definition="a school, college or university"),
    Option(name="Artist", definition="a musician, painter, writer or other artist"),
    Option(name="Athlete", definition="a sportsperson"),
    Option(name="Office holder", definition="a politician or other holder of public office"),
    Option(name="Means of transportation", definition="a vehicle, ship, aircraft or train"),
    Option(name="Building", definition="a building or other structure"),
    Option(name="Natural place", definition="a mountain, river, lake or other natural feature"),
    Option(name="Village", definition="a village or small settlement"),
    Option(name="Animal", definition="an animal species"),
    Option(name="Plant", definition="a plant species"),
    Option(name="Album", definition="a music album"),
    Option(name="Film", definition="a film or movie"),
    Option(name="Written work", definition="a book, journal or other written work"),
]
YAHOO_OPTIONS = [
    Option(name=n)
    for n in [
        "Society & Culture", "Science & Mathematics", "Health", "Education & Reference",
        "Computers & Internet", "Sports", "Business & Finance", "Entertainment & Music",
        "Family & Relationships", "Politics & Government",
    ]
]
EMOTION_OPTIONS = [Option(name=n) for n in ["anger", "joy", "optimism", "sadness"]]
TREC_OPTIONS = [
    Option(name="abbreviation", definition="asks what an abbreviation stands for or how to abbreviate"),
    Option(name="entity", definition="asks for a thing: an animal, product, colour, event, etc."),
    Option(name="description", definition="asks for a definition, description, manner or reason"),
    Option(name="human", definition="asks for a person, group or title"),
    Option(name="location", definition="asks for a place"),
    Option(name="numeric", definition="asks for a number, date, amount or measurement"),
]


def _dbpedia(row, i, split):
    return TypedItem(id=f"dbpedia-{split}-{i}", task="dbpedia", type="choice",
                     state=f"{row['title']}: {row['content']}",
                     question="What kind of entity is this text about?", options=DBPEDIA_OPTIONS,
                     gold=int(row["label"]))


def _yahoo(row, i, split):
    text = " ".join(t for t in (row["question_title"], row["question_content"], row["best_answer"]) if t)
    return TypedItem(id=f"yahoo-{split}-{i}", task="yahoo", type="choice", state=text,
                     question="Which category does this question and answer belong to?",
                     options=YAHOO_OPTIONS, gold=int(row["topic"]))


def _emotion(row, i, split):
    return TypedItem(id=f"emotion-{split}-{i}", task="emotion", type="choice", state=row["text"],
                     question="Which emotion does this tweet express most?", options=EMOTION_OPTIONS,
                     gold=int(row["label"]))


def _trec(row, i, split):
    return TypedItem(id=f"trec-{split}-{i}", task="trec", type="choice", state=row["text"],
                     question="What type of answer is this question looking for?", options=TREC_OPTIONS,
                     gold=int(row["coarse_label"]))


def _qqp(row, i, split):
    return TypedItem(id=f"qqp-{split}-{i}", task="qqp", type="noul",
                     state=f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}",
                     question="Do the two questions ask the same thing?", gold=int(row["label"]))


def _qnli(row, i, split):
    # label 0 = entailment, i.e. the sentence answers the question
    return TypedItem(id=f"qnli-{split}-{i}", task="qnli", type="noul",
                     state=f"Question: {row['question']}\nSentence: {row['sentence']}",
                     question="Does the sentence contain the answer to the question?",
                     gold=int(row["label"] == 0) if row["label"] >= 0 else -1)


def _cola(row, i, split):
    return TypedItem(id=f"cola-{split}-{i}", task="cola", type="noul", state=row["sentence"],
                     question="Is this sentence grammatically acceptable English?", gold=int(row["label"]))


def _yelp(row, i, split):
    return TypedItem(id=f"yelp-{split}-{i}", task="yelp", type="score", state=row["text"],
                     question="How many stars, from 1 to 5, did the reviewer give the business?",
                     score_range=(1.0, 5.0), gold=float(row["label"]) + 1)


def _amazon(row, i, split):
    return TypedItem(id=f"amazon-{split}-{i}", task="amazon", type="score", state=row["text"],
                     question="How many stars, from 1 to 5, did the reviewer give the product?",
                     score_range=(1.0, 5.0), gold=float(row["label"]) + 1)


# task -> (hub id, config, train split, test split, row converter[, hub revision])
TASKS: dict[str, tuple] = {
    "mnli": ("nyu-mll/glue", "mnli", "train", "validation_matched", _mnli),
    "ag_news": ("fancyzhx/ag_news", None, "train", "test", _ag_news),
    "boolq": ("google/boolq", None, "train", "validation", _boolq),
    "sst2": ("nyu-mll/glue", "sst2", "train", "validation", _sst2),
    "stsb": ("nyu-mll/glue", "stsb", "train", "validation", _stsb),
    # held-out training pool
    "dbpedia": ("fancyzhx/dbpedia_14", None, "train", "test", _dbpedia),
    "yahoo": ("community-datasets/yahoo_answers_topics", None, "train", "test", _yahoo),
    "emotion": ("cardiffnlp/tweet_eval", "emotion", "train", "test", _emotion),
    "trec": ("CogComp/trec", None, "train", "test", _trec, "refs/convert/parquet"),
    "qqp": ("nyu-mll/glue", "qqp", "train", "validation", _qqp),
    "qnli": ("nyu-mll/glue", "qnli", "train", "validation", _qnli),
    "cola": ("nyu-mll/glue", "cola", "train", "validation", _cola),
    "yelp": ("Yelp/yelp_review_full", None, "train", "test", _yelp),
    "amazon": ("SetFit/amazon_reviews_multi_en", None, "train", "test", _amazon),
}

# Named task sets for `prepare --tasks`. "task:N" caps that task's training items.
# The 14- and 10-way choice tasks are capped lower: each item costs one encoder pass per option.
PRESETS: dict[str, str] = {
    "v1": "mnli,ag_news,boolq,sst2,stsb",
    "heldout-train": "dbpedia:6000,yahoo:6000,emotion,trec,qqp:10000,qnli:10000,cola,yelp:10000,amazon:10000",
}

# For each v1 benchmark task: its task family, and the nearest relative in the
# held-out training pool (None = the family is absent from the pool).
HELDOUT_FAMILIES: dict[str, tuple[str, str | None]] = {
    "mnli": ("natural language inference", None),
    "stsb": ("graded semantic similarity", "qqp (paraphrase, yes/no rather than a score)"),
    "boolq": ("reading-comprehension yes/no QA", "qnli (does a sentence answer a question)"),
    "sst2": ("binary sentiment", "yelp/amazon (star ratings, as a score rather than yes/no)"),
    "ag_news": ("topic classification", "dbpedia, yahoo (entity type / question category)"),
}


def parse_tasks(spec: str, default_max_train: int) -> list[tuple[str, int]]:
    """Expand presets and "task:N" caps into (task, max_train) pairs."""
    out = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        if part in PRESETS:
            out += parse_tasks(PRESETS[part], default_max_train)
            continue
        name, _, cap = part.partition(":")
        if name not in TASKS:
            raise ValueError(f"unknown task {name!r}; known: {sorted(TASKS)} or presets {sorted(PRESETS)}")
        out.append((name, int(cap) if cap else default_max_train))
    return out


def convert(task: str, max_train: int = 20000, n_calib: int = 1000, max_test: int = 1000, seed: int = 0) -> dict[str, list[TypedItem]]:
    from datasets import load_dataset

    hub_id, config, train_split, test_split, fn, *rest = TASKS[task]
    ds = load_dataset(hub_id, config, revision=rest[0] if rest else None)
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
