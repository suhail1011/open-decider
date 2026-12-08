"""Typed decision questions and predictions.

Three question types, mirroring the decision-model interface:

* ``choice`` - pick one of N named options (each option may carry a definition).
* ``noul``   - a yes/no question; the model returns P(yes).
* ``score``  - a number in a declared [low, high] range.

Every item in the benchmark and every training example uses this one schema,
so models, metrics and datasets stay interchangeable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal

from pydantic import BaseModel, Field, model_validator

QuestionType = Literal["choice", "noul", "score"]


class Option(BaseModel):
    name: str
    definition: str | None = None


class TypedItem(BaseModel):
    """One typed question about a piece of state, with its gold answer."""

    id: str
    task: str
    type: QuestionType
    state: str
    question: str
    options: list[Option] | None = None
    score_range: tuple[float, float] | None = None
    # choice: index into options; noul: 0/1; score: a float in score_range.
    gold: float | int

    @model_validator(mode="after")
    def _check(self) -> "TypedItem":
        if self.type == "choice":
            if not self.options or len(self.options) < 2:
                raise ValueError(f"{self.id}: choice items need at least 2 options")
            if not (0 <= int(self.gold) < len(self.options)):
                raise ValueError(f"{self.id}: gold index {self.gold} out of range")
        elif self.type == "noul":
            if int(self.gold) not in (0, 1):
                raise ValueError(f"{self.id}: noul gold must be 0 or 1")
        elif self.type == "score":
            if self.score_range is None:
                raise ValueError(f"{self.id}: score items need score_range")
            lo, hi = self.score_range
            if not lo < hi:
                raise ValueError(f"{self.id}: score_range must have low < high")
            if not lo <= float(self.gold) <= hi:
                raise ValueError(f"{self.id}: gold {self.gold} outside score_range")
        return self


class Prediction(BaseModel):
    """A model's answer to one TypedItem.

    ``logits`` are kept when the model exposes them, so post-hoc calibration
    (temperature scaling) can be fitted without re-running the model.
    """

    id: str
    type: QuestionType
    probs: list[float] | None = None  # choice: distribution over options
    p_yes: float | None = None  # noul
    score: float | None = None  # score: point estimate
    score_std: float | None = None  # score: predictive std, if the model gives one
    logits: list[float] | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    meta: dict = Field(default_factory=dict)


def read_jsonl(path: str | Path, model: type[BaseModel]) -> list:
    with open(path) as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[BaseModel]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for row in rows:
            f.write(row.model_dump_json(exclude_none=True) + "\n")
            n += 1
    return n


def to_json(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True)
