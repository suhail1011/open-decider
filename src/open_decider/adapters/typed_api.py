"""Translate between TypedItems and the Jev-style ``systemone`` question format.

Several open decision models (Laya, any2jev) accept the same question shape:

    {"type": "choice", "instructions": "...", "criteria": {"name": "definition", ...}}
    {"type": "noul",   "instructions": "..."}
    {"type": "score",  "instructions": "...", "criteria": ["level 0", "level 1", ...]}

and answer with per-option / per-level probabilities. This module does the
mapping both ways so each adapter only handles loading and calling its model.
"""

from __future__ import annotations

import math

import numpy as np

from ..schema import Prediction, TypedItem

QID = "q"
MAX_SCORE_LEVELS = 11
EPS = 1e-6


def score_levels(item: TypedItem) -> list[float]:
    """Integer levels covering the item's score range (continuous ranges are
    discretised to whole numbers; the prediction is the expected level)."""
    lo, hi = item.score_range
    levels = list(range(math.ceil(lo), math.floor(hi) + 1))
    if not 2 <= len(levels) <= MAX_SCORE_LEVELS:
        raise ValueError(f"{item.id}: score range {item.score_range} gives {len(levels)} integer levels")
    return [float(v) for v in levels]


def to_question(item: TypedItem) -> dict:
    if item.type == "choice":
        return {
            "type": "choice",
            "instructions": item.question,
            "criteria": {o.name: (o.definition or o.name) for o in item.options},
        }
    if item.type == "noul":
        return {"type": "noul", "instructions": item.question}
    return {"type": "score", "instructions": item.question, "criteria": [f"{v:g}" for v in score_levels(item)]}


def to_request(item: TypedItem) -> dict:
    return {"state": item.state, "questions": {QID: to_question(item)}}


def _logit(p: float) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def from_answer(item: TypedItem, answer: dict) -> Prediction:
    """Build a Prediction from one answer in the systemone response shape.

    Probabilities are read by position (options and levels keep request
    order). Logits are reconstructed as log-probabilities so temperature
    scaling can still be fitted on them.
    """
    if item.type == "choice":
        probs_by_name = answer["probabilities"]
        p = np.array([float(probs_by_name[o.name]) for o in item.options])
        p = np.clip(p, EPS, None)
        p = p / p.sum()
        return Prediction(id=item.id, type="choice", probs=p.tolist(), logits=np.log(p).tolist())
    if item.type == "noul":
        p_yes = float(answer["noul"])
        return Prediction(id=item.id, type="noul", p_yes=p_yes, logits=[_logit(p_yes)])
    levels = np.array(score_levels(item))
    p = np.array([float(v) for v in answer["probabilities"].values()])
    if len(p) != len(levels):
        raise ValueError(f"{item.id}: expected {len(levels)} level probabilities, got {len(p)}")
    p = p / p.sum()
    mean = float(p @ levels)
    std = float(np.sqrt(p @ (levels - mean) ** 2))
    return Prediction(id=item.id, type="score", score=mean, score_std=max(std, 1e-6))
