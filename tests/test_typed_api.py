import numpy as np
import pytest

from open_decider.adapters.typed_api import QID, from_answer, score_levels, to_question, to_request
from open_decider.cli import take_per_task
from open_decider.schema import Option, TypedItem

CHOICE = TypedItem(
    id="c", task="t", type="choice", state="s", question="Which?",
    options=[Option(name="a", definition="first"), Option(name="b")], gold=1,
)
NOUL = TypedItem(id="n", task="t", type="noul", state="s", question="Is it?", gold=1)
SCORE = TypedItem(id="x", task="t", type="score", state="s", question="How much?", score_range=(0.0, 5.0), gold=2.5)


def test_to_question_shapes():
    assert to_question(CHOICE) == {"type": "choice", "instructions": "Which?", "criteria": {"a": "first", "b": "b"}}
    assert to_question(NOUL) == {"type": "noul", "instructions": "Is it?"}
    assert to_question(SCORE)["criteria"] == ["0", "1", "2", "3", "4", "5"]
    assert to_request(NOUL) == {"state": "s", "questions": {QID: to_question(NOUL)}}


def test_score_levels_rejects_wide_ranges():
    wide = SCORE.model_copy(update={"score_range": (0.0, 100.0), "gold": 1.0})
    with pytest.raises(ValueError):
        score_levels(wide)


def test_from_answer_choice_follows_option_order_not_dict_order():
    p = from_answer(CHOICE, {"probabilities": {"b": 0.7, "a": 0.3}})
    assert p.probs == pytest.approx([0.3, 0.7])
    assert np.exp(p.logits) == pytest.approx([0.3, 0.7])


def test_from_answer_choice_handles_rounded_zero():
    p = from_answer(CHOICE, {"probabilities": {"a": 0.0, "b": 1.0}})
    assert all(np.isfinite(p.logits)) and sum(p.probs) == pytest.approx(1.0)


def test_from_answer_noul_logit_roundtrip():
    p = from_answer(NOUL, {"noul": 0.8})
    assert p.p_yes == 0.8 and 1 / (1 + np.exp(-p.logits[0])) == pytest.approx(0.8)


def test_from_answer_score_expected_value_and_std():
    probs = {str(i): v for i, v in enumerate([0, 0, 0.5, 0.5, 0, 0])}
    p = from_answer(SCORE, {"probabilities": probs})
    assert p.score == pytest.approx(2.5) and p.score_std == pytest.approx(0.5)
    with pytest.raises(ValueError):
        from_answer(SCORE, {"probabilities": {"0": 1.0}})


def test_take_per_task_keeps_file_order():
    items = [NOUL.model_copy(update={"id": f"{t}{i}", "task": t}) for i in range(3) for t in ("x", "y")]
    assert [it.id for it in take_per_task(items, 2)] == ["x0", "y0", "x1", "y1"]
