"""Held-out-task protocol: task presets, disjointness, and the evaluate guard (offline)."""

import json

import pytest
from typer.testing import CliRunner

from open_decider.cli import app
from open_decider.data.converters import HELDOUT_FAMILIES, PRESETS, TASKS, parse_tasks
from open_decider.data.synthetic import make_synthetic
from open_decider.schema import write_jsonl


def test_parse_tasks_presets_and_caps():
    assert parse_tasks("v1", 500) == [(t, 500) for t in PRESETS["v1"].split(",")]
    assert parse_tasks("dbpedia:100, cola", 500) == [("dbpedia", 100), ("cola", 500)]
    with pytest.raises(ValueError):
        parse_tasks("not_a_task", 500)


def test_heldout_pool_is_disjoint_from_benchmark():
    pool = {t for t, _ in parse_tasks("heldout-train", 1)}
    bench = {t for t, _ in parse_tasks("v1", 1)}
    assert pool and not pool & bench
    assert pool <= set(TASKS)
    assert set(HELDOUT_FAMILIES) == bench  # every benchmark task documents its nearest relative


def test_heldout_pool_covers_every_question_type():
    # question type of each pool converter (checked against live rows when the pool was added);
    # this fails if the preset changes without the type coverage being reconsidered
    types = {"dbpedia": "choice", "yahoo": "choice", "emotion": "choice", "trec": "choice",
             "qqp": "noul", "qnli": "noul", "cola": "noul", "yelp": "score", "amazon": "score"}
    pool = [t for t, _ in parse_tasks("heldout-train", 1)]
    assert sorted(pool) == sorted(types)
    assert set(types.values()) == {"choice", "noul", "score"}


def test_evaluate_marks_and_guards_heldout_tasks(tmp_path):
    runner = CliRunner()
    items = make_synthetic(90, noise=0.1, seed=0)
    write_jsonl(tmp_path / "train.jsonl", [it for it in items if it.task != "syn_apple"])
    test = make_synthetic(60, noise=0.0, seed=1)
    write_jsonl(tmp_path / "test.jsonl", test)
    write_jsonl(tmp_path / "test_unseen.jsonl", [it for it in test if it.task == "syn_apple"])
    ckpt = tmp_path / "ckpt"

    r = runner.invoke(app, ["train", "--data", str(tmp_path / "train.jsonl"), "--out", str(ckpt),
                            "--backbone", "tiny", "--epochs", "1"])
    assert r.exit_code == 0, r.output
    assert json.loads((ckpt / "train_tasks.json").read_text()) == ["syn_color", "syn_number"]

    common = ["evaluate", "--model", f"local:{ckpt}", "--cache", str(tmp_path / "cache"), "--n-boot", "10"]
    # seen tasks in the test set: refused with --require-heldout
    r = runner.invoke(app, common + ["--test", str(tmp_path / "test.jsonl"), "--out", str(tmp_path / "r1"),
                                     "--require-heldout"])
    assert r.exit_code != 0 and "seen in training" in r.output

    # without the flag it runs and labels each task
    r = runner.invoke(app, common + ["--test", str(tmp_path / "test.jsonl"), "--out", str(tmp_path / "r2")])
    assert r.exit_code == 0, r.output
    report = json.loads(next((tmp_path / "r2").glob("*.json")).read_text())
    assert report["train_tasks"] == ["syn_color", "syn_number"]
    assert {t: v["held_out"] for t, v in report["tasks"].items()} == {
        "syn_color": False, "syn_number": False, "syn_apple": True}

    # only unseen tasks: passes the guard
    r = runner.invoke(app, common + ["--test", str(tmp_path / "test_unseen.jsonl"), "--out", str(tmp_path / "r3"),
                                     "--require-heldout"])
    assert r.exit_code == 0, r.output
