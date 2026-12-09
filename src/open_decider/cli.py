"""Command-line interface: prepare data, train, evaluate."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from .schema import TypedItem, read_jsonl, write_jsonl

app = typer.Typer(add_completion=False, help="Open typed decision model + calibration benchmark.")


TRAIN_TASKS_FILE = "train_tasks.json"


def take_per_task(items: list[TypedItem], n: int) -> list[TypedItem]:
    """The first n items of each task, in file order (deterministic subsets)."""
    seen: dict[str, int] = {}
    out = []
    for it in items:
        if seen.get(it.task, 0) < n:
            seen[it.task] = seen.get(it.task, 0) + 1
            out.append(it)
    return out


@app.command()
def prepare(
    tasks: str = typer.Option("v1", help="Comma-separated tasks or presets (v1, heldout-train); 'task:N' caps training items."),
    out: Path = typer.Option(Path("data"), help="Output directory."),
    max_train: int = 20000,
    n_calib: int = 1000,
    max_test: int = 1000,
    seed: int = 0,
):
    """Download public datasets (needs huggingface.co) and write train/calib/test JSONL."""
    from .data.converters import convert, parse_tasks

    splits: dict[str, list[TypedItem]] = {"train": [], "calib": [], "test": []}
    for task, cap in parse_tasks(tasks, max_train):
        part = convert(task, cap, n_calib, max_test, seed)
        for k in splits:
            splits[k] += part[k]
        typer.echo(f"{task}: " + ", ".join(f"{k}={len(v)}" for k, v in part.items()))
    for k, v in splits.items():
        write_jsonl(out / f"{k}.jsonl", v)


@app.command("prepare-synthetic")
def prepare_synthetic(out: Path = typer.Option(Path("data/synthetic")), n: int = 600, noise: float = 0.1):
    """Write offline synthetic train/calib/test splits (for smoke tests, not benchmarking)."""
    from .data.synthetic import make_synthetic

    for split, seed, size in [("train", 0, n), ("calib", 1, n // 3), ("test", 2, n // 3)]:
        write_jsonl(out / f"{split}.jsonl", make_synthetic(size, noise, seed))
    typer.echo(f"wrote synthetic splits to {out}")


@app.command()
def train(
    data: Path = typer.Option(..., help="Training JSONL."),
    out: Path = typer.Option(..., help="Checkpoint directory."),
    backbone: str = typer.Option("microsoft/deberta-v3-base", help="HF encoder id, or 'tiny' for the offline test model."),
    loss: str = typer.Option("ce", help="ce | brier (choice/noul heads)."),
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 3e-5,
    max_length: int = 256,
    max_seqs: int = typer.Option(32, help="Max encoder sequences per forward pass (micro-batching; lower it on OOM)."),
    seed: int = 0,
):
    """Stage 1: supervised training of the typed heads and encoder."""
    from .model import TypedDecider
    from .train import TrainConfig, train as run_train

    items = read_jsonl(data, TypedItem)
    if backbone == "tiny":
        from .data.synthetic import make_tiny_encoder, make_tiny_tokenizer

        tokenizer = make_tiny_tokenizer()
        model = TypedDecider(make_tiny_encoder(len(tokenizer), seed=seed))
    else:
        model, tokenizer = TypedDecider.from_backbone(backbone)
    cfg = TrainConfig(epochs=epochs, batch_size=batch_size, lr=lr, max_length=max_length, loss=loss, seed=seed, max_seqs=max_seqs)
    run_train(model, tokenizer, items, cfg, log=typer.echo)
    model.save(out, tokenizer)
    # record what the checkpoint has seen, so evaluation can tell held-out tasks from seen ones
    (Path(out) / TRAIN_TASKS_FILE).write_text(json.dumps(sorted({it.task for it in items})))
    typer.echo(f"saved checkpoint to {out}")


@app.command()
def evaluate(
    model: str = typer.Option(
        ...,
        help="local:<checkpoint> | labelprob:<hf causal LM id> | laya[:typed-decisions|english|vega] "
        "| anyjev[:<hub id or dir>] | jev",
    ),
    test: Path = typer.Option(..., help="Test JSONL."),
    calib: Path = typer.Option(None, help="Calibration JSONL (for temperature and thresholds)."),
    out: Path = typer.Option(Path("results"), help="Output directory."),
    cache: Path = typer.Option(Path(".cache"), help="Prediction cache directory."),
    per_task: int = typer.Option(0, help="Use only the first N items of each task in test and calib (0 = all)."),
    require_heldout: bool = typer.Option(
        False, help="Fail if any test task was in the local checkpoint's training data."
    ),
    n_boot: int = 1000,
):
    """Evaluate a model; writes <out>/<name>.json, predictions and a summary table."""
    from .adapters.base import CachedDecider
    from .evaluate import evaluate as run_eval, summary_table

    kind, _, arg = model.partition(":")
    if kind == "local":
        from .adapters.local import LocalDecider

        inner = LocalDecider(arg)
    elif kind == "labelprob":
        from .adapters.llm_labelprob import LabelProbLLM

        inner = LabelProbLLM(arg)
    elif kind == "laya":
        from .adapters.laya_adapter import LayaDecider

        inner = LayaDecider(arg or "typed-decisions")
    elif kind == "anyjev":
        from .adapters.anyjev_adapter import AnyJevDecider

        inner = AnyJevDecider(arg or None)
    elif kind == "jev":
        from .adapters.jev import JevDecider

        inner = JevDecider(arg or "jev")
    else:
        raise typer.BadParameter(f"unknown model kind: {kind}")

    safe = inner.name.replace("/", "_").replace(":", "_")
    decider = CachedDecider(inner, cache / f"{safe}.jsonl")
    test_items = read_jsonl(test, TypedItem)
    calib_items = read_jsonl(calib, TypedItem) if calib else None
    if per_task:
        test_items = take_per_task(test_items, per_task)
        calib_items = take_per_task(calib_items, per_task) if calib_items else None
    train_tasks = None
    if kind == "local" and (Path(arg) / TRAIN_TASKS_FILE).exists():
        train_tasks = set(json.loads((Path(arg) / TRAIN_TASKS_FILE).read_text()))
    if require_heldout:
        if train_tasks is None:
            raise typer.BadParameter("--require-heldout needs a local checkpoint that records its training tasks")
        seen = sorted({it.task for it in test_items} & train_tasks)
        if seen:
            raise typer.BadParameter(f"test tasks seen in training: {seen}")
    report, preds = run_eval(decider, test_items, calib_items, n_boot=n_boot)
    if train_tasks is not None:
        from .data.converters import HELDOUT_FAMILIES

        report["train_tasks"] = sorted(train_tasks)
        for task, r in report["tasks"].items():
            r["held_out"] = task not in train_tasks
            if r["held_out"] and task in HELDOUT_FAMILIES:
                r["family"], r["nearest_train_relative"] = HELDOUT_FAMILIES[task]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{safe}.json").write_text(json.dumps(report, indent=2))
    write_jsonl(out / f"{safe}.predictions.jsonl", preds)
    table = summary_table(report)
    (out / f"{safe}.md").write_text(f"# {inner.name}\n\n{table}\n")
    typer.echo(table)


if __name__ == "__main__":
    app()
