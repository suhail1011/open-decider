# open-decider

An **open typed decision model** and a **calibration-first benchmark** for
decision models (the "System One" model class popularised by TypeSafe's Jev).

A decision model does not generate text. It reads some **state** and answers a
**typed question** in one forward pass:

| Type | Answer | Example |
|---|---|---|
| `choice` | a distribution over named options (with optional definitions) | "How does the hypothesis relate to the premise?" → entailment / neutral / contradiction |
| `noul` | P(yes) | "Is the sentiment of this review positive?" |
| `score` | a number in a declared range, plus uncertainty | "How similar are the two sentences?" (0–5) |

The project has two halves that share one schema:

1. **Model** – `TypedDecider`: a pretrained encoder (DeBERTa-v3, ModernBERT, …)
   with Choice / Noul / Score heads, trained with supervised learning, with a
   calibration-focused stage planned on top.
2. **Benchmark** – adapters that put *any* decision model (this one, hosted
   Jev, open alternatives, an ordinary LLM read through its label
   probabilities) through the same items, splits and metrics.

## Why another benchmark?

Several Jev leaderboards already exist. This one is built around gaps that
existing evaluations point out:

- **Same setup for every model.** Many published comparisons mix numbers from
  different studies, so the items, prompts and thresholds differ between them.
- **An LLM label-probability baseline.** Few early papers compared against the
  obvious cheap alternative: an ordinary causal LM's probabilities over the
  answer options.
- **Honest calibration.** Temperatures and yes/no thresholds are fitted on a
  separate `calib` split and applied to `test`; test labels are never used for
  tuning.

## Model design

- **choice**: each option is encoded as a pair `(question + state, option name
  + definition)`; a linear head gives one logit per option and softmax runs over
  the item's options. Items may have any number of options, and the model sees
  option *definitions*, not just labels.
- **noul**: one logit → sigmoid.
- **score**: Gaussian mean and std over the score normalised to [0, 1], trained
  with Gaussian NLL, so every score comes with an uncertainty.
- Losses for choice/noul: cross-entropy (`--loss ce`) or Brier score
  (`--loss brier`), a bounded proper scoring rule.

## Metrics

Per task, with 95% bootstrap confidence intervals:

- choice / noul: accuracy, macro-F1, **ECE** (equal-mass bins), **Brier**, NLL,
  area under the accuracy–coverage curve (selective prediction)
- noul: accuracy at 0.5 vs. at the threshold fitted on `calib`
- score: MAE, Spearman, 90% interval coverage
- latency (p50 / p95) and cost where the adapter reports them
- every choice/noul metric again **after temperature scaling** fitted on `calib`

## Quick start

```bash
pip install -e ".[dev]"
pytest                                   # offline: tiny random model + synthetic tasks

# offline smoke run of the whole pipeline
open-decider prepare-synthetic --out data/synthetic
open-decider train --data data/synthetic/train.jsonl --out ckpt/tiny --backbone tiny --epochs 8 --lr 1e-3
open-decider evaluate --model local:ckpt/tiny --test data/synthetic/test.jsonl --calib data/synthetic/calib.jsonl

# real run (needs huggingface.co access; a GPU is strongly recommended)
open-decider prepare --tasks mnli,ag_news,boolq,sst2,stsb --out data/v1
open-decider train --data data/v1/train.jsonl --out ckpt/deberta-base-ce --backbone microsoft/deberta-v3-base
open-decider evaluate --model local:ckpt/deberta-base-ce --test data/v1/test.jsonl --calib data/v1/calib.jsonl
open-decider evaluate --model labelprob:Qwen/Qwen3-0.6B  --test data/v1/test.jsonl --calib data/v1/calib.jsonl
```

### Open decision models as baselines

```bash
open-decider evaluate --model laya:typed-decisions --test data/v1/test.jsonl --calib data/v1/calib.jsonl --per-task 300
open-decider evaluate --model anyjev            --test data/v1/test.jsonl --calib data/v1/calib.jsonl --per-task 300
```

`laya:*` wraps [Laya](https://huggingface.co/convaiinnovations/laya) (Apache-2.0) and `anyjev[:<checkpoint>]`
wraps [any2jev](https://pypi.org/project/any2jev/) checkpoints (default `huaweifeng/any2jev-qwen3-0.6b`,
Apache-2.0). Both are queried through the shared Jev-style question mapping in `adapters/typed_api.py`.

### GPU training on Kaggle or Colab

- **Kaggle, from the command line:** `python scripts/kaggle_run.py push` packs the committed source into a
  private Kaggle notebook (GPU + internet on), then `... wait` and `... fetch --out results/kaggle`.
  Uses the official `kaggle` CLI (2.x) and its credentials; `--accelerator` picks the GPU (default T4).
- **Colab or Kaggle, by hand:** open `notebooks/gpu_train.ipynb`.

## Tasks (v1)

| Task | Type | Source |
|---|---|---|
| `mnli` | choice (3) | GLUE MNLI |
| `ag_news` | choice (4) | AG News |
| `boolq` | noul | BoolQ |
| `sst2` | noul | GLUE SST-2 |
| `stsb` | score (0–5) | GLUE STS-B |

GLUE test labels are hidden, so the source validation split is used as `test`,
and `calib` is carved out of the source train split.

## Layout

```
src/open_decider/
  schema.py          TypedItem / Prediction (the one shared format)
  model.py           TypedDecider: encoder + typed heads, losses, save/load
  train.py           supervised training loop and batched prediction
  metrics.py         accuracy, ECE, Brier, NLL, thresholds, risk-coverage, bootstrap CIs
  calibration.py     temperature scaling
  evaluate.py        run an adapter, fit on calib, report on test
  adapters/          local checkpoint, LLM label-probability baseline, Jev client, cache
  data/              public-dataset converters, offline synthetic tasks
tests/               metric unit tests and end-to-end pipeline tests
```

## Status

- [x] Schema, typed heads, supervised training, prediction
- [x] Metrics, temperature scaling, calib/test protocol, prediction cache
- [x] LLM label-probability baseline
- [x] Offline tests and synthetic smoke pipeline
- [ ] **Jev adapter** – transport, retries, timing and cost accounting are done;
      the request/response mapping is a deliberate TODO until it is written
      from the official API docs
- [x] Dataset converters checked against the live datasets
- [x] Adapters for open decision models (Laya, AnyJev); baseline results in
      [docs/results-v1-300.md](docs/results-v1-300.md)
- [x] First real training runs (DeBERTa-v3-base, CE vs. Brier) on a Kaggle T4; results in
      [docs/results-v1-trained.md](docs/results-v1-trained.md)
- [ ] Held-out-task evaluation (train on some tasks, test on unseen ones) for a fair
      comparison with the general-purpose decision models
- [ ] Calibration-focused stage 2 (Brier-reward RL in the spirit of RLCD / RLCR),
      compared against SFT + temperature scaling as the baseline to beat
- [ ] Robustness probes (option order, label renaming), more tasks, leaderboard

## License

MIT
