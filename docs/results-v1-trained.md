# First trained model: DeBERTa-v3-base typed decider (v1 tasks)

Stage-1 supervised training of `TypedDecider` on `microsoft/deberta-v3-base`, once with
cross-entropy and once with Brier loss on the choice/noul heads (score head: Gaussian NLL in
both). Trained on a Kaggle T4: 73,176 training items, 2 epochs, batch 16, max length 256,
fp16 autocast. Each run took about 66 minutes, plus about 4 minutes of evaluation.

## Head-to-head on the same 300 items per task

Same test items as [the baseline table](results-v1-300.md): the first 300 per task in file order.
95% bootstrap CIs in brackets. ECE is raw (before temperature scaling). For accuracy, higher is
better; for ECE, Brier and MAE, lower is better.

| Task | Ours, CE | Ours, Brier | Laya typed-decisions | AnyJev (Qwen3-0.6B) | Label-prob Qwen3-0.6B |
|---|---|---|---|---|---|
| AG News (choice, 4) | **0.957** [0.93–0.98], ECE 0.025 | 0.947 [0.92–0.97], ECE 0.030 | 0.920 [0.89–0.95], ECE 0.139 | 0.893 [0.86–0.93], ECE 0.034 | 0.753, ECE 0.132 |
| MNLI (choice, 3) | 0.880 [0.84–0.92], ECE 0.080 | 0.860 [0.82–0.90], ECE 0.092 | **0.890** [0.85–0.92], ECE 0.080 | 0.393, ECE 0.155 | 0.327, ECE 0.250 |
| BoolQ (noul) | **0.837** [0.79–0.88], ECE 0.126 | 0.820 [0.78–0.86], ECE 0.110 | 0.797 [0.75–0.84], ECE 0.113 | 0.763, ECE 0.082 | 0.610, ECE 0.107 |
| SST-2 (noul) | **0.957** [0.93–0.98], ECE 0.033 | 0.953 [0.93–0.98], ECE 0.030 | 0.490, ECE 0.493 | 0.880, ECE 0.096 | 0.533, ECE 0.135 |
| STS-B (score 0–5) | MAE 0.49, Spearman **0.91** | MAE 0.49, Spearman **0.92** | MAE 1.25, Spearman 0.28 | MAE 1.28, Spearman 0.30 | MAE 1.29, Spearman 0.14 |
| Brier (multiclass), mean of 4 classification tasks | **0.152** | 0.167 | 0.408 | 0.340 | 0.531 |

## Full test sets (1,000 per task; SST-2: 872)

Temperatures and noul thresholds are fitted on the 1,000-item calib split per task.

| Task | CE: acc | CE: ECE raw → temp-scaled | Brier: acc | Brier: ECE raw → temp-scaled |
|---|---|---|---|---|
| AG News | 0.942 | 0.023 → 0.016 | 0.934 | 0.030 → 0.022 |
| MNLI | 0.875 | 0.082 → 0.027 | 0.869 | 0.076 → 0.030 |
| BoolQ | 0.866 | 0.095 → 0.036 | 0.855 | 0.075 → 0.038 |
| SST-2 | 0.966 | 0.024 → 0.011 | 0.953 | 0.026 → 0.022 |
| STS-B | MAE 0.480, Spearman 0.91, 90% interval coverage 0.81 | | MAE 0.482, Spearman 0.91, coverage 0.80 | |

## Observations

- **The trained 184M-parameter encoder matches or beats every open decision model** on all
  five tasks. MNLI is the only task where Laya is ahead, by one point, and the CIs overlap.
  It is also far cheaper per item: a few milliseconds rather than hundreds, though that compares a GPU with a CPU (see caveats).
  The biggest gap is STS-B: Spearman 0.91 vs. ≤ 0.30. The regression head with a Gaussian
  output makes the most of supervised data here.
- **Our model is overconfident; Laya is underconfident.** Our fitted temperatures are all
  above 1 (CE: 1.5–2.4), so it needs softening. Laya's are below 1 (0.46–0.70). Temperature
  scaling on the full calib split cuts our CE model's ECE 1.4–3×, to 0.011–0.036.
- **Brier loss vs. cross-entropy: no win for Brier.** Brier training gives slightly better raw
  ECE on BoolQ and MNLI. After temperature scaling, cross-entropy is as well calibrated or
  better on every task, and 0.6–1.3 points more accurate. *SFT with CE plus temperature
  scaling* is the baseline the planned calibration RL stage has to beat.
- **Score uncertainty is somewhat too narrow.** The nominal 90% intervals cover 80–81% of
  gold scores. This is a target for calibrating the score head (for example a std scale
  fitted on calib).
- On the 300-item subsets, applying the full-calib temperature sometimes raises ECE (AG News
  0.025 → 0.042). ECE that is already near 0.03 is noisy at n=300; the full-set numbers above
  are the reliable ones.

## Caveats

- **In-domain vs. zero-shot.** Our model is fine-tuned on these five tasks' training splits.
  Laya, AnyJev and the label-probability baseline see them zero-shot, apart from possible
  overlap with their own training data. This table shows what task-specific supervision buys.
  It is not a claim that the general-purpose models are worse in general. A held-out-task
  evaluation is the fair next comparison.
- **Latency is not comparable.** Ours was timed on a T4 GPU at batch 32 (about 1–2.5 ms per
  item); the baselines were timed on a 4-core CPU, one item at a time.
- One seed per configuration; differences of about 1 point between CE and Brier are within noise.

Reproduce (on a GPU):

```bash
open-decider prepare --out data/v1
for loss in ce brier; do
  open-decider train --data data/v1/train.jsonl --out ckpt/$loss --backbone microsoft/deberta-v3-base \
      --loss $loss --epochs 2 --batch-size 16 --max-length 256
  open-decider evaluate --model local:ckpt/$loss --test data/v1/test.jsonl --calib data/v1/calib.jsonl --out results/kaggle
done
# or: python scripts/kaggle_run.py push && python scripts/kaggle_run.py wait && python scripts/kaggle_run.py fetch --out results/kaggle
```
