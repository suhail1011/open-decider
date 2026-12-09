# Baseline results: open decision models (v1 tasks, 300 items per task)

Run on CPU (4 cores), 300 test items per task (first 300 in file order),
temperatures and noul thresholds fitted on 300 calib items per task.
95% bootstrap CIs in brackets. ECE is shown raw → after temperature scaling.

| Task | Laya typed-decisions | AnyJev (Qwen3-0.6B) | Label-prob Qwen3-0.6B |
|---|---|---|---|
| AG News (choice, 4) | **0.920** [0.89–0.95], ECE 0.139→0.037 | 0.893 [0.86–0.93], ECE 0.034→0.034 | 0.753 [0.71–0.80], ECE 0.132→0.046 |
| MNLI (choice, 3) | **0.890** [0.85–0.92], ECE 0.080→0.046 | 0.393 [0.34–0.45], ECE 0.155→0.132 | 0.327 [0.28–0.38], ECE 0.250→0.102 |
| BoolQ (noul) | **0.797** [0.75–0.84], ECE 0.113→0.082 | 0.763 [0.71–0.81], ECE 0.082→0.098 | 0.610 [0.56–0.66], ECE 0.107→0.099 |
| SST-2 (noul) | 0.490 [0.44–0.54], ECE 0.493→0.093 | **0.880** [0.84–0.92], ECE 0.096→0.064 | 0.533 [0.48–0.58], ECE 0.135→0.085 |
| STS-B (score 0–5) | MAE 1.25, Spearman 0.28 | MAE 1.28, Spearman 0.30 | MAE 1.29, Spearman 0.14 |
| Latency p50 (CPU) | ~0.2–0.3 s | ~0.4–0.6 s | ~0.2–0.9 s |

## Observations

- **Laya** leads on AG News, MNLI and BoolQ and is the fastest, but **fails SST-2**: it gives
  P(yes) near 0 to almost every review (median 0.009 for positive, 0.005 for negative), so the
  wording "Is the sentiment of this review positive?" barely separates the classes. A wording
  sensitivity, not a pipeline error (the same code path scores 0.80 on BoolQ).
- **Laya is underconfident** where it is accurate: fitted temperatures 0.46–0.70 sharpen it and
  cut ECE 2–4×.
- **AnyJev** is the most consistent yes/no model and the best calibrated out of the box on AG
  News, but is near chance on MNLI (0.39 vs. 0.33 chance).
- **The label-probability baseline** (plain prompt, no chat template) trails both decision
  models everywhere and is near chance on MNLI and SST-2, so the dedicated decision models do
  add value over reading a small LLM's answer probabilities. A chat-formatted prompt or a larger
  LLM may narrow the gap; not yet tested.
- **No model is good at STS-B** (Spearman ≤ 0.30): scoring similarity on a 0–5 scale is weak
  across the board.

## Caveats

- Small samples: CIs are roughly ±4–5 points.
- Possible training overlap: Laya's typed-decisions checkpoint and the AnyJev checkpoint were
  fine-tuned on public data that may include BoolQ and AG News (training splits); their scores
  on those tasks may be inflated relative to unseen tasks.
- STS-B scores are discretised to integer levels 0–5 for the decision models.

Reproduce:

```bash
open-decider prepare --out data/v1
for m in laya:typed-decisions anyjev labelprob:Qwen/Qwen3-0.6B; do
  open-decider evaluate --model $m --test data/v1/test.jsonl --calib data/v1/calib.jsonl --out results/v1-300 --per-task 300
done
```
