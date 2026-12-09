# Held-out-task results: does the typed decider transfer to unseen tasks?

Protocol: see the README's *Held-out-task protocol* section. DeBERTa-v3-base was trained with
cross-entropy for 2 epochs on the 9-dataset pool (66,260 items; dbpedia, yahoo, emotion, trec,
qqp, qnli, cola, yelp, amazon) and tested on the five v1 tasks, none of which it saw
(`--require-heldout` passed). The run took 91 minutes of training on a Kaggle T4, commit `2ea81c3`.

**Short answer: no.** Trained on 9 datasets, the model learns them well but does not transfer.
On the unseen tasks it is at the level of the plain Qwen3-0.6B label-probability baseline, far
behind the general-purpose decision models.

## Unseen tasks, same 300 items per task as the other tables

| Task | Ours, held-out | Ours, in-domain ([v1](results-v1-trained.md)) | Laya | AnyJev | Label-prob Qwen3-0.6B |
|---|---|---|---|---|---|
| AG News (choice, 4) | 0.753 [0.71–0.81] | 0.957 | **0.920** | 0.893 | 0.753 |
| MNLI (choice, 3) | 0.317 [0.27–0.37] | 0.880 | **0.890** | 0.393 | 0.327 |
| BoolQ (noul) | 0.543 [0.49–0.60], AUROC 0.64 | 0.837 | **0.797**, AUROC 0.83 | 0.763, AUROC 0.82 | 0.610, AUROC 0.62 |
| SST-2 (noul) | 0.490 [0.44–0.54], AUROC 0.41 | 0.957 | 0.490, AUROC 0.60 | **0.880**, AUROC 0.95 | 0.533, AUROC 0.61 |
| STS-B (score, Spearman) | −0.16 [−0.25 to −0.05] | 0.91 | 0.28 | **0.30** | 0.14 |
| Raw ECE (classification tasks, mean) | 0.287 | 0.066 | 0.206 | 0.092 | 0.156 |

Full test sets (1,000 per task) agree: AG News 0.752, MNLI 0.352, BoolQ 0.554, SST-2 0.486,
STS-B MAE 1.41.

In-domain check on the pool's own test splits (300 per task): dbpedia 0.990, trec 0.980,
qnli 0.933, qqp 0.867, cola 0.850, emotion 0.837, yahoo 0.730; yelp MAE 0.39 stars, amazon
0.50. Training worked; transfer is what fails.

## What goes wrong

- **The model learns each training task, not how to read a question.** Nine datasets give it
  nine fixed question wordings, so the encoder can solve each one from the passage alone and
  never needs to use the question. On new questions it falls back to default behaviour:
  - **MNLI:** predicts "entailment" for 280 of 300 items. With no inference task in the pool,
    the option definitions alone don't teach it.
  - **SST-2:** AUROC 0.41, a weak *inverted* signal. P(yes) is low for every review, and
    slightly lower for positive ones.
  - **STS-B:** negative Spearman. The score head learned "how positive is this review"
    from the star-rating data, and that has nothing to do with similarity.
  - **AG News:** the best transfer (0.75), from the nearby topic tasks, but "Sci/Tech" is badly
    under-predicted (17 predictions for 64 gold items).
- **It is overconfident on unseen tasks.** Raw ECE is 0.31–0.35 on MNLI, BoolQ and SST-2.
  Fitted temperatures are 4.5–20, and hitting the 20 limit on SST-2 means the probabilities
  carry almost no signal. Temperature scaling on 1,000 calib items brings ECE down to
  0.05–0.10, but only by flattening the predictions; accuracy stays the same.
- **The first attempt diverged** (score-head std collapse on integer star ratings; fixed in
  `2ea81c3` with a std floor). It gave nearly the same held-out numbers (AG News 0.774,
  MNLI 0.329, BoolQ 0.535, SST-2 0.479), so the failure to transfer is not a side effect of that
  instability.

## What this means

- The in-domain results (0.88–0.96 accuracy) measure what supervision on the target task buys.
  They are **not evidence of a general decision model**.
- A small encoder can be trained into a general typed decider only with much more task and
  wording diversity. Laya and AnyJev are trained on broad, instruction-style mixtures, and
  AnyJev's 0.95 AUROC on SST-2 shows what that buys. Next steps, roughly in order of expected
  value:
  1. **Many more tasks and wordings:** dozens of datasets, several paraphrased questions
     per task, and randomised option names and order, so that the model has to read the
     question.
  2. **Better ways to hold out tasks:** leave out one task family at a time (a held-out
     family per run), rather than one fixed pool.
  3. **A larger or instruction-tuned backbone** for the cross-encoder.
- Calibration matters most here: on unseen tasks a model's confidence is the only warning a
  user gets, and this model's confidence is misleading until it is temperature-scaled on
  labelled data from that task.

## Caveats

- One seed, one backbone, one pool. The CIs are about ±5 points at n=300.
- The pool shares task families with some benchmark tasks (README table). Even so, transfer
  is weak.
