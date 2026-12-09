"""Supervised training (stage 1) and batched prediction for TypedDecider.

Stage 1 is plain supervised learning on typed items. ``loss="brier"`` trains
choice/noul heads directly on a bounded proper scoring rule; ``loss="ce"``
is the usual cross-entropy. Comparing the two (each with and without
temperature scaling) is the baseline grid a later RL stage must beat.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import get_linear_schedule_with_warmup

from .model import (
    TypedDecider,
    choice_loss,
    denormalise_score,
    encode_batch,
    noul_loss,
    normalise_score,
    score_loss,
)
from .schema import Prediction, TypedItem


@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 16
    lr: float = 3e-5
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_length: int = 256
    loss: Literal["ce", "brier"] = "ce"
    grad_clip: float = 1.0
    seed: int = 0
    log_every: int = 50
    amp: bool = True  # mixed precision on CUDA; ignored on CPU
    # cap on encoder sequences per forward pass; a choice item costs one sequence per
    # option, so big choice batches are split into micro-batches with gradient accumulation
    max_seqs: int = 32


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def to_device(enc: dict, device: str) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}


def type_batches(items: list[TypedItem], batch_size: int, rng: random.Random | None) -> list[list[TypedItem]]:
    """Group by question type, cut into batches, then shuffle batch order."""
    by_type: dict[str, list[TypedItem]] = {}
    for it in items:
        by_type.setdefault(it.type, []).append(it)
    batches = []
    for group in by_type.values():
        group = list(group)
        if rng is not None:
            rng.shuffle(group)
        batches += [group[i : i + batch_size] for i in range(0, len(group), batch_size)]
    if rng is not None:
        rng.shuffle(batches)
    return batches


def n_seqs(it: TypedItem) -> int:
    return len(it.options) if it.type == "choice" else 1


def split_by_seqs(batch_items: list[TypedItem], max_seqs: int) -> list[list[TypedItem]]:
    """Cut a batch into consecutive chunks of at most ``max_seqs`` encoder sequences
    (always at least one item per chunk)."""
    chunks, cur, used = [], [], 0
    for it in batch_items:
        k = n_seqs(it)
        if cur and used + k > max_seqs:
            chunks.append(cur)
            cur, used = [], 0
        cur.append(it)
        used += k
    if cur:
        chunks.append(cur)
    return chunks


def batch_loss(model: TypedDecider, batch_items: list[TypedItem], enc: dict, loss_kind: str) -> torch.Tensor:
    out = model(enc)
    qtype = enc["qtype"]
    if qtype == "choice":
        return choice_loss([o.float() for o in out], [int(it.gold) for it in batch_items], loss_kind)
    device = enc["input_ids"].device
    if qtype == "noul":
        gold = torch.tensor([float(it.gold) for it in batch_items], device=device)
        return noul_loss(out.float(), gold, loss_kind)
    mean, std = (t.float() for t in out)
    gold_z = torch.tensor([normalise_score(it, it.gold) for it in batch_items], device=device)
    return score_loss(mean, std, gold_z)


def train(
    model: TypedDecider,
    tokenizer,
    train_items: list[TypedItem],
    cfg: TrainConfig,
    device: str | None = None,
    log=print,
) -> list[float]:
    device = device or pick_device()
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    model.to(device).train()

    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.lr},
            {"params": head_params, "lr": cfg.head_lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = len(type_batches(train_items, cfg.batch_size, None))
    total = steps_per_epoch * cfg.epochs
    sched = get_linear_schedule_with_warmup(opt, math.ceil(cfg.warmup_ratio * total), total)

    # fp16 autocast on CUDA (T4/P100 have no bf16); losses are computed in fp32
    use_amp = cfg.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, step = [], 0
    for epoch in range(cfg.epochs):
        for batch_items in type_batches(train_items, cfg.batch_size, rng):
            opt.zero_grad(set_to_none=True)
            batch_total = 0.0
            # each loss is a per-item mean, so weighting chunks by size keeps the full-batch loss
            for chunk in split_by_seqs(batch_items, cfg.max_seqs):
                enc = to_device(encode_batch(tokenizer, chunk, cfg.max_length), device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = batch_loss(model, chunk, enc, cfg.loss) * (len(chunk) / len(batch_items))
                scaler.scale(loss).backward()
                batch_total += loss.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            history.append(batch_total)
            step += 1
            if cfg.log_every and step % cfg.log_every == 0:
                recent = history[-cfg.log_every :]
                log(f"epoch {epoch} step {step}/{total} loss {sum(recent) / len(recent):.4f}")
    model.eval()
    return history


@torch.no_grad()
def predict(
    model: TypedDecider,
    tokenizer,
    items: list[TypedItem],
    batch_size: int = 32,
    max_length: int = 256,
    device: str | None = None,
    max_seqs: int = 64,
) -> list[Prediction]:
    device = device or pick_device()
    model.to(device).eval()
    preds: list[Prediction] = []
    batches = [c for b in type_batches(items, batch_size, None) for c in split_by_seqs(b, max_seqs)]
    for batch_items in batches:
        t0 = time.perf_counter()
        enc = to_device(encode_batch(tokenizer, batch_items, max_length), device)
        out = model(enc)
        per_item_ms = (time.perf_counter() - t0) * 1000 / len(batch_items)
        qtype = enc["qtype"]
        for i, it in enumerate(batch_items):
            if qtype == "choice":
                logits = out[i].float().cpu()
                p = Prediction(id=it.id, type="choice", probs=torch.softmax(logits, -1).tolist(), logits=logits.tolist())
            elif qtype == "noul":
                logit = float(out[i])
                p = Prediction(id=it.id, type="noul", p_yes=float(torch.sigmoid(out[i])), logits=[logit])
            else:
                mean, std = out
                lo, hi = it.score_range
                p = Prediction(
                    id=it.id,
                    type="score",
                    score=denormalise_score(it, float(mean[i])),
                    score_std=float(std[i]) * (hi - lo),
                )
            p.latency_ms = per_item_ms
            preds.append(p)
    return preds
