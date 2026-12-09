"""TypedDecider: a shared encoder with Choice, Noul and Score heads.

Design (one forward pass per decision, no generation):

* **choice** - every option is encoded as a pair ``(question + state, option)``
  and a linear head gives one logit per option; softmax runs across the
  item's options. Items may have any number of options, and option
  definitions are seen by the model, not just their names.
* **noul**   - ``question + state`` -> one logit -> sigmoid = P(yes).
* **score**  - ``question + state`` -> (mean, std) of a Gaussian over the
  score normalised to [0, 1]; trained with Gaussian NLL so the model also
  reports its uncertainty.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from .schema import TypedItem

HEADS_FILE = "typed_heads.pt"
CONFIG_FILE = "typed_decider.json"


# ---------------------------------------------------------------- text format
def context_text(item: TypedItem) -> str:
    q = item.question
    if item.type == "noul":
        q += " (yes/no)"
    elif item.type == "score":
        lo, hi = item.score_range
        q += f" (score from {lo:g} to {hi:g})"
    return f"Question: {q}\nState: {item.state}"


def option_text(name: str, definition: str | None) -> str:
    return f"Option: {name}" + (f" - {definition}" if definition else "")


def normalise_score(item: TypedItem, value: float) -> float:
    lo, hi = item.score_range
    return (float(value) - lo) / (hi - lo)


def denormalise_score(item: TypedItem, z: float) -> float:
    lo, hi = item.score_range
    return lo + float(z) * (hi - lo)


# ---------------------------------------------------------------- batching
def encode_batch(tokenizer: PreTrainedTokenizerBase, items: list[TypedItem], max_length: int = 256) -> dict:
    """Tokenise a batch of items that all share one question type."""
    qtype = items[0].type
    assert all(it.type == qtype for it in items), "batches must be homogeneous in type"
    if qtype == "choice":
        firsts, seconds, n_options = [], [], []
        for it in items:
            ctx = context_text(it)
            for opt in it.options:
                firsts.append(ctx)
                seconds.append(option_text(opt.name, opt.definition))
            n_options.append(len(it.options))
        enc = tokenizer(firsts, seconds, truncation="only_first", max_length=max_length, padding=True, return_tensors="pt")
        enc["n_options"] = n_options
    else:
        enc = tokenizer([context_text(it) for it in items], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    enc["qtype"] = qtype
    return enc


# ---------------------------------------------------------------- model
# Floor on the score head's std, in normalised units (0.05 = 0.2 stars on a 1-5 scale).
# With integer labels (star ratings) the Gaussian NLL can drive std towards zero, after
# which every miss costs (err/std)^2 and training diverges; the floor bounds that.
MIN_SCORE_STD = 0.05


class TypedDecider(nn.Module):
    def __init__(self, encoder: PreTrainedModel, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.choice_head = nn.Linear(h, 1)
        self.noul_head = nn.Linear(h, 1)
        self.score_head = nn.Linear(h, 2)

    # mean pooling over non-padding tokens
    def _pool(self, input_ids, attention_mask, token_type_ids=None) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and getattr(self.encoder.config, "type_vocab_size", 0) > 1:
            kwargs["token_type_ids"] = token_type_ids
        hidden = self.encoder(**kwargs).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)

    def forward(self, batch: dict):
        pooled = self.dropout(
            self._pool(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))
        )
        qtype = batch["qtype"]
        if qtype == "choice":
            flat = self.choice_head(pooled).squeeze(-1)
            return list(torch.split(flat, batch["n_options"]))  # ragged per-item logits
        if qtype == "noul":
            return self.noul_head(pooled).squeeze(-1)
        out = self.score_head(pooled)
        mean = torch.sigmoid(out[:, 0])
        std = F.softplus(out[:, 1]) + MIN_SCORE_STD
        return mean, std

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path, tokenizer: PreTrainedTokenizerBase) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path / "encoder")
        tokenizer.save_pretrained(path / "encoder")
        heads = {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}
        torch.save(heads, path / HEADS_FILE)
        (path / CONFIG_FILE).write_text(json.dumps({"format": 1}))

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu"):
        path = Path(path)
        encoder = load_encoder_fp32(path / "encoder")
        tokenizer = AutoTokenizer.from_pretrained(path / "encoder")
        model = cls(encoder)
        model.load_state_dict(torch.load(path / HEADS_FILE, map_location="cpu"), strict=False)
        return model.to(device).eval(), tokenizer

    @classmethod
    def from_backbone(cls, name_or_path: str):
        """Start from a pretrained encoder, e.g. microsoft/deberta-v3-base or
        answerdotai/ModernBERT-base."""
        return cls(load_encoder_fp32(name_or_path)), AutoTokenizer.from_pretrained(name_or_path)


def load_encoder_fp32(name_or_path) -> PreTrainedModel:
    """Load encoder weights in fp32 whatever dtype the checkpoint was saved in.

    Recent transformers versions keep a checkpoint's stored dtype (often fp16),
    which would mismatch the fp32 heads; training speed comes from autocast.
    """
    try:
        return AutoModel.from_pretrained(name_or_path, dtype=torch.float32)
    except TypeError:  # transformers < 4.56 names the argument torch_dtype
        return AutoModel.from_pretrained(name_or_path, torch_dtype=torch.float32)


# ---------------------------------------------------------------- losses
def choice_loss(logits: list[torch.Tensor], gold: list[int], kind: str = "ce") -> torch.Tensor:
    losses = []
    for l, g in zip(logits, gold):
        if kind == "ce":
            losses.append(F.cross_entropy(l.unsqueeze(0), torch.tensor([g], device=l.device)))
        elif kind == "brier":
            target = F.one_hot(torch.tensor(g, device=l.device), l.numel()).to(l.dtype)
            losses.append(((F.softmax(l, -1) - target) ** 2).sum())
        else:
            raise ValueError(kind)
    return torch.stack(losses).mean()


def noul_loss(logits: torch.Tensor, gold: torch.Tensor, kind: str = "ce") -> torch.Tensor:
    if kind == "ce":
        return F.binary_cross_entropy_with_logits(logits, gold)
    if kind == "brier":
        return ((torch.sigmoid(logits) - gold) ** 2).mean()
    raise ValueError(kind)


def score_loss(mean: torch.Tensor, std: torch.Tensor, gold_z: torch.Tensor) -> torch.Tensor:
    return F.gaussian_nll_loss(mean, gold_z, std**2)
