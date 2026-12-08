"""Baseline: an ordinary causal LM read as a decision model.

The prompt lists the options; the model's log-probability of each answer
continuation (" A", " B", ... / " Yes", " No" / " 0" ... " 5") is turned into
a distribution. This is the cheap "label-probability" baseline that most
early decision-model papers did not compare against.
"""

from __future__ import annotations

import string
import time

import numpy as np
import torch
from scipy.special import log_softmax

from ..schema import Prediction, TypedItem
from ..train import pick_device

MAX_SCORE_LEVELS = 21


def build_prompt(item: TypedItem) -> tuple[str, list[str]]:
    """Return (prompt, answer continuations) for one item."""
    head = f"{item.state}\n\nQuestion: {item.question}\n"
    if item.type == "choice":
        letters = string.ascii_uppercase[: len(item.options)]
        lines = [
            f"{l}. {o.name}" + (f" ({o.definition})" if o.definition else "")
            for l, o in zip(letters, item.options)
        ]
        prompt = head + "Options:\n" + "\n".join(lines) + "\nAnswer with the letter of the correct option.\nAnswer:"
        return prompt, [f" {l}" for l in letters]
    if item.type == "noul":
        return head + "Answer Yes or No.\nAnswer:", [" Yes", " No"]
    lo, hi = item.score_range
    levels = np.arange(int(np.ceil(lo)), int(np.floor(hi)) + 1)
    if len(levels) > MAX_SCORE_LEVELS:
        raise ValueError(f"{item.id}: score range too wide for the integer label-probability baseline")
    prompt = head + f"Answer with a whole number from {levels[0]} to {levels[-1]}.\nAnswer:"
    return prompt, [f" {v}" for v in levels]


class LabelProbLLM:
    def __init__(self, model_name: str, device: str | None = None, dtype: str = "auto", model=None, tokenizer=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = f"labelprob:{model_name}"
        self.device = device or pick_device()
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = (model or AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)).to(self.device).eval()

    @torch.no_grad()
    def continuation_logprobs(self, prompt: str, continuations: list[str]) -> np.ndarray:
        """Sum of token log-probs of each continuation given the prompt."""
        tok = self.tokenizer
        p_ids = tok(prompt, add_special_tokens=True)["input_ids"]
        seqs = [p_ids + tok(c, add_special_tokens=False)["input_ids"] for c in continuations]
        width = max(len(s) for s in seqs)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits
        logp = torch.log_softmax(logits.float(), -1).cpu()
        out = []
        for i, s in enumerate(seqs):
            total = 0.0
            for pos in range(len(p_ids), len(s)):  # token at pos predicted from pos - 1
                total += float(logp[i, pos - 1, s[pos]])
            out.append(total)
        return np.array(out)

    def predict(self, items: list[TypedItem]) -> list[Prediction]:
        preds = []
        for it in items:
            t0 = time.perf_counter()
            prompt, conts = build_prompt(it)
            lp = log_softmax(self.continuation_logprobs(prompt, conts))  # renormalise over answers
            ms = (time.perf_counter() - t0) * 1000
            if it.type == "choice":
                p = Prediction(id=it.id, type="choice", probs=np.exp(lp).tolist(), logits=lp.tolist())
            elif it.type == "noul":
                p = Prediction(id=it.id, type="noul", p_yes=float(np.exp(lp[0])), logits=[float(lp[0] - lp[1])])
            else:
                levels = np.array([float(c) for c in conts])
                probs = np.exp(lp)
                mean = float(probs @ levels)
                p = Prediction(id=it.id, type="score", score=mean, score_std=float(np.sqrt(probs @ (levels - mean) ** 2)))
            p.latency_ms = ms
            preds.append(p)
        return preds
