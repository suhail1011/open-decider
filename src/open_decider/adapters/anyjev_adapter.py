"""Adapter for any2jev decision models (a causal LM + LoRA + pointer head).

Model spec: ``anyjev:<hub id or local dir>``, default
``huaweifeng/any2jev-qwen3-0.6b`` (Apache-2.0).
"""

from __future__ import annotations

import time

from ..schema import Prediction, TypedItem
from ..train import pick_device
from .typed_api import QID, from_answer, to_request

DEFAULT = "huaweifeng/any2jev-qwen3-0.6b"


class AnyJevDecider:
    def __init__(self, checkpoint: str | None = None, device: str | None = None):
        from any2jev.hub import resolve_model_dir
        from any2jev.model import DecisionModel

        from pathlib import Path

        checkpoint = checkpoint or DEFAULT
        self.name = f"anyjev:{checkpoint}"
        # any2jev reads Hub checkpoints as hf://<repo>; anything that is not a local dir is a Hub id
        location = checkpoint if Path(checkpoint).is_dir() or checkpoint.startswith("hf://") else f"hf://{checkpoint}"
        self.model = DecisionModel.load(resolve_model_dir(location), device=device or pick_device())
        self.model.eval()

    def predict(self, items: list[TypedItem]) -> list[Prediction]:
        import torch

        preds = []
        with torch.no_grad():
            for it in items:
                t0 = time.perf_counter()
                answers, n_tokens = self.model.decide(to_request(it))
                p = from_answer(it, answers[QID])
                p.latency_ms = (time.perf_counter() - t0) * 1000
                p.meta["input_tokens"] = n_tokens
                preds.append(p)
        return preds
