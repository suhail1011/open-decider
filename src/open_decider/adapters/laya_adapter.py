"""Adapter for Laya (convaiinnovations/laya, Apache-2.0), via the ``laya`` package.

Model specs:
  laya:typed-decisions  ModernBERT-large encoder fine-tuned for typed decisions (default)
  laya:english          the base English encoder (repo root)
  laya:vega             laya's newer default engine (a 0.8B reader); slower on CPU
"""

from __future__ import annotations

import time

from ..schema import Prediction, TypedItem
from ..train import pick_device
from .typed_api import QID, from_answer, to_question

CHECKPOINTS = {
    "typed-decisions": ("convaiinnovations/laya", "typed-decisions"),
    "english": ("convaiinnovations/laya", None),
}


class LayaDecider:
    def __init__(self, variant: str = "typed-decisions", device: str | None = None):
        import laya

        variant = variant or "typed-decisions"
        self.name = f"laya:{variant}"
        device = device or pick_device()
        if variant == "vega":
            self.agent = laya.load(vegaml=True, device=device)
        elif variant in CHECKPOINTS:
            repo, sub = CHECKPOINTS[variant]
            self.agent = laya.load(repo, subfolder=sub, device=device, vegaml=False)
        else:  # a Hub id or local directory
            self.agent = laya.load(variant, device=device, vegaml=False)

    def predict(self, items: list[TypedItem]) -> list[Prediction]:
        preds = []
        for it in items:
            t0 = time.perf_counter()
            out = self.agent.predict(it.state, {QID: to_question(it)})
            p = from_answer(it, out["answers"][QID])
            p.latency_ms = (time.perf_counter() - t0) * 1000
            preds.append(p)
        return preds
