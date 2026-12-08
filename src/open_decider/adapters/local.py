"""Adapter for a trained TypedDecider checkpoint."""

from __future__ import annotations

from ..model import TypedDecider
from ..schema import Prediction, TypedItem
from ..train import pick_device, predict


class LocalDecider:
    def __init__(self, checkpoint: str, name: str | None = None, batch_size: int = 32, device: str | None = None):
        self.device = device or pick_device()
        self.model, self.tokenizer = TypedDecider.load(checkpoint, self.device)
        self.name = name or f"local:{checkpoint}"
        self.batch_size = batch_size

    def predict(self, items: list[TypedItem]) -> list[Prediction]:
        return predict(self.model, self.tokenizer, items, self.batch_size, device=self.device)
