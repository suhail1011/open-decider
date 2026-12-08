"""The interface every evaluated model implements, plus a response cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..schema import Prediction, TypedItem


@runtime_checkable
class Decider(Protocol):
    name: str

    def predict(self, items: list[TypedItem]) -> list[Prediction]: ...


def item_key(model_name: str, item: TypedItem) -> str:
    """Cache key: the model name plus everything the model sees (not the gold label)."""
    payload = item.model_dump(exclude={"gold", "id"}, mode="json")
    blob = json.dumps({"model": model_name, "item": payload}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class CachedDecider:
    """Wraps a Decider so each (model, input) pair is computed once.

    Reruns are free and reproducible, which matters for paid APIs and for
    measuring run-to-run determinism on purpose (bypass with ``refresh``).
    """

    def __init__(self, inner: Decider, cache_path: str | Path, chunk_size: int = 50):
        self.inner = inner
        self.chunk_size = chunk_size  # results are written after each chunk, so a crash loses little
        self.name = inner.name
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict] = {}
        if self.path.exists():
            with open(self.path) as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self._cache[row["key"]] = row["pred"]

    def predict(self, items: list[TypedItem], refresh: bool = False) -> list[Prediction]:
        keys = [item_key(self.name, it) for it in items]
        todo = [it for it, k in zip(items, keys) if refresh or k not in self._cache]
        for start in range(0, len(todo), self.chunk_size):
            chunk = todo[start : start + self.chunk_size]
            by_id = {p.id: p for p in self.inner.predict(chunk)}
            with open(self.path, "a") as f:
                for it in chunk:
                    k = item_key(self.name, it)
                    row = by_id[it.id].model_dump(exclude_none=True, mode="json")
                    self._cache[k] = row
                    f.write(json.dumps({"key": k, "pred": row}) + "\n")
        out = []
        for it, k in zip(items, keys):
            row = dict(self._cache[k], id=it.id)
            out.append(Prediction.model_validate(row))
        return out
