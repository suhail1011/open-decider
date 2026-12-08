"""Client skeleton for TypeSafe's hosted Jev decision model.

NOT YET FUNCTIONAL. The request and response formats below must be filled in
from TypeSafe's (or the gateway's) API documentation; they are left as
explicit TODOs rather than guessed. Everything around them (auth, timing,
cost accounting, retries) is in place, and responses go through
``CachedDecider`` so each item is paid for once.

Configuration via environment variables:
  JEV_API_KEY        - API key (never commit it)
  JEV_BASE_URL       - endpoint URL
  JEV_USD_PER_MTOK   - input price per million tokens, for cost estimates
"""

from __future__ import annotations

import os
import time

import httpx

from ..schema import Prediction, TypedItem


class JevDecider:
    def __init__(self, model: str = "jev", base_url: str | None = None, api_key: str | None = None, timeout: float = 30.0, max_retries: int = 4):
        self.name = f"api:{model}"
        self.model = model
        self.base_url = base_url or os.environ.get("JEV_BASE_URL")
        self.api_key = api_key or os.environ.get("JEV_API_KEY")
        self.usd_per_mtok = float(os.environ.get("JEV_USD_PER_MTOK", "nan"))
        self.max_retries = max_retries
        if not self.base_url or not self.api_key:
            raise RuntimeError("Set JEV_BASE_URL and JEV_API_KEY to use the Jev adapter")
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {self.api_key}"})

    # ------------------------------------------------------------ TODO: from API docs
    def build_request(self, item: TypedItem) -> dict:
        raise NotImplementedError(
            "Map a TypedItem (state, question, type, options, score_range) to Jev's request body "
            "using the official API documentation."
        )

    def parse_response(self, item: TypedItem, body: dict) -> Prediction:
        raise NotImplementedError(
            "Map Jev's response to a Prediction: per-option probabilities (choice), P(yes) (noul) "
            "or a score; record usage tokens in meta['input_tokens'] if returned."
        )

    # ------------------------------------------------------------ transport
    def _post(self, payload: dict) -> dict:
        for attempt in range(self.max_retries + 1):
            r = self.client.post(self.base_url, json=payload)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(2**attempt)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("unreachable")

    def predict(self, items: list[TypedItem]) -> list[Prediction]:
        preds = []
        for it in items:
            t0 = time.perf_counter()
            body = self._post(self.build_request(it))
            p = self.parse_response(it, body)
            p.latency_ms = (time.perf_counter() - t0) * 1000
            tokens = p.meta.get("input_tokens")
            if tokens is not None and self.usd_per_mtok == self.usd_per_mtok:  # not NaN
                p.cost_usd = tokens * self.usd_per_mtok / 1e6
            preds.append(p)
        return preds
