"""Run a Decider over a test split and report metrics per task.

Calibration rule: anything fitted (temperature, noul threshold) is fitted on
the ``calib`` split and applied to ``test``. Test labels are never used to
tune, so "after temperature scaling" numbers are honest.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .adapters.base import Decider
from .calibration import apply_temperature, fit_temperature
from .metrics import task_report, threshold_sweep
from .schema import Prediction, TypedItem


def group_by_task(items: list[TypedItem]) -> dict[str, list[TypedItem]]:
    groups: dict[str, list[TypedItem]] = defaultdict(list)
    for it in items:
        groups[it.task].append(it)
    return dict(groups)


def _logits(preds: list[Prediction], qtype: str):
    if qtype == "choice":
        return [np.array(p.logits) for p in preds]
    return np.array([p.logits[0] for p in preds])


def evaluate(
    decider: Decider,
    test: list[TypedItem],
    calib: list[TypedItem] | None = None,
    n_boot: int = 1000,
) -> tuple[dict, list[Prediction]]:
    test_preds = decider.predict(test)
    calib_preds = decider.predict(calib) if calib else []
    t_by_id = {p.id: p for p in test_preds}
    c_by_id = {p.id: p for p in calib_preds}
    calib_groups = group_by_task(calib or [])

    report = {"model": decider.name, "tasks": {}}
    for task, items in sorted(group_by_task(test).items()):
        preds = [t_by_id[it.id] for it in items]
        entry = {"raw": task_report(items, preds, n_boot=n_boot)}
        qtype = items[0].type
        c_items = calib_groups.get(task, [])
        c_preds = [c_by_id[it.id] for it in c_items]
        has_logits = qtype in ("choice", "noul") and c_preds and all(p.logits for p in c_preds + preds)
        if has_logits:
            y = [int(it.gold) for it in c_items]
            t = fit_temperature(_logits(c_preds, qtype), y, qtype)
            entry["temperature"] = t
            entry["temp_scaled"] = task_report(items, apply_temperature(preds, t), n_boot=n_boot)
        if qtype == "noul" and c_preds:
            thr, _, _ = threshold_sweep(np.array([p.p_yes for p in c_preds]), np.array([int(it.gold) for it in c_items]))
            y_test = np.array([int(it.gold) for it in items])
            p_test = np.array([p.p_yes for p in preds])
            entry["calib_threshold"] = thr
            entry["acc_at_calib_threshold"] = float(np.mean((p_test >= thr).astype(int) == y_test))
        report["tasks"][task] = entry
    return report, test_preds


def summary_table(report: dict) -> str:
    """Markdown table of headline numbers per task."""
    rows = ["| task | type | n | acc / MAE | ECE | Brier | ECE (temp-scaled) |", "|---|---|---|---|---|---|---|"]
    for task, e in report["tasks"].items():
        r = e["raw"]
        if r["type"] == "score":
            rows.append(f"| {task} | score | {r['n']} | MAE {r['mae']['value']:.3f} | - | - | - |")
            continue
        ts = e.get("temp_scaled", {}).get("ece", {}).get("value")
        rows.append(
            f"| {task} | {r['type']} | {r['n']} | {r['accuracy']['value']:.3f} | {r['ece']['value']:.3f} | "
            f"{r['brier']['value']:.3f} | {'-' if ts is None else f'{ts:.3f}'} |"
        )
    return "\n".join(rows)
