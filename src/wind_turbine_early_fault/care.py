"""The CARE score of the data set: coverage, accuracy, reliability, earliness.

Written after Gück, Roelofs and Faulstich (Data 2024, 9(12), 138) and held to the publisher's own
code (EnergyFaultDetector 2026-12-03, MIT) by tests/test_care.py. One row is ten minutes.
"""

import numpy as np
import pandas as pd

THRESHOLD = 72  # rows, twelve hours
BETA2 = 0.5**2


def criticality(alarm: np.ndarray, normal: np.ndarray, highest: int = 1000) -> np.ndarray:
    """Counts up on an alarm, down without one, and stands still while the turbine is stopped."""
    step = np.where(normal, np.where(alarm, 1, -1), 0)
    out, level = np.empty(len(step), dtype=int), 0
    for i, change in enumerate(step):
        level = min(highest, max(0, level + change))
        out[i] = level
    return out


def fbeta(tp: float, fp: float, fn: float) -> float:
    total = (1 + BETA2) * tp + BETA2 * fn + fp
    return (1 + BETA2) * tp / total if total else 0.0


def weights(length: int) -> np.ndarray:
    """One in the first half of the event, then falling to zero at its end."""
    fine = np.linspace(0, 2, 2 * length)
    weight = np.where(np.arange(2 * length) < length, 2.0, 4 - 2 * fine)
    return weight[::2] / 2


def event(
    time: pd.Series, alarm: np.ndarray, normal: np.ndarray, start, end, fault: bool
) -> dict[str, float]:
    """The parts of the score for one event. `alarm` holds a verdict for every row."""
    time, alarm, normal = time.to_numpy(), np.asarray(alarm, bool), np.asarray(normal, bool)
    until = time <= np.datetime64(end)
    inside = until & (time >= np.datetime64(start))
    level = criticality(alarm[until], normal[until])
    truth = ~normal | (inside & fault)
    tp = int((alarm & truth & normal).sum())
    fp = int((alarm & ~truth & normal).sum())
    fn = int((~alarm & truth & normal).sum())
    tn = int((~alarm & ~truth & normal).sum())
    weight = weights(int(inside.sum()))
    return {
        "coverage": fbeta(tp, fp, fn) if fault else np.nan,
        "accuracy": (tp + tn) / max(1, tp + tn + fp + fn),
        "earliness": float((weight * alarm[inside]).sum() / weight.sum()) if fault else np.nan,
        "detected": bool(level.max(initial=0) >= THRESHOLD),
    }


def score(parts: pd.DataFrame) -> dict[str, float]:
    """The score of many events: columns of `event` and `fault`."""
    fault, found = parts.fault.to_numpy(bool), parts.detected.to_numpy(bool)
    answer = {
        "coverage": float(parts.coverage[fault].mean()),
        "accuracy": float(parts.accuracy[~fault].mean()),
        "reliability": fbeta((found & fault).sum(), (found & ~fault).sum(), (~found & fault).sum()),
        "earliness": float(parts.earliness[fault].mean()),
    }
    total = answer["coverage"] + answer["reliability"] + answer["earliness"]
    answer["care"] = (total + 2 * answer["accuracy"]) / 5
    if not found.any():
        answer["care"] = 0.0
    elif answer["accuracy"] <= 0.5:
        answer["care"] = answer["accuracy"]
    return answer
