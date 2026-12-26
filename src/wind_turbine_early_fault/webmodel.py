"""One bearing of one turbine, small enough for a browser, with the same alarm rule.

web/model.json holds the cuts and leaves of the trees, the limits of the inputs and the size of a
normal error. No reading of the data set is in it. web/model.js computes what `watch` computes.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from wind_turbine_early_fault import alarm, catalog, models

FILE = Path(__file__).parents[2] / "web" / "model.json"
SOURCE = (
    "Trained on CARE to Compare, version 6, https://zenodo.org/records/15846963, "
    "Fraunhofer IEE and others, CC BY-SA 4.0. This file is under the same licence."
)
SETTINGS = {"num_leaves": 12, "min_data_in_leaf": 60}
TREES = 60


def _flat(node: dict, out: list) -> int:
    """A tree as a list of [column, cut, left, right] or [value]."""
    at = len(out)
    out.append(None)
    if "leaf_value" in node:
        out[at] = [round(node["leaf_value"], 5)]
    else:
        left, right = _flat(node["left_child"], out), _flat(node["right_child"], out)
        out[at] = [node["split_feature"], round(node["threshold"], 6), left, right]
    return at


def train(hours: pd.DataFrame, farm: str, sensor: str, window: int, limit: float) -> dict:
    healthy = hours[hours.train.astype(bool)]
    inputs = models.context(healthy, farm)
    target = healthy[sensor].to_numpy(dtype="float64")
    table = inputs.to_numpy(dtype="float64")
    known = np.flatnonzero(np.isfinite(table).all(axis=1) & np.isfinite(target))
    settings = models.BOOSTING | SETTINGS | {"num_threads": models.THREADS}

    def fit(rows):
        return lgb.train(settings, lgb.Dataset(table[rows], target[rows]), num_boost_round=TREES)

    errors = np.full(len(target), np.nan)
    for held in np.array_split(known, models.BLOCKS):
        errors[held] = target[held] - fit(np.setdiff1d(known, held)).predict(table[held])
    slow = pd.Series(errors).rolling(window, min_periods=max(1, window // 3)).mean()
    trees = []
    for tree in fit(known).dump_model()["tree_info"]:
        nodes: list = []
        _flat(tree["tree_structure"], nodes)
        trees.append(nodes)
    context = catalog.CONTEXT[farm]
    return {
        "sensor": catalog.describe(farm, sensor),
        "columns": list(inputs),
        "limits": {
            c: [round(float(v), 3) for v in healthy[context[c]].quantile([0, 0.5, 1])]
            for c in context
        }
        | {"measured": [round(float(v), 3) for v in healthy[sensor].quantile([0.001, 0.5, 0.999])]},
        "window": window,
        "limit": round(float(limit), 3),
        "hold": alarm.HOLD,
        "middle": round(float(slow.median()), 5),
        "size": round(float((slow - slow.median()).abs().quantile(alarm.QUANTILE)), 5),
        "mean_error": round(float(np.nanmean(np.abs(errors))), 3),
        "trees": trees,
    }


def expected(model: dict, row: dict) -> float:
    total = 0.0
    for nodes in model["trees"]:
        node = nodes[0]
        while len(node) > 1:
            node = nodes[node[2] if row[model["columns"][node[0]]] <= node[1] else node[3]]
        total += node[0]
    return total


def watch(model: dict, hours: list[dict]) -> dict:
    """Hourly readings (wind, power, speed, outside, measured) in, the course of the alarm out."""
    names = [c for c in model["columns"] if "_" not in c]
    top = {h: dict.fromkeys(names, 0.0) for h in (3, 12)}
    bottom = {3: 0.0, 12: 0.0}
    errors, out, level, alarm_at = [], [], 0, None
    for at, hour in enumerate(hours):
        row = {c: float(hour[c]) for c in names}
        for half in (3, 12):
            keep = 0.5 ** (1 / half)
            bottom[half] = bottom[half] * keep + 1
            for c in names:
                top[half][c] = top[half][c] * keep + row[c]
                row[f"{c}_{half}h"] = top[half][c] / bottom[half]
        should = expected(model, row)
        errors.append(hour["measured"] - should)
        recent = errors[-model["window"] :]
        strength = 0.0
        if len(recent) >= max(1, model["window"] // 3):
            strength = abs(sum(recent) / len(recent) - model["middle"]) / model["size"]
        level = max(0, min(10 * model["hold"], level + (1 if strength > model["limit"] else -1)))
        if level >= model["hold"] and alarm_at is None:
            alarm_at = at + 1
        out.append({"expected": should, "strength": strength, "level": level})
    return {"hours": out, "alarm": alarm_at}


def save(model: dict) -> None:
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")


def load() -> dict:
    return json.loads(FILE.read_text())
