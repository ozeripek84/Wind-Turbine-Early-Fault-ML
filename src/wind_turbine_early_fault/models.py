"""Three ways to say what a sensor should read now. Each returns measured minus expected, by hour.

Every method is judged on hours it has not learned from: first in the healthy year (to know how
large its errors normally are), then in the weeks that lead to the event.
"""

import os
from functools import cache

import lightgbm as lgb
import numpy as np
import pandas as pd

from wind_turbine_early_fault import catalog

THREADS = int(os.environ.get("THREADS", "4"))
BLOCKS = 8  # contiguous parts of the healthy year; each is predicted by a model without it
BOOSTING = {
    "objective": "l1",
    "learning_rate": 0.1,
    "num_leaves": 15,
    "min_data_in_leaf": 40,
    "verbose": -1,
    "seed": 6,
    "deterministic": True,
    "force_row_wise": True,
}
ROUNDS = 100
RECENT = (28 + 7) * 24  # hours of history that `recent` looks at
DELAY = {"threshold": 1, "normal": 1, "foundation": 24}  # hours until the verdict is known


def context(hours: pd.DataFrame, farm: str) -> pd.DataFrame:
    """Weather and load, now and as a fading memory, because metal warms up slowly."""
    now = hours[list(catalog.CONTEXT[farm].values())]
    now = now.set_axis(list(catalog.CONTEXT[farm]), axis=1)
    parts = [now] + [now.ewm(halflife=h).mean().add_suffix(f"_{h}h") for h in (3, 12)]
    return pd.concat(parts, axis=1)


def _known(hours: pd.DataFrame, farm: str) -> np.ndarray:
    return hours[list(catalog.CONTEXT[farm].values())].notna().all(axis=1).to_numpy()


def threshold(hours: pd.DataFrame, farm: str, over_outside: bool = False) -> pd.DataFrame:
    """No model: the reading itself, or how far it is above the air outside."""
    readings = hours[list(catalog.machine(farm, "temperature"))]
    return (
        readings.sub(hours[catalog.CONTEXT[farm]["outside"]], axis=0) if over_outside else readings
    )


def recent(errors: pd.DataFrame, days: int = 28, gap: int = 7) -> pd.DataFrame:
    """The error against the median of the four weeks that ended a week ago: a season, a new filter
    or a recalibrated sensor stops to count, and so does a fault that grows for months."""
    usual = errors.rolling(days * 24, min_periods=days * 8).median().shift(gap * 24)
    return errors - usual


def _boost(inputs: np.ndarray, target: np.ndarray, rows: np.ndarray, params: dict) -> lgb.Booster:
    rows = rows[np.isfinite(target[rows])]
    return lgb.train(
        BOOSTING | {"num_threads": THREADS} | params,
        lgb.Dataset(inputs[rows], target[rows]),
        num_boost_round=ROUNDS,
    )


def normal(
    hours: pd.DataFrame,
    farm: str,
    kind: str = "all",
    others: bool = False,
    drop: tuple[str, ...] = (),
    random_split: bool = False,
    targets: list[str] | None = None,
) -> pd.DataFrame:
    """The normal behaviour model: every sensor from the context, learned on the healthy year."""
    targets = targets or list(catalog.machine(farm, kind))
    base = context(hours, farm)
    base = base[[c for c in base if c.split("_")[0] not in drop]]
    known = _known(hours, farm)
    train = np.flatnonzero(hours.train.to_numpy() & known)
    later = np.flatnonzero(~hours.train.to_numpy() & known)
    order = np.random.default_rng(6).permutation(train) if random_split else train
    folds = np.array_split(order, BLOCKS)
    table = hours[targets].to_numpy(dtype="float64")
    out = np.full(table.shape, np.nan)
    for column in range(len(targets)):
        inputs = base.to_numpy()
        if others:
            inputs = np.hstack([inputs, np.delete(table, column, axis=1)])
        target = table[:, column]
        if np.isfinite(target[train]).sum() < 1000 or np.nanstd(target[train]) == 0:
            continue
        for held in folds:
            model = _boost(inputs, target, np.setdiff1d(train, held), {})
            out[held, column] = target[held] - model.predict(inputs[held])
        if len(later):
            model = _boost(inputs, target, train, {})
            out[later, column] = target[later] - model.predict(inputs[later])
    return pd.DataFrame(out, index=hours.index, columns=targets).astype("float32")


@cache
def _pipeline(size: str):
    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_threads(THREADS)
    return Chronos3Pipeline.from_pretrained(f"amazon/chronos-3-{size}", device_map="cpu")


def foundation(
    hours: pd.DataFrame,
    farm: str,
    size: str = "mini",
    frozen: bool = False,
    memory: int = 56,
    spans: int = 3,
    span: int = 28,
    predict=None,
) -> pd.DataFrame:
    """Chronos-3, never trained on turbines: it reads `memory` days and says the next day.

    It is given the weather and the load of the day it predicts, as the other models are, so its
    verdict is known when the day is over (DELAY). `frozen` keeps the last healthy days as the
    memory instead of the days just before, so that a slow fault cannot become the new normal.
    The series of one call must not see each other: other days of the same turbine are in the call.
    """
    predict = predict or (
        lambda items: _pipeline(size).predict(
            items,
            prediction_length=24,
            batch_size=256,
            cross_learning=False,
            symmetric_averaging=False,
            clip_nonnegative=False,
            snap_integers=False,
        )
    )
    targets = list(catalog.machine(farm, "temperature"))
    first = int(np.argmax(hours.index.hour == 0))  # days start at midnight
    table = hours[targets].to_numpy(dtype="float32")[first:].T
    names = list(catalog.CONTEXT[farm])
    given = hours[list(catalog.CONTEXT[farm].values())].to_numpy(dtype="float32")[first:].T
    train = hours.train.to_numpy()[first:]
    healthy = int(train.sum() // 24)  # whole days of the healthy year
    days = table.shape[1] // 24
    # days to judge, and the day before which the memory ends
    plan = []
    free = healthy - memory
    for part in range(spans):
        begin = memory + round((free - span) * part / max(1, spans - 1))
        plan += [(day, begin if frozen else day) for day in range(begin, begin + span)]
    plan += [(day, healthy if frozen else day) for day in range(healthy, days)]
    items, where = [], []
    for day, end in plan:
        past = slice((end - memory) * 24, end * 24)
        now = slice(day * 24, day * 24 + 24)
        if not np.isfinite(table[:, now]).any():
            continue
        items.append(
            {
                "target": table[:, past],
                "past_covariates": {n: given[i, past] for i, n in enumerate(names)},
                "future_covariates": {n: given[i, now] for i, n in enumerate(names)},
            }
        )
        where.append(now)
    out = np.full(table.shape, np.nan, dtype="float32")
    for now, answer in zip(where, predict(items), strict=True):
        middle = answer.shape[1] // 2
        out[:, now] = table[:, now] - np.asarray(answer[:, middle])
    full = np.full((len(hours), len(targets)), np.nan, dtype="float32")
    full[first : first + out.shape[1]] = out.T
    return pd.DataFrame(full, index=hours.index, columns=targets)
