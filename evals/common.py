"""Reads the strengths that evals/score.py left, and judges a rule on a group of events."""

import json
from functools import cache
from pathlib import Path

import pandas as pd

from wind_turbine_early_fault import data, judge, models

CACHE = Path("cache")
RESULTS = Path("evals/results")


@cache
def table(method: str, event: int) -> pd.DataFrame:
    return pd.read_parquet(CACHE / method / f"{event}.parquet")


@cache
def rows(event: int) -> pd.DataFrame:
    return pd.read_parquet(CACHE / "rows" / f"{event}.parquet")


@cache
def _series(method: str, event: int, name: str, healthy: bool) -> pd.Series:
    whole = table(method, event)
    if name not in whole:  # farm A has temperatures only, so "all" is the same as "temperature"
        name = name.replace("all|", "temperature|")
    return whole.loc[whole.train == healthy, name].astype("float64")


def healthy(method: str, events: pd.DataFrame, name: str) -> list[pd.Series]:
    return [_series(method, e, name, True) for e in events.event_id]


def delay(method: str) -> int:
    return models.DELAY["foundation" if method.startswith("chronos") else "normal"]


def limits(method: str, events: pd.DataFrame, name: str, budget: float) -> dict[str, float]:
    """One limit per farm, from the healthy years of these turbines. Uses no fault label."""
    return {
        farm: judge.limit_for(healthy(method, events[events.farm == farm], name), budget)
        for farm in data.FARMS
        if (events.farm == farm).any()
    }


def verdicts(method: str, events: pd.DataFrame, name: str, limit: dict[str, float]):
    found = [
        judge.event(
            _series(method, e, name, False), limit[about.farm], rows(e), about, delay(method)
        )
        | {"event": e}
        for e, about in events.iterrows()
    ]
    return pd.DataFrame(found).set_index("event")


def facts(method: str, events: pd.DataFrame) -> pd.DataFrame:
    read = [json.loads((CACHE / method / f"{e}.json").read_text()) for e in events.event_id]
    return pd.DataFrame(read).set_index("event")


def save(name: str, content: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=1, ensure_ascii=False, default=float)
    (RESULTS / f"{name}.json").write_text(text + "\n")
