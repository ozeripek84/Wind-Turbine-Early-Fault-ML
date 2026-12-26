"""The slow part: what every method says about every event, kept as one small file per event.

    uv run python evals/score.py tuning normal --share 1/4

Leaves cache/<method>/<event>.parquet with the strength of the deviation by hour, for each way of
smoothing and counting (alarm.py), and a .json with errors, times and coverage.
"""

import argparse
import itertools
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from wind_turbine_early_fault import alarm, catalog, data, models, split

CACHE = Path("cache")
WINDOWS, SENSORS = (12, 24, 72), (1, 2, 3)
# name: how the errors are made. "temperature" and "all" of the same errors are two methods.
MAKE = {
    "threshold": lambda h, f: models.threshold(h, f),
    "threshold-outside": lambda h, f: models.threshold(h, f, over_outside=True),
    "threshold-recent": lambda h, f: models.recent(models.threshold(h, f, over_outside=True)),
    "normal-recent": lambda h, f: models.recent(models.normal(h, f)),
    "normal": lambda h, f: models.normal(h, f),
    "normal-others": lambda h, f: models.normal(h, f, others=True),
    # controls: the chosen method without something it should need
    "recent-no-wind": lambda h, f: models.recent(models.normal(h, f, drop=("wind",))),
    "recent-no-load": lambda h, f: models.recent(
        models.normal(h, f, drop=("wind", "power", "speed"))
    ),
    "recent-random": lambda h, f: models.recent(models.normal(h, f, random_split=True)),
    "chronos-tiny": lambda h, f: models.foundation(h, f, "tiny"),
    "chronos-mini": lambda h, f: models.foundation(h, f, "mini"),
    "chronos-small": lambda h, f: models.foundation(h, f, "small"),
    "chronos-tiny-frozen": lambda h, f: models.foundation(h, f, "tiny", frozen=True),
    "chronos-mini-frozen": lambda h, f: models.foundation(h, f, "mini", frozen=True),
    "chronos-small-frozen": lambda h, f: models.foundation(h, f, "small", frozen=True),
}


def key(window: int, sensors: int, hot: bool, kind: str) -> str:
    return f"{kind}|{window}|{sensors}|{'hot' if hot else 'both'}"


def summarise(errors: pd.DataFrame, hours: pd.DataFrame, farm: str) -> tuple[pd.DataFrame, dict]:
    train = hours.train.to_numpy()
    out = {"train": train}
    kinds = {"temperature": [c for c in errors if c in catalog.machine(farm, "temperature")]}
    if len(kinds["temperature"]) < errors.shape[1]:
        kinds["all"] = list(errors)
    for kind, window, hot in itertools.product(kinds, WINDOWS, (False, True)):
        rule = alarm.Rule(window=window, hot_only=hot)
        scaled = alarm.scale(errors[kinds[kind]], train, rule)
        for sensors in SENSORS:
            out[key(window, sensors, hot, kind)] = alarm.strength(
                scaled, rule.but(sensors=sensors)
            ).astype("float16")
        size = scaled if hot else scaled.abs()
        top = size.fillna(-np.inf).to_numpy().argmax(axis=1)
        out[f"top|{kind}|{window}|{'hot' if hot else 'both'}"] = pd.Categorical(
            np.array(kinds[kind])[top]
        )
    low, high = errors[train].quantile(0.05), errors[train].quantile(0.95)
    inside = ((errors >= low) & (errors <= high)).where(errors.notna())
    temperature = kinds["temperature"]
    facts = {
        "error in the healthy year": float(errors.loc[train, temperature].abs().mean().mean()),
        "error in the window": float(errors.loc[~train, temperature].abs().mean().mean()),
        "bias in the window": float(errors.loc[~train, temperature].mean().mean()),
        "inside the 90% band in the window": float(inside.loc[~train, temperature].mean().mean()),
        "sensors": errors.shape[1],
    }
    return pd.DataFrame(out, index=hours.index), facts


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("part", choices=["tuning", "test"])
    ask.add_argument("methods")
    ask.add_argument("--share", default="1/1")
    ask.add_argument("--events", help="only these, separated by commas")
    given = ask.parse_args()
    if given.part == "test" and not Path("src/wind_turbine_early_fault/tuned.json").exists():
        sys.exit("the test is closed until the choices are written down (evals/tune.py)")
    table = split.part(given.part)
    mine, of = map(int, given.share.split("/"))
    chosen = sorted(table.event_id, key=lambda e: (table.farm[e], e))[mine - 1 :: of]
    if given.events:
        chosen = [e for e in table.event_id if str(e) in given.events.split(",")]
    for event, method in itertools.product(chosen, given.methods.split(",")):
        target = CACHE / method / f"{event}.parquet"
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        farm = table.farm[event]
        hours, rows = data.hourly(event)
        (CACHE / "rows").mkdir(exist_ok=True)
        rows.to_parquet(CACHE / "rows" / f"{event}.parquet", index=False)
        began = time.time()
        errors = MAKE[method](hours, farm)
        seconds = time.time() - began
        strengths, facts = summarise(errors, hours, farm)
        strengths.to_parquet(target, compression="zstd")
        facts |= {
            "event": int(event),
            "seconds": round(seconds, 2),
            "memory, GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
        }
        target.with_suffix(".json").write_text(json.dumps(facts, indent=1))
        print(method, event, farm, {k: round(v, 3) for k, v in facts.items()}, flush=True)


if __name__ == "__main__":
    main()
