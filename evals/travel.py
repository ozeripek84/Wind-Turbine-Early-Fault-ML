"""Can a trained model travel? Learned on the turbines for choosing of one farm, used in another.

Only parts that both farms measure (catalog.SHARED), one sensor is enough for a suspicion, and as in
the chosen method every error is taken against the recent weeks (models.recent). Three ways for
every event of the test:
  own        trained on the turbine's own healthy year
  travelled  trained in the other farm; the turbine's own year only says how large its errors are
  cold       everything from the other farm, as on the first day of a new turbine

    uv run python evals/travel.py --share 1/4      # leaves cache/travel/<event>.parquet
"""

import argparse
import json

import common
import numpy as np
import pandas as pd

from wind_turbine_early_fault import alarm, catalog, data, models, product, split


def pooled(farm: str, part: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inputs, mean reading of the part, and turbine of the healthy years for choosing."""
    inputs, target, who = [], [], []
    events = split.part("tuning")
    for event in events[events.farm == farm].event_id:
        hours, _ = data.hourly(event)
        hours = hours[hours.train]
        inputs.append(models.context(hours, farm).to_numpy(dtype="float64"))
        target.append(hours[catalog.SHARED[part][farm]].mean(axis=1).to_numpy(dtype="float64"))
        who.append(np.full(len(hours), event))
    return np.vstack(inputs), np.concatenate(target), np.concatenate(who)


def learn(farm: str, part: str, rule: alarm.Rule):
    """The model of a farm, and how large its lasting errors are on a turbine it has not seen."""
    inputs, target, who = pooled(farm, part)
    known = np.isfinite(inputs).all(axis=1) & np.isfinite(target)
    errors = np.full(len(target), np.nan)
    turbine = data.events().turbine
    owner = np.array([turbine[e] for e in who])
    for one in np.unique(owner):
        held = known & (owner == one)
        model = models._boost(inputs, target, np.flatnonzero(known & (owner != one)), {})
        errors[held] = target[held] - model.predict(inputs[held])
    slow = pd.concat(
        [
            alarm.smooth(models.recent(pd.DataFrame({"e": errors[who == e]})), rule.window)
            for e in np.unique(who)
        ]
    ).e
    middle = slow.median()
    away = slow - middle
    size = (away if rule.hot_only else away.abs()).quantile(alarm.QUANTILE)
    return models._boost(inputs, target, np.flatnonzero(known), {}), middle, size


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("--share", default="1/1")
    mine, of = map(int, ask.parse_args().share.split("/"))
    choice = product.tuned()
    rule = alarm.Rule(window=choice["window"], sensors=1, hot_only=choice["side"] == "hot")
    events = split.part("test")
    folder = common.CACHE / "travel"
    folder.mkdir(parents=True, exist_ok=True)
    known = {}
    for event in sorted(events.event_id)[mine - 1 :: of]:
        home = events.farm[event]
        hours, rows = data.hourly(event)
        (common.CACHE / "rows").mkdir(exist_ok=True)
        rows.to_parquet(common.CACHE / "rows" / f"{event}.parquet", index=False)
        train = hours.train.to_numpy()
        inputs = models.context(hours, home).to_numpy(dtype="float64")
        ready = np.isfinite(inputs).all(axis=1)
        out, facts = {"train": train}, []
        for source in (f for f in data.FARMS if f != home):
            parts = [p for p, where in catalog.SHARED.items() if home in where and source in where]
            errors, cold = {}, {}
            for part in parts:
                if (source, part) not in known:
                    known[source, part] = learn(source, part, rule)
                model, middle, size = known[source, part]
                guess = np.where(ready, model.predict(inputs), np.nan)
                for sensor in catalog.SHARED[part][home]:
                    errors[sensor] = hours[sensor] - guess
                    cold[sensor] = (middle, size)
            errors = pd.DataFrame(errors)
            lasting = models.recent(errors)
            slow = alarm.smooth(lasting, rule.window)
            scaled = {
                "travelled": alarm.scale(lasting, train, rule),
                "cold": (slow - {s: v[0] for s, v in cold.items()})
                / {s: v[1] for s, v in cold.items()},
            }
            own = models.normal(hours, home, targets=list(errors))
            scaled["own"] = alarm.scale(models.recent(own), train, rule)
            for how, table in scaled.items():
                out[f"{source}|{how}"] = alarm.strength(table, rule).astype("float32")
            for how, table in {"own": own, "travelled": errors}.items():
                healthy = table[train]
                facts.append(
                    {"event": int(event), "home": home, "source": source, "how": how}
                    | {"error": float(healthy.abs().mean().mean())}
                    | {"error, centred": float((healthy - healthy.median()).abs().mean().mean())}
                )
        pd.DataFrame(out, index=hours.index).to_parquet(folder / f"{event}.parquet")
        (folder / f"{event}.json").write_text(json.dumps(facts))
        print(event, home, facts, flush=True)


if __name__ == "__main__":
    main()
