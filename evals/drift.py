"""How a model of normal behaviour ages. Healthy years only, one per turbine of the test.

Learned on the first six months, then judged month by month: never trained again, trained again
every month, or trained again when fewer than 80% of the readings lie inside the 90% band.

    uv run python evals/drift.py --share 1/4       # leaves cache/drift/<event>.json
"""

import argparse
import json

import common
import numpy as np

from wind_turbine_early_fault import alarm, catalog, data, models, product, split

MONTH, FIRST, FLOOR = 730, 6, 0.80  # hours, months, share inside the band


def psi(before: np.ndarray, now: np.ndarray, bins: int = 10) -> float:
    cuts = np.quantile(before, np.linspace(0, 1, bins + 1)[1:-1])
    a, b = (np.bincount(np.searchsorted(cuts, x), minlength=bins) / len(x) for x in (before, now))
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("--share", default="1/1")
    mine, of = map(int, ask.parse_args().share.split("/"))
    choice = product.tuned()
    rule = alarm.Rule(choice["window"], choice["at least"], hot_only=choice["side"] == "hot")
    events = split.part("test").sort_index().groupby("turbine").head(1)
    folder = common.CACHE / "drift"
    folder.mkdir(parents=True, exist_ok=True)
    for event in sorted(events.event_id)[mine - 1 :: of]:
        farm = events.farm[event]
        hours, _ = data.hourly(event)
        hours = hours[hours.train].copy()
        start = FIRST * MONTH
        hours["train"] = np.arange(len(hours)) < start
        targets = list(catalog.machine(farm, "temperature"))
        first = models.normal(hours, farm, targets=targets)
        targets = [t for t in targets if first[t].notna().any()]
        first, table = first[targets].astype("float64"), hours[targets].to_numpy(dtype="float64")
        low, high = first[hours.train].quantile(0.05), first[hours.train].quantile(0.95)
        inputs = models.context(hours, farm).to_numpy(dtype="float64")
        known = np.isfinite(inputs).all(axis=1)
        months = [
            np.arange(at, min(at + MONTH, len(hours))) for at in range(start, len(hours), MONTH)
        ]
        months = [m for m in months if len(m) > MONTH / 2]

        def again(until: int, rows: np.ndarray, table=table, inputs=inputs, known=known):
            learned = np.flatnonzero(known[:until])
            guess = [
                models._boost(inputs, table[:, i], learned, {}).predict(inputs[rows])
                for i in range(table.shape[1])
            ]
            return np.where(known[rows, None], table[rows] - np.array(guess).T, np.nan)

        monthly = first.copy()
        for month in months[1:]:
            monthly.iloc[month] = again(month[0], month)
        ruled, trainings, last = first.copy(), 0, start
        for before, month in zip(months, months[1:], strict=False):
            error = ruled.iloc[before]
            inside = ((error >= low) & (error <= high)).where(error.notna()).mean().mean()
            if inside < FLOOR:
                trainings, last = trainings + 1, month[0]
            if last > start:
                ruled.iloc[month] = again(last, month)
        found = {}
        for how, errors in {"never": first, "monthly": monthly, "ruled": ruled}.items():
            lasting = models.recent(errors)
            strengths = alarm.strength(alarm.scale(lasting, hours.train.to_numpy(), rule), rule)
            later = strengths.copy()
            later[:start] = np.nan
            found[how] = {
                "alarms": len(alarm.alarms(later, choice["limits"][farm])),
                "years": float(np.isfinite(later).sum() / 8766),
                "months": [
                    {
                        "error": float(errors.iloc[m].abs().mean().mean()),
                        "inside": float(
                            ((errors.iloc[m] >= low) & (errors.iloc[m] <= high))
                            .where(errors.iloc[m].notna())
                            .mean()
                            .mean()
                        ),
                    }
                    for m in months
                ],
            }
        outside = hours[catalog.CONTEXT[farm]["outside"]].to_numpy()
        wind = hours[catalog.CONTEXT[farm]["wind"]].to_numpy()
        found["psi"] = [
            {
                name: psi(x[:start][known[:start]], x[m][known[m]]) if known[m].any() else None
                for name, x in {"outside": outside, "wind": wind}.items()
            }
            for m in months
        ]
        found |= {"event": int(event), "farm": farm, "trainings": trainings}
        (folder / f"{event}.json").write_text(json.dumps(found))
        print(
            event, farm, trainings, {h: found[h]["alarms"] for h in ("never", "monthly", "ruled")}
        )


if __name__ == "__main__":
    main()
