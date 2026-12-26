"""One fault from the turbines for choosing, for the chart, and the small model for the browser.

uv run python evals/example.py         # writes evals/results/example.json and web/model.json
"""

import json

import common
import numpy as np
import pandas as pd

from wind_turbine_early_fault import alarm, data, models, product, webmodel

EVENT, BEARING, BUDGET = 40, "sensor_14", 8


def main() -> None:
    about = data.events().loc[EVENT]
    hours, _ = data.hourly(EVENT)
    ours = product.train(hours, about.farm)
    begin = int(np.flatnonzero(~hours.train)[0]) - models.RECENT - 7 * 24
    table = hours.iloc[begin:]
    scaled = ours.scaled(table)
    expected = ours.expected(table)[BEARING]
    later = (~table.train).to_numpy() & (table.index <= about.event_end)
    days = (about.event_end - table.index[later]) / pd.Timedelta(days=1)

    # one bearing against its healthy year: the limit of the pilot for this way of counting
    runs = json.loads((common.RESULTS / "pilot.json").read_text())["runs"]
    way = {"method": "normal", "sensors": "temperature", "window": 24, "at least": 1}
    way |= {"side": "both", "budget": BUDGET}
    limit = next(r["limit A"] for r in runs if way.items() <= r.items())
    small = webmodel.train(hours, about.farm, BEARING, 24, limit)
    webmodel.save(small | {"source": webmodel.SOURCE})
    errors = models.normal(hours, about.farm, targets=[BEARING])
    train = hours.train.to_numpy()
    alone = alarm.strength(alarm.scale(errors, train, alarm.Rule()), alarm.Rule())
    window = hours.index[~train]
    first = window[alarm.alarms(alone[~train], limit)[0]] + pd.Timedelta(hours=1)

    round_ = lambda values, n=2: [None if v != v else round(float(v), n) for v in values]  # noqa: E731
    found = ours.alarms(table)
    common.save(
        "example",
        {
            "event": EVENT,
            "turbine": about.turbine,
            "what": about.event_description,
            "limit": ours.rule.limit,
            "alarms": [
                a
                | {
                    "days before": (about.event_end - pd.Timestamp(a["time"])).total_seconds()
                    / 86400
                }
                for a in found
                if str(window[0]) < a["time"] <= str(about.event_end)
            ],
            "days before": round_(days, 3),
            "strength": round_(alarm.strength(scaled, ours.rule)[later]),
            "bearing": round_(table[BEARING][later], 1),
            "bearing, expected": round_(expected[later], 1),
            "product": {
                "sensors": len(ours.boosters),
                "healthy alarms": ours.about["healthy alarms"],
            },
            "browser": {
                "sensor": small["sensor"],
                "limit": limit,
                "mean error": small["mean_error"],
                "days before": (about.event_end - first).total_seconds() / 86400,
                "alarms in the healthy year": len(alarm.alarms(alone[train], limit)),
                "size, KB": webmodel.FILE.stat().st_size / 1000,
            },
        },
    )


if __name__ == "__main__":
    main()
