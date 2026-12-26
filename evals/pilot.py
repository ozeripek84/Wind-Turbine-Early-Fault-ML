"""Every method, way of counting and alarm budget on the turbines for choosing. Never the test.

uv run python evals/pilot.py            # writes evals/results/pilot.json
"""

import json

import common
import pandas as pd

from wind_turbine_early_fault import judge, split

BUDGETS = (1, 2, 4, 8, 12, 24)


def main() -> pd.DataFrame:
    events, kept = split.part("tuning"), common.RESULTS / "pilot.json"
    found = json.loads(kept.read_text())["runs"] if kept.exists() else []
    methods = sorted(p.name for p in common.CACHE.iterdir() if p.name != "rows")
    for method in methods:
        if any(run["method"] == method for run in found):
            continue  # delete pilot.json to judge everything again
        whole = common.table(method, events[events.farm == "C"].event_id.iloc[0])
        for name in [c for c in whole if c.count("|") == 3 and not c.startswith("top")]:
            for budget in BUDGETS:
                limit = common.limits(method, events, name, budget)
                result = judge.summary(common.verdicts(method, events, name, limit))
                kind, window, sensors, side = name.split("|")
                found.append(
                    {"method": method, "sensors": kind, "window": int(window)}
                    | {"at least": int(sensors), "side": side, "budget": budget}
                    | {f"limit {farm}": round(v, 3) for farm, v in limit.items()}
                    | {k: round(v, 4) for k, v in result.items()}
                )
        print(method, "done", flush=True)
    table = pd.DataFrame(found)
    common.save("pilot", {"runs": table.to_dict("records")})
    return table


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 40)
    table = main()
    best = table.sort_values("care", ascending=False).groupby("method").head(3)
    print(best.to_string())
