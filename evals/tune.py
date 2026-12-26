"""Chooses one way of counting per method, by the rule of the plan (after evals/pilot.py).

quiet  at most MOST false alarms in the calm windows (about one turbine year); the choice is the
       one that announces most faults a day ahead, then fewest false alarms, then the CARE score
care   any budget; the highest CARE score, for the comparison with published results

uv run python evals/tune.py            # writes src/wind_turbine_early_fault/tuned.json
"""

import json

import pandas as pd
import pilot

from wind_turbine_early_fault import product

MOST = 5
FAMILIES = {
    "threshold": ["threshold", "threshold-outside", "threshold-recent"],
    "normal": ["normal", "normal-others", "normal-recent"],
    "foundation": ["chronos-mini", "chronos-mini-frozen", "chronos-small"],
}
KEEP = ["method", "sensors", "window", "at least", "side", "budget"]


def pick(table: pd.DataFrame, by: list[str], up: list[bool]) -> dict:
    row = table.sort_values(by, ascending=up, kind="stable").iloc[0]
    found = {k: row[k] if isinstance(row[k], str) else int(row[k]) for k in KEEP}
    seen = ["caught", "caught a day ahead", "false alarms", "care"]
    return (
        found
        | {"limits": {farm: float(row[f"limit {farm}"]) for farm in "ABC"}}
        | {"on the turbines for choosing": {k: float(row[k]) for k in seen}}
    )


def quiet(table: pd.DataFrame) -> dict:
    here = table[table["false alarms"] <= MOST]
    return pick(here, ["caught a day ahead", "false alarms", "care"], [False, True, False])


def main() -> None:
    runs = pilot.main()
    chosen = {"most false alarms": MOST, "methods": {}, "care": {}}
    for family, members in FAMILIES.items():
        table = runs[runs.method.isin(members)]
        chosen["methods"][family] = quiet(table)
        chosen["care"][family] = pick(table, ["care"], [False])
    product.TUNED.write_text(json.dumps(chosen, indent=1) + "\n")
    print(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    main()
