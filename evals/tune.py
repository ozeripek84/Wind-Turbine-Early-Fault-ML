"""Chooses one way of counting per method, from evals/results/pilot.json, by the rule of the plan.

quiet  the budget is BUDGET alarms per healthy turbine year for everybody; the choice is the one
       that announces most faults a day ahead, then fewest false alarms, then the CARE score
care   any budget; the highest CARE score, for the comparison with published results

uv run python evals/tune.py            # writes src/wind_turbine_early_fault/tuned.json
"""

import json

import common
import pandas as pd

from wind_turbine_early_fault import product

BUDGET = 2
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
    here = table[table.budget == BUDGET]
    return pick(here, ["caught a day ahead", "false alarms", "care"], [False, True, False])


def main() -> None:
    runs = pd.DataFrame(json.loads((common.RESULTS / "pilot.json").read_text())["runs"])
    chosen = {"budget": BUDGET, "methods": {}, "care": {}}
    for family, members in FAMILIES.items():
        table = runs[runs.method.isin(members)]
        chosen["methods"][family] = quiet(table)
        chosen["care"][family] = pick(table, ["care"], [False])
    product.TUNED.write_text(json.dumps(chosen, indent=1) + "\n")
    print(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    main()
