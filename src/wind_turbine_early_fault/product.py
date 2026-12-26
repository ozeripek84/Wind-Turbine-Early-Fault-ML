"""The shipped thing: learn one turbine's healthy year, then watch it and name the sensors."""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from wind_turbine_early_fault import alarm, catalog, judge, models

FOLDER = Path("models")
TUNED = Path(__file__).with_name("tuned.json")
METHOD = "normal"


def tuned(method: str = METHOD) -> dict:
    return json.loads(TUNED.read_text())["methods"][method]


def forbidden(columns) -> list[str]:
    """Columns that already contain the answer: the turbine's status, and anything unknown."""
    allowed = {f"{c}{m}" for c in catalog.CONTEXT["A"] for m in ("", "_3h", "_12h")}
    return [c for c in columns if c not in allowed]


@dataclass
class Watch:
    about: dict
    boosters: dict[str, lgb.Booster]

    @property
    def rule(self) -> alarm.Rule:
        return alarm.Rule(**self.about["rule"])

    def expected(self, hours: pd.DataFrame) -> pd.DataFrame:
        inputs = models.context(hours, self.about["farm"])[self.about["inputs"]]
        known = inputs.notna().all(axis=1).to_numpy()
        out = np.full((len(hours), len(self.boosters)), np.nan)
        if known.any():
            table = inputs.to_numpy()[known]
            for i, booster in enumerate(self.boosters.values()):
                out[known, i] = booster.predict(table)
        return pd.DataFrame(out, index=hours.index, columns=list(self.boosters))

    def scaled(self, hours: pd.DataFrame) -> pd.DataFrame:
        """Needs the five weeks before the hours that matter (models.recent)."""
        errors = models.recent(hours[list(self.boosters)] - self.expected(hours))
        sizes = pd.DataFrame(self.about["sizes"]).T
        return (alarm.smooth(errors, self.rule.window) - sizes["middle"]) / sizes["size"]

    def alarms(self, hours: pd.DataFrame, top: int = 3) -> list[dict]:
        """Every alarm with the hour at which it is known, and the sensors that carried it."""
        scaled = self.scaled(hours)
        strengths = alarm.strength(scaled, self.rule)
        found = []
        for hour in alarm.alarms(strengths, self.rule.limit):
            carried = alarm.blame(scaled, hour).head(top)
            found.append(
                {
                    "time": str(judge.known_at(hours.index[[hour]], 1)[0]),
                    "sensors": [
                        {
                            "sensor": name,
                            "what": catalog.describe(self.about["farm"], name),
                            "times the healthy limit": round(float(value), 2),
                        }
                        for name, value in carried.items()
                    ],
                }
            )
        return found


def train(hours: pd.DataFrame, farm: str, choice: dict | None = None) -> Watch:
    choice = choice or tuned()
    healthy = hours[hours.train.astype(bool)]
    errors = models.recent(models.normal(healthy, farm, kind=choice["sensors"]))
    errors = errors.loc[:, errors.notna().any()]
    rule = alarm.Rule(
        window=choice["window"],
        sensors=choice["at least"],
        limit=choice["limits"][farm],
        hot_only=choice["side"] == "hot",
    )
    slow = alarm.smooth(errors, rule.window)
    middle = slow.median()
    away = slow - middle
    size = (away if rule.hot_only else away.abs()).quantile(alarm.QUANTILE)
    keep = [c for c in errors if size[c] > 1e-6]
    inputs = models.context(healthy, farm)
    if forbidden(inputs):
        raise ValueError(f"these columns know the answer: {forbidden(inputs)}")
    known = np.flatnonzero(inputs.notna().all(axis=1))
    table = inputs.to_numpy()
    boosters = {
        c: models._boost(table, healthy[c].to_numpy(dtype="float64"), known, {}) for c in keep
    }
    about = {
        "farm": farm,
        "inputs": list(inputs),
        "rule": rule.dict(),
        "sizes": {c: {"middle": float(middle[c]), "size": float(size[c])} for c in keep},
        "range": {
            c: [float(v) for v in healthy[catalog.CONTEXT[farm][c]].agg(["min", "max"])]
            for c in catalog.CONTEXT[farm]
        },
        "healthy hours": int(len(known)),
        "healthy alarms": len(
            alarm.alarms(alarm.strength((slow[keep] - middle[keep]) / size[keep], rule), rule.limit)
        ),
    }
    return Watch(about, boosters)


def save(watch: Watch, folder: Path = FOLDER) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    content = watch.about | {"trees": {c: b.model_to_string() for c, b in watch.boosters.items()}}
    (folder / "watch.json").write_text(json.dumps(content))


def load(folder: Path = FOLDER) -> Watch:
    content = json.loads((folder / "watch.json").read_text())
    trees = content.pop("trees")
    return Watch(content, {c: lgb.Booster(model_str=text) for c, text in trees.items()})
