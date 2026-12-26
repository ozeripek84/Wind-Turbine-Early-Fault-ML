"""A small service: the newest hours of one turbine in, alarms with their sensors out.

uv run turbine serve
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from wind_turbine_early_fault import alarm, catalog, models, product

MOST = 24 * 120


class Hour(BaseModel):
    model_config = ConfigDict(extra="forbid")
    time: datetime
    wind: float = Field(ge=0, le=60, allow_inf_nan=False, description="m/s")
    power: float = Field(ge=-0.2, le=1.3, allow_inf_nan=False, description="share of rated power")
    speed: float = Field(ge=0, le=3000, allow_inf_nan=False, description="rotor, rpm")
    outside: float = Field(ge=-50, le=60, allow_inf_nan=False, description="°C")
    readings: dict[str, float] = Field(description="sensors of the machine, by name")


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hours: list[Hour] = Field(min_length=1, max_length=MOST)


def create(folder: Path = product.FOLDER) -> FastAPI:
    ours = product.load(folder)
    farm, names = ours.about["farm"], catalog.CONTEXT[ours.about["farm"]]
    app = FastAPI(title="Early fault watch", description="A portfolio project, not for operation.")

    @app.get("/health")
    def health() -> dict:
        about = ours.about
        return {"status": "ok", "farm": farm, "rule": about["rule"]} | {
            "sensors": {s: catalog.describe(farm, s) for s in ours.boosters},
            "range": about["range"],
            "hours of history": models.RECENT,
        }

    @app.post("/watch")
    def watch(request: Request) -> dict:
        times = pd.DatetimeIndex([h.time.replace(tzinfo=None) for h in request.hours])
        if len(times) > 1 and not (np.diff(times) == np.timedelta64(1, "h")).all():
            raise HTTPException(422, "the hours must follow each other without a gap")
        unknown = {s for h in request.hours for s in h.readings} - set(ours.boosters)
        if unknown:
            raise HTTPException(422, f"unknown sensors: {', '.join(sorted(unknown)[:5])}")
        table = pd.DataFrame([h.readings for h in request.hours], index=times)
        table = table.reindex(columns=list(ours.boosters)).astype("float64")
        for name, sensor in names.items():
            table[sensor] = [getattr(h, name) for h in request.hours]
        scaled = ours.scaled(table)
        strengths = alarm.strength(scaled, ours.rule)
        last = None if np.isnan(strengths[-1]) else round(float(strengths[-1]), 3)
        odd = [
            name
            for name, (low, high) in ours.about["range"].items()
            if any(not low <= getattr(h, name) <= high for h in request.hours)
        ]
        return {
            "alarms": ours.alarms(table),
            "strength now": last,
            "limit": ours.rule.limit,
            "outside the training range": odd,
        }

    return app
