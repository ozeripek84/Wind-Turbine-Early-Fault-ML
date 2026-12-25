"""What a rule does with the strengths of one event: verdicts for the CARE score, and alarms."""

import numpy as np
import pandas as pd

from wind_turbine_early_fault import alarm, care

DAY = np.timedelta64(1, "D")


def known_at(hours: pd.DatetimeIndex, delay: int) -> pd.DatetimeIndex:
    """When the verdict on each hour is known: at its end, or at midnight for a daily batch."""
    return hours + pd.Timedelta(hours=1) if delay == 1 else hours.floor("D") + pd.Timedelta(days=1)


def event(
    strengths: pd.Series, limit: float, rows: pd.DataFrame, about: pd.Series, delay: int = 1
) -> dict:
    """One event, from its prediction window only. `strengths` starts where the window starts."""
    hours = strengths.index
    suspicious = pd.Series(strengths.to_numpy() > limit, index=hours + pd.Timedelta(hours=delay))
    verdict = suspicious.reindex(rows.time_stamp.dt.floor("h"), fill_value=False).to_numpy()
    # The publisher's code counts only status 0 as normal, and in farm A every row.
    normal = (rows.status_type_id == 0).to_numpy() | (about.farm == "A")
    parts = care.event(
        rows.time_stamp, verdict, normal, about.event_start, about.event_end, about.fault
    )
    times = known_at(hours, delay)[alarm.alarms(strengths.to_numpy(), limit)]
    early = times[times <= about.event_end]
    length = (rows.time_stamp.max() - rows.time_stamp.min()) / DAY
    return parts | {
        "fault": bool(about.fault),
        "farm": about.farm,
        "turbine": about.turbine,
        "caught": bool(about.fault and len(early)),
        "days ahead": float((about.event_end - early[0]) / DAY)
        if about.fault and len(early)
        else np.nan,
        "false alarms": 0 if about.fault else len(times),
        "days watched": 0.0 if about.fault else float(length),
    }


def summary(table: pd.DataFrame) -> dict:
    """The score of the data set, and the same in the words of the people who send the boat."""
    calm, faults = table[~table.fault], table[table.fault]
    years = calm["days watched"].sum() / 365.25
    return care.score(table) | {
        "faults": int(len(faults)),
        "caught": int(faults.caught.sum()),
        "caught a day ahead": int((faults["days ahead"] >= 1).sum()),
        "median days ahead": float(faults["days ahead"].median()),
        "mean days ahead": float(faults["days ahead"].mean()),
        "false alarms": int(calm["false alarms"].sum()),
        "calm windows with an alarm": int((calm["false alarms"] > 0).sum()),
        "calm windows": int(len(calm)),
        "turbine years watched": float(years),
        "false alarms per turbine year": float(calm["false alarms"].sum() / years),
    }


def load(series: list[pd.Series], limit: float) -> float:
    """Alarms per turbine year in healthy years, on hours the method has not learned from."""
    count = sum(len(alarm.alarms(s.to_numpy(), limit)) for s in series)
    return count / (sum(s.notna().sum() for s in series) / 8766)


def limit_for(series: list[pd.Series], budget: float) -> float:
    """The lowest limit that raises at most `budget` alarms per turbine year. No fault label."""
    low, high = 0.2, 50.0
    for _ in range(24):
        middle = (low * high) ** 0.5
        low, high = (middle, high) if load(series, middle) > budget else (low, middle)
    return high
