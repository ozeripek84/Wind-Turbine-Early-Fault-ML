"""From hourly errors to alarms: a lasting deviation, not a single odd reading.

1. The error of each sensor is averaged over `window` hours.
2. It is divided by what the healthy year showed: 1 is the size that only 1% of the healthy hours
   reached. That makes sensors, turbines and farms comparable.
3. An hour is suspicious when at least `sensors` of them are above `limit`.
4. A counter goes up in a suspicious hour and down in a calm one, and stands still while the
   turbine is stopped. At twelve hours it raises an alarm.
5. After an alarm there is silence until the counter is back at zero and a week has passed: one
   visit answers all of it.
"""

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

HOLD = 12
SILENCE = 7 * 24
QUANTILE = 0.99


@dataclass(frozen=True)
class Rule:
    window: int = 24
    sensors: int = 1
    limit: float = 1.5
    hot_only: bool = False

    def but(self, **changes) -> "Rule":
        return replace(self, **changes)

    dict = asdict


def smooth(errors: pd.DataFrame, window: int) -> pd.DataFrame:
    return errors.rolling(window, min_periods=max(1, window // 3)).mean()


def scale(errors: pd.DataFrame, train: np.ndarray, rule: Rule) -> pd.DataFrame:
    """Deviation of every sensor in units of the largest 1% of the healthy year."""
    slow = smooth(errors, rule.window)
    healthy = slow[train]
    middle = healthy.median()
    away = healthy - middle
    size = (away if rule.hot_only else away.abs()).quantile(QUANTILE)
    size = size.where(size > 1e-6)
    return (slow - middle) / size


def strength(scaled: pd.DataFrame, rule: Rule) -> np.ndarray:
    """The limit at which each hour would stop to be suspicious; nan when nothing was read."""
    values = scaled.to_numpy(dtype="float64")
    if not rule.hot_only:
        values = np.abs(values)
    empty = np.isnan(values).all(axis=1)
    values = np.where(np.isnan(values), -np.inf, values)
    place = values.shape[1] - rule.sensors
    out = np.partition(values, place, axis=1)[:, place]
    return np.where(empty, np.nan, out)


def alarms(strengths: np.ndarray, limit: float) -> list[int]:
    """Positions of the hours at which an alarm is raised."""
    level, armed, last, raised = 0, True, -SILENCE, []
    with np.errstate(invalid="ignore"):
        step = np.where(np.isnan(strengths), 0, np.where(strengths > limit, 1, -1))
    for hour, change in enumerate(step.tolist()):
        level += change
        if level <= 0:
            level, armed = 0, True
        elif level > 10 * HOLD:
            level = 10 * HOLD
        if level >= HOLD and armed and hour - last >= SILENCE:
            raised.append(hour)
            armed, last = False, hour
    return raised


def blame(scaled: pd.DataFrame, until: int, hours: int = 24) -> pd.Series:
    """Which sensors carried the deviation in the hours before an alarm."""
    recent = scaled.iloc[max(0, until - hours + 1) : until + 1]
    return recent.mean().sort_values(key=np.abs, ascending=False)
