"""The tests need no download: the list of events is written here without dates or descriptions."""

import numpy as np
import pandas as pd
import pytest

from wind_turbine_early_fault import catalog, data, split

# farm: turbine: (faults, normal events), counted from event_info.csv of version 6
LISTED = {
    "A": {0: (3, 2), 10: (3, 2), 11: (1, 3), 13: (2, 2), 21: (3, 1)},
    "B": {0: (0, 1), 2: (0, 1), 5: (0, 1), 6: (1, 1), 7: (1, 1), 11: (1, 1), 12: (1, 1)}
    | {13: (1, 1), 14: (1, 1)},
    "C": {2: (1, 1), 5: (0, 1), 12: (2, 1), 13: (0, 1), 14: (0, 1), 15: (1, 1), 16: (2, 2)}
    | {21: (1, 1), 23: (1, 2), 32: (1, 1), 33: (1, 1), 34: (2, 2), 35: (2, 2), 38: (1, 1)}
    | {42: (1, 1), 43: (2, 2), 44: (1, 1), 50: (1, 1), 52: (2, 2), 53: (3, 3), 55: (1, 2)}
    | {56: (1, 1)},
}


@pytest.fixture
def listed(monkeypatch):
    rows = [
        {"farm": farm, "turbine": f"{farm}{turbine}", "fault": fault}
        for farm, turbines in LISTED.items()
        for turbine, counts in turbines.items()
        for fault, count in zip((True, False), counts, strict=True)
        for _ in range(count)
    ]
    monkeypatch.setattr(data, "events", lambda: pd.DataFrame(rows))
    split.tuning_turbines.cache_clear()
    yield
    split.tuning_turbines.cache_clear()


@pytest.fixture
def turbine(monkeypatch):
    draw = np.random.default_rng(3)
    hours = pd.date_range("2022-01-01 05:00", periods=24 * 230, freq="h", name="hour")
    n = len(hours)
    wind = 8 + 4 * np.sin(np.arange(n) / 37) + draw.normal(0, 1, n)
    power = np.clip((wind - 3) / 9, 0, 1)
    outside = 12 + 8 * np.sin(np.arange(n) / 24 * 2 * np.pi)
    bearing = 25 + 0.5 * outside + 30 * power + draw.normal(0, 0.5, n)
    bearing[-240:] += 12  # ten days before the end it runs hot
    table = pd.DataFrame(
        {
            "wind_speed_3": wind,
            "power_30": power,
            "sensor_52": 14 * power,
            "sensor_0": outside,
            "sensor_14": bearing,
        },
        index=hours,
    ).astype("float32")
    table["train"] = np.arange(n) < 24 * 200
    table["stopped"] = 0.0
    monkeypatch.setattr(catalog, "machine", lambda farm, kind="all": ("sensor_14",))
    return table
