"""The tests need no download: the list of events is written here without dates or descriptions."""

import pandas as pd
import pytest

from wind_turbine_early_fault import data, split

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
