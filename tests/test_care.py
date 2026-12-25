import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wind_turbine_early_fault import care

GOLDEN = json.loads(Path(__file__).with_name("care_golden.json").read_text())


def bits(text: str) -> np.ndarray:
    return np.array(list(text)) == "1"


def ours(case: dict) -> dict:
    time = pd.Series(pd.date_range("2023-01-01", periods=case["n"], freq="10min"))
    start, end = time[case["start"]], time[case["end"]]
    alarm, normal = bits(case["alarm"]), bits(case["normal"])
    return care.event(time, alarm, normal, start, end, case["fault"]) | {"fault": case["fault"]}


@pytest.mark.parametrize("case", GOLDEN["cases"])
def test_each_event_is_scored_as_the_publisher_scores_it(case):
    got = ours(case)
    assert got["detected"] == case["detected"]
    assert got["accuracy"] == pytest.approx(case["accuracy"], abs=1e-12)
    for part in ("coverage", "earliness"):
        if case[part] is not None:
            assert got[part] == pytest.approx(case[part], abs=1e-12)


def test_the_total_is_the_publishers_total():
    got = care.score(pd.DataFrame([ours(c) for c in GOLDEN["cases"]]))
    assert got["reliability"] == pytest.approx(GOLDEN["reliability"], abs=1e-12)
    assert got["care"] == pytest.approx(GOLDEN["care"], abs=1e-12)


def test_silence_scores_zero_and_constant_alarm_scores_its_accuracy():
    quiet = [ours(c | {"alarm": "0" * c["n"]}) for c in GOLDEN["cases"]]
    loud = [ours(c | {"alarm": "1" * c["n"]}) for c in GOLDEN["cases"]]
    assert care.score(pd.DataFrame(quiet))["care"] == 0
    assert care.score(pd.DataFrame(loud))["care"] == 0
