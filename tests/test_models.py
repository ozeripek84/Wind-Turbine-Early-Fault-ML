"""The three methods on an invented turbine whose bearing follows its load."""

import numpy as np
import pandas as pd
import pytest

from wind_turbine_early_fault import judge, models


def test_the_normal_behaviour_model_sees_the_hot_bearing(turbine):
    errors = models.normal(turbine, "A").sensor_14
    healthy = errors[turbine.train]
    assert healthy.notna().all() and healthy.abs().mean() < 1.5
    assert errors.iloc[-240:].mean() > 10


def test_errors_of_the_healthy_year_come_from_models_that_did_not_see_the_hour(turbine):
    before = models.normal(turbine, "A").sensor_14
    turbine.iloc[100, turbine.columns.get_loc("sensor_14")] += 500
    after = models.normal(turbine, "A").sensor_14
    assert after.iloc[100] - before.iloc[100] == pytest.approx(500, abs=1)


@pytest.mark.parametrize("frozen", [False, True])
def test_the_foundation_model_never_receives_the_day_it_predicts(turbine, frozen):
    seen = []

    def predict(items):
        seen.extend(items)
        return [np.repeat(i["target"][:, None, -24:], 3, axis=1) for i in items]

    errors = models.foundation(turbine, "A", frozen=frozen, predict=predict)
    first = 19  # the turbine's record starts at five in the morning
    table = turbine.sensor_14.to_numpy()[first:]
    judged = np.flatnonzero(errors.sensor_14.notna().to_numpy()) - first
    days = sorted(set(judged // 24))
    healthy = turbine.train.iloc[first:].sum() // 24
    assert len(seen) == len({*days}) or frozen
    for item in seen:
        past = item["target"][0]
        end = np.flatnonzero(table == past[-1])[0] + 1
        assert end % 24 == 0
        assert not frozen or end <= healthy * 24
        assert item["future_covariates"]["wind"].shape == (24,)
        start = np.flatnonzero(
            turbine.wind_speed_3.to_numpy()[first:] == item["future_covariates"]["wind"][0]
        )[0]
        assert start >= end


def test_a_daily_batch_speaks_at_midnight():
    hours = pd.DatetimeIndex(["2023-01-01 00:00", "2023-01-01 23:00"])
    assert list(judge.known_at(hours, 24)) == [pd.Timestamp("2023-01-02")] * 2
    assert judge.known_at(hours, 1)[0] == pd.Timestamp("2023-01-01 01:00")


def test_an_alarm_is_never_dated_before_the_hours_that_caused_it():
    hours = pd.date_range("2023-01-01", periods=24 * 10, freq="h")
    strengths = pd.Series(np.where(np.arange(240) >= 100, 3.0, 0.0), index=hours)
    rows = pd.DataFrame({"time_stamp": pd.date_range("2023-01-01", periods=1440, freq="10min")})
    rows["status_type_id"] = 0
    about = pd.Series(
        {
            "farm": "B",
            "turbine": "B1",
            "fault": True,
            "event_start": hours[72],
            "event_end": hours[239],
        }
    )
    got = judge.event(strengths, 1.5, rows, about)
    # suspicious from hour 100, twelve hours needed, known when hour 111 is over
    assert got["days ahead"] == pytest.approx((239 - 112) / 24)
    assert got["caught"] and got["detected"] and got["false alarms"] == 0
    assert judge.event(strengths, 1.5, rows, about, delay=24)["days ahead"] < got["days ahead"]


def test_the_limit_keeps_the_budget():
    draw = np.random.default_rng(1)
    years = [
        pd.Series(pd.Series(draw.normal(size=8766)).rolling(24, min_periods=1).mean() * 5)
        for _ in range(4)
    ]
    limit = judge.limit_for(years, 2.0)
    assert judge.load(years, limit) <= 2.0 < judge.load(years, limit * 0.8)


def test_a_step_long_ago_is_forgotten_and_a_new_one_is_not():
    errors = pd.DataFrame({"a": np.zeros(24 * 100)})
    errors.iloc[24 * 40 :] = 5.0
    left = models.recent(errors).a
    assert left.iloc[24 * 41] == 5 and left.iloc[-1] == 0
    changed = errors.copy()
    changed.iloc[24 * 60 :] += 1
    assert models.recent(changed).a.iloc[: 24 * 60].equals(left.iloc[: 24 * 60])
