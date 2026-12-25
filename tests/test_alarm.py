import numpy as np
import pandas as pd

from wind_turbine_early_fault import alarm


def test_one_odd_hour_is_not_an_alarm_and_twelve_are():
    strength = np.zeros(300)
    strength[50] = 99
    assert alarm.alarms(strength, 1.5) == []
    strength[100:112] = 2
    assert alarm.alarms(strength, 1.5) == [111]


def test_a_stop_freezes_the_counter():
    strength = np.zeros(300)
    strength[100:106] = 2
    strength[106:150] = np.nan
    strength[150:156] = 2
    assert alarm.alarms(strength, 1.5) == [155]


def test_one_visit_answers_a_week():
    strength = np.zeros(1000)
    for start in (100, 200, 500):
        strength[start : start + 20] = 2
    assert alarm.alarms(strength, 1.5) == [111, 511]


def test_a_lasting_deviation_is_one_alarm():
    assert len(alarm.alarms(np.full(2000, 3.0), 1.5)) == 1


def test_scale_is_one_at_the_largest_percent_of_the_healthy_year():
    draw = np.random.default_rng(0)
    errors = pd.DataFrame({"a": draw.normal(3, 1, 9000), "b": draw.normal(0, 50, 9000)})
    train = np.arange(9000) < 8000
    scaled = alarm.scale(errors, train, alarm.Rule(window=24))
    share = (scaled[train].abs() > 1).mean()
    assert share.between(0.008, 0.012).all()


def test_strength_counts_sensors():
    scaled = pd.DataFrame([[3.0, 1.0, -2.0], [np.nan] * 3, [0.5, np.nan, np.nan]])
    one = alarm.strength(scaled, alarm.Rule(sensors=1))
    two = alarm.strength(scaled, alarm.Rule(sensors=2))
    assert one[0] == 3 and two[0] == 2 and np.isnan(one[1]) and one[2] == 0.5
    assert not two[2] > 0  # one sensor alone can never make two
    assert alarm.strength(scaled, alarm.Rule(sensors=2, hot_only=True))[0] == 1
