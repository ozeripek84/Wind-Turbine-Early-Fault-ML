from wind_turbine_early_fault import data, split

TUNING = ("A10", "A13", "B12", "B5", "B6", "C13", "C14", "C16", "C2", "C23", "C38", "C43", "C5")
TUNING += ("C50", "C55", "C56")


def test_no_turbine_is_on_both_sides(monkeypatch, listed):
    assert split.tuning_turbines() == TUNING
    tuning, test = split.part("tuning"), split.part("test")
    assert not set(tuning.turbine) & set(test.turbine)
    assert len(tuning) + len(test) == len(data.events()) == 95
    assert tuning.fault.sum() == 17 and test.fault.sum() == 28
