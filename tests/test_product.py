import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from wind_turbine_early_fault import catalog, models, product, service

CHOICE = {
    "sensors": "temperature",
    "window": 24,
    "at least": 1,
    "side": "both",
    "limits": {"A": 1.5},
}


@pytest.fixture
def watch(turbine, monkeypatch):
    monkeypatch.setattr(catalog, "describe", lambda farm, sensor: f"about {sensor}")
    return product.train(turbine, "A", CHOICE)


def test_the_hot_bearing_is_announced_and_named(watch, turbine):
    later = turbine[~turbine.train]
    found = watch.alarms(later)
    assert len(found) == 1
    began = turbine.index[-240]
    assert began < pd.Timestamp(found[0]["time"]) < began + pd.Timedelta(days=2)
    assert found[0]["sensors"][0]["what"] == "about sensor_14"
    assert watch.alarms(later.iloc[:-240]) == []


def test_saved_and_loaded_is_the_same(watch, turbine, tmp_path):
    product.save(watch, tmp_path)
    again = product.load(tmp_path)
    np.testing.assert_array_equal(again.scaled(turbine), watch.scaled(turbine))


def test_training_stops_at_a_column_that_knows_the_answer(turbine, monkeypatch):
    whole = models.context
    monkeypatch.setattr(
        models, "context", lambda h, farm: whole(h, farm).assign(stopped=h["stopped"])
    )
    with pytest.raises(ValueError, match="know the answer.*stopped"):
        product.train(turbine, "A", CHOICE)


def ask(turbine, hours):
    return [
        {
            "time": str(time),
            "wind": max(0.0, float(row.wind_speed_3)),
            "power": float(row.power_30),
            "speed": float(row.sensor_52),
            "outside": float(row.sensor_0),
            "readings": {"sensor_14": float(row.sensor_14)},
        }
        for time, row in turbine.tail(hours).iterrows()
    ]


def test_the_service(watch, turbine, tmp_path):
    product.save(watch, tmp_path)
    client = TestClient(service.create(tmp_path))
    assert client.get("/health").json()["sensors"] == {"sensor_14": "about sensor_14"}
    hours = ask(turbine, 24 * 45)  # five weeks of history and the days that matter
    answer = client.post("/watch", json={"hours": hours}).json()
    assert len(answer["alarms"]) == 1 and answer["strength now"] > answer["limit"]
    assert client.post("/watch", json={"hours": hours[:1] + hours[2:]}).status_code == 422
    odd = json.loads(json.dumps(hours))
    odd[0]["wind"] = -5
    assert client.post("/watch", json={"hours": odd}).status_code == 422
    odd[0]["wind"] = 55
    assert client.post("/watch", json={"hours": odd}).json()["outside the training range"] == [
        "wind"
    ]
    odd[0]["readings"] = {"sensor_99": 1}
    assert client.post("/watch", json={"hours": odd}).status_code == 422
