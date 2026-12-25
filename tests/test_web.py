"""The model in the browser gives the same numbers as Python."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wind_turbine_early_fault import webmodel

SCRIPT = Path(__file__).parents[1] / "web" / "model.js"


@pytest.fixture(params=["invented", "shipped"])
def model(request, turbine, tmp_path):
    if request.param == "shipped":
        if not webmodel.FILE.exists():
            pytest.skip("web/model.json is not there yet")
        return webmodel.load(), webmodel.FILE
    file = tmp_path / "model.json"
    ours = webmodel.train(turbine, "A", "sensor_14", 24, 1.5)
    file.write_text(json.dumps(ours))
    return ours, file


def run(file, body: str, given=None):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    code = f"""import * as m from "{SCRIPT.as_uri()}";import fs from "fs";
      const model = JSON.parse(fs.readFileSync({json.dumps(str(file))}));
      const input = JSON.parse(fs.readFileSync(0));
      console.log(JSON.stringify({body}));"""
    done = subprocess.run(
        ["node", "--input-type=module", "-e", code],
        input=json.dumps(given),
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def compare(mine: dict, theirs: dict) -> None:
    assert mine["alarm"] == theirs["alarm"]
    for name in ("expected", "strength", "level"):
        ours, others = ([h[name] for h in side["hours"]] for side in (mine, theirs))
        np.testing.assert_allclose(others, ours, rtol=0, atol=1e-9)


@pytest.mark.parametrize("hot", [0, 6, 25])
def test_javascript_and_python_agree(model, hot):
    ours, file = model
    draw = np.random.default_rng(hot)
    limits = dict(ours["limits"].items())
    hours = [
        {k: float(draw.uniform(low, high)) for k, (low, _, high) in limits.items()}
        for _ in range(400)
    ]
    for hour in hours[200:]:
        hour["measured"] += hot
    compare(webmodel.watch(ours, hours), run(file, "m.watch(model, input)", hours))


def test_the_invented_weather_is_the_same_in_both_and_drift_raises_the_alarm(model):
    ours, file = model
    ask = "m.invent(model, {drift: input, from: 5, days: 30})"
    calm, ill = (run(file, ask, drift) for drift in (0, 2))
    assert webmodel.watch(ours, calm)["alarm"] is None
    found = webmodel.watch(ours, ill)
    compare(found, run(file, "m.watch(model, input)", ill))
    assert found["alarm"] > 5 * 24


def test_what_lies_outside_the_training_range_is_named(model):
    ours, file = model
    hour = {k: middle for k, (_, middle, _) in ours["limits"].items()}
    odd = hour | {"wind": ours["limits"]["wind"][2] + 1}
    assert run(file, "input.map((h) => m.outside(model, h))", [hour, odd]) == [[], ["wind"]]
