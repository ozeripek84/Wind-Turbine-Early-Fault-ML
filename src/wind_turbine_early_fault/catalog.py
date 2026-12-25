"""Which sensors describe the weather and the load, and which ones describe the machine."""

import re
from functools import cache

from wind_turbine_early_fault import data

# What the turbine is asked to do. The same four in every farm, so that a rule can travel.
CONTEXT = {
    "A": {"wind": "wind_speed_3", "power": "power_30", "speed": "sensor_52", "outside": "sensor_0"},
    "B": {
        "wind": "wind_speed_61",
        "power": "power_62",
        "speed": "sensor_25",
        "outside": "sensor_8",
    },
    "C": {
        "wind": "wind_speed_236",
        "power": "power_2",
        "speed": "sensor_144",
        "outside": "sensor_7",
    },
}
OUTSIDE = re.compile("ambient temperature|outside temperature|air pressure|cable load", re.I)
CONDITION = ("°C", "bar", "L", "%", "L/min", "l/h", "DL", "Pa", "m/s^2", "mG")
DIRECT_VOLTAGE = re.compile("battery|24 ?V|link volt", re.I)

# Parts that at least two farms measure, for the test whether a trained model can travel.
SHARED = {
    "gearbox oil": {"A": ["sensor_12"], "B": ["sensor_39"], "C": ["sensor_186", "sensor_187"]},
    "generator bearing": {"A": ["sensor_13", "sensor_14"], "B": ["sensor_32", "sensor_33"]},
    "generator winding": {
        "A": ["sensor_15", "sensor_16", "sensor_17"],
        "C": [f"sensor_{n}" for n in range(199, 205)],
    },
    "transformer": {
        "A": ["sensor_38", "sensor_39", "sensor_40"],
        "B": ["sensor_41", "sensor_43", "sensor_45"],
        "C": ["sensor_191", "sensor_192"],
    },
    "hydraulic oil": {"A": ["sensor_41"], "C": ["sensor_178", "sensor_179"]},
    "rotor bearing": {
        "B": ["sensor_51", "sensor_52"],
        "C": ["sensor_196", "sensor_197", "sensor_198"],
    },
}


@cache
def machine(farm: str, kind: str = "all") -> tuple[str, ...]:
    """Sensors of the machine's condition: "temperature" only, or "all" of them."""
    chosen = []
    for name, row in data.sensors(farm).iterrows():
        if name in CONTEXT[farm].values() or OUTSIDE.search(row.description):
            continue
        voltage = row.unit == "V" and DIRECT_VOLTAGE.search(row.description)
        if row.unit == "°C" or (kind == "all" and (row.unit in CONDITION or voltage)):
            chosen.append(name)
    return tuple(chosen)


def describe(farm: str, sensor: str) -> str:
    return re.sub(r"\s+", " ", data.sensors(farm).description[sensor]).strip()
