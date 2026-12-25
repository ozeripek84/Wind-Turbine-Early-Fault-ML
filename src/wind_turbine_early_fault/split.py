"""Which turbines are for choosing and which ones are for the test.

Whole turbines, never single events: the publisher shifted the dates of every event on its own,
so two events of one turbine may cover the same weeks. A10 and B6 were opened while the reader
was written and are therefore for choosing; the rest is drawn, without looking at any sensor.
"""

import random
from functools import cache

from wind_turbine_early_fault import data

SEED = 6
OPENED = ("A10", "B6")
SHARE = 1 / 3  # of the faults of each farm


@cache
def tuning_turbines() -> tuple[str, ...]:
    table, chosen = data.events(), []
    draw = random.Random(SEED)
    for farm in data.FARMS:
        here = table[table.farm == farm]
        order = sorted(set(here.turbine))
        draw.shuffle(order)
        order.sort(key=lambda name: name not in OPENED)
        faults = 0
        for turbine in order:
            if faults >= SHARE * here.fault.sum():
                break
            chosen.append(turbine)
            faults += here.fault[here.turbine == turbine].sum()
    return tuple(sorted(chosen))


def part(name: str):
    """The events of "tuning" or of "test"."""
    table = data.events()
    inside = table.turbine.isin(tuning_turbines())
    return table[inside if name == "tuning" else ~inside]
