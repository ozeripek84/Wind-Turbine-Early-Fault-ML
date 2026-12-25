"""Reads the events from Zenodo and leaves hourly tables: evals/fetch.py --share 1/4."""

import argparse
import time

from wind_turbine_early_fault import data

if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("--share", default="1/1")
    mine, of = map(int, ask.parse_args().share.split("/"))
    for event in list(data.events().index)[mine - 1 :: of]:
        began = time.time()
        hours, rows = data.hourly(event)
        print(event, hours.shape, len(rows), f"{time.time() - began:.0f} s", flush=True)
