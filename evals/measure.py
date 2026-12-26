"""The test, once: reads what evals/score.py, travel.py and drift.py left and writes the results.

uv run python evals/measure.py         # writes evals/results/measured.json
"""

import json
import re

import common
import numpy as np
import pandas as pd

from wind_turbine_early_fault import alarm, catalog, data, judge, product, split

BUDGETS = (1, 2, 4, 8, 12, 24)
DRAWS = 2000
# words in the publisher's description of a fault -> words in the description of a sensor
PARTS = [
    ("generator bearing", "generator bearing"),
    ("gearbox|gear oil", "gear"),
    ("transformer", "transformer"),
    ("hydraulic", "hydraulic"),
    ("rotor ?bearing|main bearing", "rotor bearing"),
    ("pitch|axis|hub battery", r"axis|pitch|hub|battery"),
    ("cooling system", "cool|water"),
    ("converter", "converter"),
]
RATE, VISIT, SAVING = 1.4, 5_000, 20_000


def name_of(choice: dict) -> str:
    parts = (choice["sensors"], choice["window"], choice["at least"], choice["side"])
    return "|".join(map(str, parts))


def judged(choice: dict, events: pd.DataFrame, limits: dict | None = None, method=None):
    limits = limits or choice["limits"]
    return common.verdicts(method or choice["method"], events, name_of(choice), limits)


# ---------------------------------------------------------------- intervals


def draws(events: pd.DataFrame, seed: int = 6) -> list[np.ndarray]:
    """Turbines drawn again within each farm; an event comes along with its turbine."""
    pick, groups = np.random.default_rng(seed), []
    of = {t: g.event_id.to_numpy() for t, g in events.groupby("turbine")}
    by_farm = [sorted(set(g.turbine)) for _, g in events.groupby("farm")]
    for _ in range(DRAWS):
        names = [n for farm in by_farm for n in pick.choice(farm, len(farm))]
        groups.append(np.concatenate([of[n] for n in names]))
    return groups


FIGURES = ("announced", "false alarms per turbine year", "care")


def figures(table: pd.DataFrame) -> dict:
    s = judge.summary(table)
    return {
        "announced": s["caught a day ahead"] / s["faults"],
        "false alarms per turbine year": s["false alarms per turbine year"],
        "care": s["care"],
    }


def spread(values: list[float]) -> dict:
    low, high = np.nanquantile(values, [0.025, 0.975])
    return {"low": float(low), "high": float(high)}


def with_intervals(tables: dict[str, pd.DataFrame], groups: list, pairs: list) -> dict:
    drawn = {k: [figures(t.loc[g]) for g in groups] for k, t in tables.items()}
    whole = {k: figures(t) for k, t in tables.items()}
    out = {
        k: judge.summary(t) | {"interval": {f: spread([d[f] for d in drawn[k]]) for f in FIGURES}}
        for k, t in tables.items()
    }
    for a, b in pairs:
        out[a][f"against {b}"] = {
            f: {"difference": whole[a][f] - whole[b][f]}
            | spread([x[f] - y[f] for x, y in zip(drawn[a], drawn[b], strict=True)])
            for f in FIGURES
        }
    return out


# ---------------------------------------------------------------- does it know anything


def exchanged(choice: dict, events: pd.DataFrame, times: int = 5000) -> dict:
    """The same alarms, but the labels change places between the events of a farm."""
    table = judged(choice, events.assign(fault=True))  # every window judged as if a fault followed
    hit = (table["days ahead"] >= 1).to_numpy()
    early = table.earliness.to_numpy()
    fault, farm = events.fault.to_numpy(), events.farm.to_numpy()
    draw = np.random.default_rng(6)
    counts, scores = [], []
    for _ in range(times):
        mixed = fault.copy()
        for f in data.FARMS:
            here = np.flatnonzero(farm == f)
            mixed[here] = draw.permutation(fault[here])
        counts.append(int(hit[mixed].sum()))
        scores.append(float(early[mixed].mean()))
    real, score = int(hit[fault].sum()), float(early[fault].mean())
    return {
        "announced": real,
        "announced, exchanged": float(np.mean(counts)),
        "p of announced": float((np.sum(np.array(counts) >= real) + 1) / (times + 1)),
        "earliness": score,
        "earliness, exchanged": float(np.mean(scores)),
        "p of earliness": float((np.sum(np.array(scores) >= score) + 1) / (times + 1)),
    }


def blind(events: pd.DataFrame, per_year: float) -> float:
    """Faults that alarms at random times would announce a day ahead at the same frequency."""
    days = (events.event_end - events.event_start)[events.fault].dt.total_seconds() / 86400
    return float((1 - np.exp(-per_year * (days - 1).clip(lower=0) / 365.25)).sum())


# ---------------------------------------------------------------- reasons


def reasons(choice: dict, events: pd.DataFrame, table: pd.DataFrame) -> dict:
    kind, side = choice["sensors"], choice["side"]
    found, chance = [], []
    for event, about in events[events.fault].iterrows():
        whole = common.table(choice["method"], event)
        there = kind if f"top|{kind}|{choice['window']}|{side}" in whole else "temperature"
        window = whole[~whole.train]
        strengths = window[name_of(choice | {"sensors": there})].to_numpy(dtype="float64")
        raised = alarm.alarms(strengths, choice["limits"][about.farm])
        words = [s for f, s in PARTS if re.search(f, str(about.event_description), re.I)]
        row = {
            "event": int(event),
            "farm": about.farm,
            "what": str(about.event_description),
            "days ahead": None
            if np.isnan(table["days ahead"][event])
            else round(table["days ahead"][event], 1),
        }
        if raised and row["days ahead"] is not None:
            top = window[f"top|{there}|{choice['window']}|{side}"]
            top = top.iloc[max(0, raised[0] - 23) : raised[0] + 1].astype(str)
            names = list(top.value_counts().index[:3])
            told = [catalog.describe(about.farm, n) for n in names]
            row["sensors"] = told
            if words:
                match = re.compile("|".join(words), re.I)
                row["named the part"] = any(match.search(t) for t in told)
                every = catalog.machine(about.farm, there)
                share = np.mean(
                    [bool(match.search(catalog.describe(about.farm, s))) for s in every]
                )
                chance.append(1 - (1 - share) ** len(told))
        found.append(row)
    known = [r["named the part"] for r in found if "named the part" in r]
    return {
        "faults": found,
        "with a named part": len(known),
        "part among the three": int(sum(known)),
        "expected from any three": float(np.sum(chance)),
    }


# ---------------------------------------------------------------- was it still running


def running(choices: dict[str, dict], events: pd.DataFrame) -> dict:
    """How many faults were announced while the turbine still made power: at least 1% of its rated
    power on average over the 24 hours before the first alarm."""
    names = list(choices)
    out = {k: {"announced": 0, "announced while running": 0, "events": {}} for k in names}
    calm_days = []
    for event, about in events.iterrows():
        hours, _ = data.hourly(event)
        power = hours[catalog.CONTEXT[about.farm]["power"]].rolling(24, min_periods=1).mean()
        if not about.fault:
            calm_days.append(power[~hours.train])
            continue
        for k in names:
            choice = choices[k]
            series = common._series(choice["method"], event, name_of(choice), False)
            raised = alarm.alarms(series.to_numpy(), choice["limits"][about.farm])
            times = judge.known_at(series.index, common.delay(choice["method"]))[raised]
            if not raised or (about.event_end - times[0]) < pd.Timedelta(days=1):
                continue
            now = float(power[series.index[raised[0]]])
            out[k]["announced"] += 1
            out[k]["announced while running"] += int(now >= 0.01)
            out[k]["events"][int(event)] = round(now, 3)
    out["calm hours without power"] = float((pd.concat(calm_days) < 0.01).mean())
    return out


def from_the_start(choice: dict, events: pd.DataFrame) -> dict:
    """Not in the plan, added after the test: windows whose first alarm comes in their first two
    days. The deviation was there before the window, so the days ahead are cut off."""
    out = {"faults": 0, "calm": 0}
    for event, about in events.iterrows():
        series = common._series(choice["method"], event, name_of(choice), False)
        raised = alarm.alarms(series.to_numpy(), choice["limits"][about.farm])
        out["faults" if about.fault else "calm"] += int(bool(raised) and raised[0] < 48)
    return out


def never_stops(events: pd.DataFrame) -> dict:
    """Not in the plan: an alarm that rings when the window opens and never stops counts once."""
    rows = []
    for event, about in events.iterrows():
        hours = pd.date_range(
            *common.rows(event).time_stamp.agg(["min", "max"]).dt.floor("h"), freq="h"
        )
        rows.append(judge.event(pd.Series(9.0, index=hours), 1.0, common.rows(event), about))
    return judge.summary(pd.DataFrame(rows))


# ---------------------------------------------------------------- the other questions


def curve(choice: dict, tuning: pd.DataFrame, events: pd.DataFrame) -> list[dict]:
    out = []
    for budget in BUDGETS:
        limits = common.limits(choice["method"], tuning, name_of(choice), budget)
        s = judge.summary(judged(choice, events, limits))
        s["blind"] = blind(events, s["false alarms per turbine year"])
        out.append({"budget": budget} | s)
    return out


def money(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        share, visits = r["caught a day ahead"] / r["faults"], r["false alarms per turbine year"]
        out.append(
            {"budget": r["budget"], "announced": share, "false alarms": visits}
            | {
                str(saving): RATE * share * saving - visits * VISIT
                for saving in (5_000, 20_000, 50_000, 100_000)
            }
            | {"pays from": visits * VISIT / (RATE * share) if share else None}
        )
    return out


def promise(choice: dict, tuning: pd.DataFrame, events: pd.DataFrame, table) -> dict:
    out, name = [], name_of(choice)
    calm = events[~events.fault]
    for farm in data.FARMS:
        here = events[events.farm == farm]
        kept = judge.load(common.healthy(choice["method"], here, name), choice["limits"][farm])
        seen = table.loc[calm[calm.farm == farm].event_id]
        out.append(
            {
                "farm": farm,
                "limit": choice["limits"][farm],
                "healthy years, choosing": judge.load(
                    common.healthy(choice["method"], tuning[tuning.farm == farm], name),
                    choice["limits"][farm],
                ),
                "healthy years, test": kept,
                "calm windows, test": float(
                    seen["false alarms"].sum() / (seen["days watched"].sum() / 365.25)
                ),
            }
        )
    facts = common.facts(choice["method"], calm)
    healthy = common.facts(choice["method"], events)
    return {
        "farms": out,
        "inside the 90% band, calm windows": float(
            facts["inside the 90% band in the window"].mean()
        ),
        "error in the healthy year": float(healthy["error in the healthy year"].mean()),
        "error in calm windows": float(facts["error in the window"].mean()),
    }


def travel_rules(tuning: pd.DataFrame, events: pd.DataFrame, runs: pd.DataFrame, most: float):
    """The way of counting and the limit chosen in one farm only, used in every farm. The rule of
    the plan, with its cap as a rate: at most `most` false alarms per turbine year."""
    out = []
    for source in data.FARMS:
        here = tuning[tuning.farm == source]
        rows = []
        for method, name, budget in runs[["method", "name", "budget"]].itertuples(index=False):
            limit = common.limits(method, here, name, budget)
            s = judge.summary(common.verdicts(method, here, name, limit))
            rows.append({"method": method, "name": name, "limit": limit[source]} | s)
        table = pd.DataFrame(rows)
        rate = table["false alarms per turbine year"]
        table = table[rate <= max(most, rate.min())]
        by = ["caught a day ahead", "false alarms", "care"]
        best = table.sort_values(by, ascending=[False, True, False], kind="stable").iloc[0]
        for target in data.FARMS:
            there = events[events.farm == target]
            s = judge.summary(
                common.verdicts(best.method, there, best["name"], {target: best.limit})
            )
            out.append(
                {"chosen in": source, "used in": target, "method": best.method}
                | {"counting": best["name"], "limit": best.limit}
                | s
            )
    return out


def travel_models(events: pd.DataFrame, choice: dict) -> list[dict]:
    folder = common.CACHE / "travel"
    files = {e: pd.read_parquet(folder / f"{e}.parquet") for e in events.event_id}
    facts = pd.DataFrame(
        [r for e in events.event_id for r in json.loads((folder / f"{e}.json").read_text())]
    )
    limits, out = {}, []
    for home in data.FARMS:
        here = events[events.farm == home]
        for source in (f for f in data.FARMS if f != home):
            for how in ("own", "travelled", "cold"):
                column = f"{source}|{how}"
                # one limit for all three ways: two alarms a year in the healthy years, own model
                key = (home, source)
                if key not in limits:
                    series = [
                        files[e].loc[files[e].train, f"{source}|own"].astype("float64")
                        for e in here.event_id
                    ]
                    limits[key] = judge.limit_for(series, 2)
                rows = [
                    judge.event(
                        files[e].loc[~files[e].train, column].astype("float64"),
                        limits[key],
                        common.rows(e),
                        about,
                    )
                    for e, about in here.iterrows()
                ]
                f = facts[(facts.home == home) & (facts.source == source) & (facts.how == how)]
                s = judge.summary(pd.DataFrame(rows))
                out.append(
                    {"home": home, "learned in": source, "how": how}
                    | {"error": float(f.error.mean()) if len(f) else None}
                    | s
                )
    return out


def ageing(events: pd.DataFrame) -> dict:
    read = [json.loads(p.read_text()) for p in sorted((common.CACHE / "drift").glob("*.json"))]
    out = {
        "turbines": len(read),
        "trainings by the rule": float(np.mean([r["trainings"] for r in read])),
    }
    for how in ("never", "monthly", "ruled"):
        out[how] = {
            "alarms per turbine year": sum(r[how]["alarms"] for r in read)
            / sum(r[how]["years"] for r in read),
            "months": [
                {
                    k: float(
                        np.nanmean(
                            [r[how]["months"][m][k] for r in read if len(r[how]["months"]) > m]
                        )
                    )
                    for k in ("error", "inside")
                }
                for m in range(6)
            ],
        }
    out["psi"] = [
        {
            k: float(np.nanmedian([r["psi"][m][k] or np.nan for r in read if len(r["psi"]) > m]))
            for k in ("outside", "wind")
        }
        for m in range(6)
    ]
    return out


def controls(choice: dict, tuning: pd.DataFrame, events: pd.DataFrame) -> dict:
    """The chosen way of counting with models that miss something. Each gets its own limits."""
    out, name = {}, name_of(choice)
    for method in (choice["method"], "normal", "recent-no-wind", "recent-no-load", "recent-random"):
        limits = common.limits(method, tuning, name, choice["budget"])
        s = judge.summary(common.verdicts(method, events, name, limits))
        facts = common.facts(method, events)
        same = judge.summary(common.verdicts(method, events, name, choice["limits"]))
        out[method] = {
            "summary": s,
            "false alarms with the limits of the real model": same["false alarms"],
            "error in the healthy year": float(facts["error in the healthy year"].mean()),
            "limits": limits,
        }
    # the status of farm A was written from the fault logbook: a perfect detector that knows nothing
    rows = []
    for event, about in events[events.farm == "A"].iterrows():
        stopped = data.hourly(event)[0].query("not train").stopped
        rows.append(judge.event(stopped * 10.0, 5.0, common.rows(event), about))
    out["status as input, farm A"] = judge.summary(pd.DataFrame(rows))
    return out


def main() -> None:
    tuned = json.loads(product.TUNED.read_text())
    tuning, events = split.part("tuning"), split.part("test")
    groups = draws(events)
    quiet, best = tuned["methods"], tuned["care"]
    tables = {k: judged(c, events) for k, c in quiet.items()}
    scores = {k: judged(c, events) for k, c in best.items()}
    pairs = [("normal", "threshold"), ("foundation", "normal"), ("foundation", "threshold")]
    m = {
        "events": {
            "choosing": {"faults": int(tuning.fault.sum()), "calm": int((~tuning.fault).sum())},
            "test": {"faults": int(events.fault.sum()), "calm": int((~events.fault).sum())},
        },
        "quiet": with_intervals(tables, groups, pairs),
        "best score": with_intervals(scores, groups, pairs),
    }
    for k, c in quiet.items():
        m["quiet"][k]["choice"] = c
        m["quiet"][k]["exchanged"] = exchanged(c, events)
        m["quiet"][k]["blind"] = blind(events, m["quiet"][k]["false alarms per turbine year"])
        m["quiet"][k]["by farm"] = {
            f: judge.summary(tables[k][tables[k].farm == f]) for f in data.FARMS
        }
        facts = common.facts(c["method"], events)
        m["quiet"][k]["seconds"] = {
            f: float(facts.seconds[events.farm == f].mean()) for f in data.FARMS
        }
        m["quiet"][k]["memory, GB"] = float(facts["memory, GB"].max())
        m["best score"][k]["choice"] = best[k]
    m["curve"] = {k: curve(c, tuning, events) for k, c in quiet.items()}
    m["money"] = {k: money(rows) for k, rows in m["curve"].items()}
    m["promise"] = {k: promise(c, tuning, events, tables[k]) for k, c in quiet.items()}
    m["from the start"] = {k: from_the_start(c, events) for k, c in quiet.items()}
    m["never stops"] = never_stops(events)
    m["running"] = running(quiet, events)
    m["reasons"] = reasons(quiet["normal"], events, tables["normal"])
    runs = pd.DataFrame(json.loads((common.RESULTS / "pilot.json").read_text())["runs"])
    runs = runs[runs.method == quiet["normal"]["method"]]
    runs["name"] = runs.sensors + "|" + runs.window.astype(str) + "|" + runs["at least"].astype(str)
    runs["name"] += "|" + runs.side
    calm = tuning[~tuning.fault]
    watched = judged(quiet["normal"], calm)["days watched"].sum() / 365.25
    most = tuned["most false alarms"] / watched
    m["travelling rules"] = travel_rules(tuning, events, runs, most)
    m["travelling models"] = travel_models(events, quiet["normal"])
    m["ageing"] = ageing(events)
    m["controls"] = controls(quiet["normal"], tuning, events)
    common.save("measured", m)
    for part in ("quiet", "best score"):
        for k, r in m[part].items():
            print(part, k, {a: round(v, 3) for a, v in r.items() if isinstance(v, float | int)})


if __name__ == "__main__":
    main()
