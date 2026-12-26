"""Writes the tables, the charts and every number of the README and the model card from
evals/results/. With --check it changes nothing and stops if a number on the page is not the one
that was measured.

uv run python evals/readme.py [--check]
"""

import json
import re
import sys
from pathlib import Path

import charts

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "evals" / "results"
PAGES = [ROOT / "README.md", ROOT / "docs" / "MODEL_CARD.md"]
NAMES = {
    "threshold": "Limit on the temperature above outside",
    "normal": "Normal behaviour, LightGBM per sensor",
    "foundation": "Chronos-3 mini, not trained on turbines",
}
FARMS = "ABC"


def pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def f1(v) -> str:
    return "none" if v is None or v != v else f"{v:.1f}"


def f2(v) -> str:
    return f"{v:.2f}"


def f3(v) -> str:
    return f"{v:.3f}"


def money(v: float) -> str:
    return f"{v / 1000:+,.0f}k"


def shown(d: dict) -> bool:
    return d["low"] > 0 or d["high"] < 0


def gap(d: dict, show) -> str:
    a, b, c = (show(d[k]) for k in ("difference", "low", "high"))
    return f"{a} ({b} to {c})" + ("" if shown(d) else ", not shown")


def of(row: dict, name="caught a day ahead", total="faults") -> str:
    return f"{row[name]} of {row[total]}"


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def between(d: dict, show) -> str:
    return f"{show(d['low'])} to {show(d['high'])}"


def ladder(m: dict) -> str:
    rows = []
    for k, name in NAMES.items():
        q = m["quiet"][k]
        rows.append(
            [name, f"{of(q)} ({between(q['interval']['announced'], pct)})", f1(q["blind"]),
             m["running"][k]["announced while running"], f1(q["median days ahead"]),
             f"{f1(q['false alarms per turbine year'])} "
             f"({between(q['interval']['false alarms per turbine year'], f1)})",
             of(q, "calm windows with an alarm", "calm windows"), f3(q["care"])]
        )  # fmt: skip
    head = [
        "Method",
        "Announced a day ahead",
        "Alarms at random would hit",
        "Turbine still running",
    ]
    return table(
        [*head, "Median days ahead", "False alarms per turbine year", "Calm windows with an alarm",
         "CARE score"], rows,
    )  # fmt: skip


def differences(m: dict) -> str:
    rows = []
    for a, b, name in (
        ("normal", "threshold", "Normal behaviour against the limit"),
        ("foundation", "normal", "Chronos-3 against normal behaviour"),
        ("foundation", "threshold", "Chronos-3 against the limit"),
    ):
        d = m["quiet"][a][f"against {b}"]
        rows.append(
            [name, gap(d["announced"], lambda v: f"{100 * v:+.0f}"),
             gap(d["false alarms per turbine year"], lambda v: f"{v:+.1f}"),
             gap(d["care"], lambda v: f"{v:+.3f}")]
        )  # fmt: skip
    head = ["Paired difference", "Faults announced, points", "False alarms per turbine year"]
    return table([*head, "CARE score"], rows)


def chance(m: dict) -> str:
    rows = []
    for k, name in NAMES.items():
        e = m["quiet"][k]["exchanged"]
        rows.append(
            [name, e["announced"], f1(e["announced, exchanged"]), f3(e["p of announced"]),
             f3(e["earliness"]), f3(e["earliness, exchanged"]), f3(e["p of earliness"])]
        )  # fmt: skip
    head = ["Method", "Windows of faults with an alarm", "Labels exchanged", "p", "Earliness"]
    return table([*head, "Labels exchanged", "p"], rows)


def by_farm(m: dict) -> str:
    rows = []
    for k, name in NAMES.items():
        q = m["quiet"][k]["by farm"]
        rows.append(
            [name] + [f"{of(q[f])}, {f1(q[f]['false alarms per turbine year'])}" for f in FARMS]
        )
    return table(["Announced; false alarms per turbine year", *(f"Farm {f}" for f in FARMS)], rows)


def budgets(m: dict) -> str:
    rows = []
    for i, first in enumerate(m["curve"]["normal"]):
        cells = [m["curve"][k][i] for k in NAMES]
        rows.append(
            [first["budget"]]
            + [
                f"{r['caught a day ahead']}; {f1(r['false alarms per turbine year'])}"
                for r in cells
            ]
        )
    return table(["Alarms a year allowed in healthy years", *NAMES.values()], rows)


def promise(m: dict) -> str:
    rows = []
    for k, name in NAMES.items():
        p, budget = m["promise"][k], m["quiet"][k]["choice"]["budget"]
        for f in p["farms"]:
            rows.append(
                [f"{name}, farm {f['farm']}", budget, f1(f["healthy years, test"]),
                 f1(f["calm windows, test"])]
            )  # fmt: skip
    head = ["Alarms per turbine year", "Promised", "Healthy years of the test turbines"]
    return table([*head, "Calm windows of the test turbines"], rows)


def best_score(m: dict) -> str:
    rows = []
    for k, name in NAMES.items():
        b = m["best score"][k]
        rows.append(
            [name, *(f3(b[p]) for p in ("coverage", "accuracy", "reliability", "earliness")),
             f"{f3(b['care'])} ({between(b['interval']['care'], f3)})", of(b),
             f1(b["false alarms per turbine year"])]
        )  # fmt: skip
    head = ["Method", "Coverage", "Accuracy", "Reliability", "Earliness", "CARE score"]
    return table([*head, "Announced a day ahead", "False alarms per turbine year"], rows)


def travelling_rules(m: dict) -> str:
    rows = []
    for source in FARMS:
        here = {r["used in"]: r for r in m["travelling rules"] if r["chosen in"] == source}
        rows.append(
            [f"Farm {source}"]
            + [
                f"{of(r)}; {f1(r['false alarms per turbine year'])}; {f3(r['care'])}"
                for r in map(here.get, FARMS)
            ]
        )
    return table(["Rule and limit chosen in", *(f"used in farm {f}" for f in FARMS)], rows)


def travelling_models(m: dict) -> str:
    rows, found = [], m["travelling models"]
    pairs = sorted({(r["learned in"], r["home"]) for r in found})
    for source, home in pairs:
        here = {r["how"]: r for r in found if (r["learned in"], r["home"]) == (source, home)}
        rows.append(
            [
                f"{source} to {home}",
                f"{here['own']['error']:.1f} / {here['travelled']['error']:.1f}",
            ]
            + [
                f"{of(here[h])}; {f1(here[h]['false alarms per turbine year'])}"
                for h in ("own", "travelled", "cold")
            ]
        )
    head = ["From farm to farm", "Mean error, own / foreign model, °C", "Own model"]
    return table([*head, "Foreign model, own scale", "Everything foreign"], rows)


def ageing(m: dict) -> str:
    a, rows = m["ageing"], []
    names = {"never": "never", "monthly": "every month", "ruled": "under 80% in the band"}
    for k, name in names.items():
        months = a[k]["months"]
        rows.append(
            [name, *(pct(x["inside"]) for x in months), f"{months[-1]['error']:.2f}",
             f1(a[k]["alarms per turbine year"])]
        )  # fmt: skip
    rows.append(["PSI of the outside temperature", *(f2(p["outside"]) for p in a["psi"]), "", ""])
    rows.append(["PSI of the wind", *(f2(p["wind"]) for p in a["psi"]), "", ""])
    head = ["Trained again", *(f"Month {n}" for n in range(7, 13)), "Error in month 12, °C"]
    return table([*head, "Alarms per turbine year"], rows)


def money_table(m: dict) -> str:
    rows = []
    for k, name in NAMES.items():
        for r in m["money"][k]:
            if r["budget"] in (1, 4, 12):
                rows.append(
                    [f"{name}, {r['budget']}", pct(r["announced"]), f1(r["false alarms"])]
                    + [money(r[s]) for s in ("5000", "20000", "50000", "100000")]
                    + [f"{r['pays from']:,.0f}" if r["pays from"] else "never"]
                )
    head = ["Method, alarms a year allowed", "Announced", "Visits for nothing a year"]
    savings = [f"Saving {s} a fault" for s in ("5k", "20k", "50k", "100k")]
    return table([*head, *savings, "Pays from a saving of"], rows)


def reasons(m: dict) -> str:
    rows = []
    for r in m["reasons"]["faults"]:
        if "named the part" in r:
            rows.append(
                [r["what"].replace("|", "/"), r["farm"], f1(r["days ahead"]),
                 ", ".join(r["sensors"]), "yes" if r["named the part"] else "no"]
            )  # fmt: skip
    return table(
        ["Fault, in the publisher's words", "Farm", "Days ahead", "Strongest sensors", "Named it"],
        rows,
    )


def controls(m: dict) -> str:
    c, rows = m["controls"], []
    real = m["quiet"]["normal"]["choice"]["method"]
    names = {
        real: "The method as it was chosen",
        "normal": "Without the comparison with the recent weeks",
        "recent-no-wind": "Without the wind speed",
        "recent-no-load": "Without wind, power and rotor speed",
        "recent-random": "Healthy year split at random",
    }
    for k, name in names.items():
        s = c[k]["summary"]
        rows.append(
            [name, f2(c[k]["error in the healthy year"]), of(s),
             f1(s["false alarms per turbine year"]), f3(s["care"]),
             c[k]["false alarms with the limits of the real model"]]
        )  # fmt: skip
    head = ["Control", "Error in the healthy year, °C", "Announced a day ahead"]
    return table(
        [*head, "False alarms per turbine year", "CARE score",
         "False alarms with the limits of the first line"], rows,
    )  # fmt: skip


def cost(m: dict) -> str:
    rows = []
    for k, name in NAMES.items():
        q = m["quiet"][k]
        rows.append([name, *(f1(q["seconds"][f]) for f in FARMS), f1(q["memory, GB"])])
    return table(
        ["Seconds for one turbine: healthy year and window", *(f"Farm {f}" for f in FARMS),
         "Memory, GB"], rows,
    )  # fmt: skip


TABLES = {
    "ladder": ladder,
    "differences": differences,
    "chance": chance,
    "farms": by_farm,
    "budgets": budgets,
    "promise": promise,
    "best score": best_score,
    "travelling rules": travelling_rules,
    "travelling models": travelling_models,
    "ageing": ageing,
    "money": money_table,
    "reasons": reasons,
    "controls": controls,
    "cost": cost,
}
SHOW = {
    "pct": pct, "n": lambda v: f"{v:,}", "f0": lambda v: f"{v:.0f}", "f1": f1, "f2": f2, "f3": f3,
    "p1": lambda v: f"{100 * v:.1f}%",
}  # fmt: skip


def value(m: dict, path: str) -> str:
    """'quiet/normal/care:f3' is one number of the results."""
    path, how = path.rsplit(":", 1)
    for step in path.split("/"):
        m = m[int(step)] if isinstance(m, list) else m[step]
    return SHOW[how](m)


def fill(page: str, m: dict) -> str:
    def block(found) -> str:
        return f"<!-- table {found[1]} -->\n{TABLES[found[1]](m)}\n<!-- /table -->"

    page = re.sub(r"<!-- table (.+?) -->\n.*?<!-- /table -->", block, page, flags=re.S)
    return re.sub(
        r"<!--=(.+?)-->.*?<!--/-->", lambda f: f"<!--={f[1]}-->{value(m, f[1])}<!--/-->", page
    )


def results() -> dict:
    m = json.loads((RESULTS / "measured.json").read_text())
    m["example"] = json.loads((RESULTS / "example.json").read_text())
    return m


def main() -> None:
    m, wrong = results(), []
    for name, svg in charts.draw(m).items():
        file = ROOT / "docs" / name
        if not file.exists() or file.read_text() != svg:
            wrong.append(name)
            if "--check" not in sys.argv:
                file.write_text(svg)
    for page in PAGES:
        old = page.read_text()
        new = fill(old, m)
        if old != new:
            wrong.append(page.name)
            if "--check" not in sys.argv:
                page.write_text(new)
    if "--check" in sys.argv and wrong:
        raise SystemExit(f"Not the measured numbers: {', '.join(wrong)}")
    print("changed: " + ", ".join(wrong) if wrong else "every number is the measured one")


if __name__ == "__main__":
    main()
