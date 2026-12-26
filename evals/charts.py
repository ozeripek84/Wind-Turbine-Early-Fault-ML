"""The two charts of the README, as plain SVG."""

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'
NOTE = "Derived from CARE to Compare v6 (Gück, Roelofs; Fraunhofer IEE), CC BY-SA 4.0"


def text(x, y, words, size=13, color=INK, anchor="start", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def line(x1, y1, x2, y2, color=GRID, width=1.0, dash="") -> str:
    dash = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"{dash}/>'
    )


def path(points: list[tuple[float, float]], color: str, width=2.0, dash="") -> str:
    dash = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in points)}" fill="none" '
        f'stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{dash}/>'
    )


def dot(x, y, color, r=5) -> str:
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="#ffffff" '
        f'stroke-width="2"/>'
    )


def svg(width: int, height: int, label: str, parts: list[str]) -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{label}" {FONT}>'
    )
    back = f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
    return "\n".join([head, back, *parts, "</svg>\n"])


LINES = {
    "threshold": ("Limit", ORANGE),
    "normal": ("Normal behaviour, LightGBM", BLUE),
    "foundation": ("Chronos-3", AQUA),
}


def trade(m: dict) -> str:
    """Faults announced against false alarms, for budgets from 1 to 24 alarms a year."""
    left, top, wide, tall = 60, 116, 560, 290
    faults = m["events"]["test"]["faults"]
    rows = [r for curve in m["curve"].values() for r in curve]
    most = 5 * (int(max(r["false alarms per turbine year"] for r in rows)) // 5 + 1)

    def x(v):
        return left + v / most * wide

    def y(v):
        return top + tall - v / faults * tall

    parts = [
        text(20, 30, "Faults announced a day ahead, and what it costs in false alarms", 17,
             weight=600),
        text(20, 50, f"{faults} faults of 20 turbines nobody had tuned on. Each point is another "
             "limit; the ringed one was chosen before the test.", 12, SOFT),
    ]  # fmt: skip
    at = left
    for name, color in LINES.values():
        parts += [dot(at + 5, 78, color), text(at + 16, 82, name)]
        at += 34 + 7.2 * len(name)
    parts += [line(at, 78, at + 22, 78, SOFT, 1.5, "5 4"), text(at + 28, 82, "alarms at random")]
    for tick in range(0, faults + 1, 5):
        parts += [line(left, y(tick), left + wide, y(tick)),
                  text(left - 10, y(tick) + 4, tick, 12, SOFT, "end")]  # fmt: skip
    for tick in range(0, most + 1, 5):
        parts.append(text(x(tick), top + tall + 20, tick, 12, SOFT, "middle"))
    blind = sorted({(r["false alarms per turbine year"], r["blind"]) for r in rows} | {(0, 0)})
    parts.append(path([(x(a), y(b)) for a, b in blind], SOFT, 1.5, "5 4"))
    n = m["never stops"]
    a, b = x(n["false alarms per turbine year"]), y(n["caught a day ahead"])
    parts += [
        f'<rect x="{a - 9:.1f}" y="{b - 9:.1f}" width="18" height="18" fill="#ffffff" '
        f'stroke="{SOFT}" stroke-width="2"/>',
        text(a - 16, b + 4, "an alarm that never stops", 12, SOFT, "end"),
    ]
    for key, (_, color) in LINES.items():
        points = [
            (x(r["false alarms per turbine year"]), y(r["caught a day ahead"]), r["budget"])
            for r in m["curve"][key]
        ]
        parts.append(path([p[:2] for p in points], color))
        for a, b, budget in points:
            if budget == m["quiet"][key]["choice"]["budget"]:
                parts.append(
                    f'<circle cx="{a:.1f}" cy="{b:.1f}" r="10" fill="none" stroke="{color}" '
                    f'stroke-width="2"/>'
                )
            parts.append(dot(a, b, color))
    parts += [
        text(left + wide / 2, top + tall + 42, "False alarms per turbine and year, in calm windows",
             13, SOFT, "middle"),
        text(20, top + tall + 70, NOTE, 11, SOFT),
    ]  # fmt: skip
    return svg(680, top + tall + 84, "Faults announced against false alarms", parts)


def example(m: dict) -> str:
    """One fault: what a bearing read, what it should have read, and when the alarm came."""
    e = m["example"]
    left, wide = 60, 560
    days = e["days before"]
    longest = days[0]

    def x(day):
        return left + (longest - day) / longest * wide

    def panel(top, tall, high, ticks, unit=""):
        def y(v):
            return top + tall - v / high * tall

        grid = []
        for t in ticks:
            grid += [line(left, y(t), left + wide, y(t)),
                     text(left - 10, y(t) + 4, f"{t}{unit}", 12, SOFT, "end")]  # fmt: skip
        return y, grid

    def curve(values, y, color, width=2.0, dash=""):
        """Gaps stay gaps."""
        parts, now = [], []
        for d, v in [*zip(days, values, strict=True), (0, None)]:
            if v is None:
                if len(now) > 1:
                    parts.append(path(now, color, width, dash))
                now = []
            else:
                now.append((x(d), y(v)))
        return parts

    alarm = e["alarms"][0]["days before"]
    y, grid = panel(112, 150, 220, (0, 50, 100, 150, 200), "°")
    parts = [
        text(20, 30, f"An alarm {alarm:.0f} days ahead, on a turbine that had already stopped",
             17, weight=600),
        text(20, 50, "Generator bearing failure of turbine A10, one of the turbines for choosing. "
             "Hourly means.", 12, SOFT),
        text(20, 78, "Generator bearing 1, °C", 13, weight=600),
        dot(left + 145, 74, ORANGE), text(left + 156, 78, "measured"),
        dot(left + 235, 74, BLUE), text(left + 246, 78, "expected from wind, load and weather"),
        *grid,
        *curve(e["bearing, expected"], y, BLUE),
        *curve(e["bearing"], y, ORANGE),
    ]  # fmt: skip
    high = max(3, int(max(v for v in e["strength"] if v is not None)) + 1)
    z, grid = panel(326, 100, high, range(high + 1))
    parts += [
        text(20, 300, "Second strongest deviation of the 24 sensors, 1 = what 1% of the healthy "
             "year reached", 13, weight=600),
        *grid,
        line(left, z(e["limit"]), left + wide, z(e["limit"]), INK, 1.5, "6 4"),
        text(left + wide + 8, z(e["limit"]) + 4, "limit"),
        *curve(e["strength"], z, BLUE),
        line(x(alarm), 98, x(alarm), 262, INK, 1.5),
        line(x(alarm), 318, x(alarm), 426, INK, 1.5),
        text(x(alarm) - 6, 108, f"alarm, {alarm:.1f} days before", 13, anchor="end", weight=600),
        line(x(0), 98, x(0), 262, INK, 1.5),
        line(x(0), 318, x(0), 426, INK, 1.5),
        text(x(0) + 8, 108, "fault", 13, weight=600),
    ]  # fmt: skip
    for tick in (30, 25, 20, 15, 10, 5, 0):
        if tick <= longest:
            parts.append(text(x(tick), 446, tick, 12, SOFT, "middle"))
    parts += [
        text(left + wide / 2, 466, "Days before the fault", 13, SOFT, "middle"),
        text(20, 492, NOTE, 11, SOFT),
    ]
    return svg(680, 506, "The course of one fault and its alarm", parts)


def draw(m: dict) -> dict[str, str]:
    return {"trade.svg": trade(m), "example.svg": example(m)}
