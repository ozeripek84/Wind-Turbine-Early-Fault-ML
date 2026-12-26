"""turbine train | watch | gate | serve"""

import argparse
import json

from wind_turbine_early_fault import data, models, product


def main() -> None:
    ask = argparse.ArgumentParser(prog="turbine", description="Early warning of turbine faults")
    todo = ask.add_subparsers(dest="todo", required=True)
    for name, text in {
        "train": "learn the healthy year of one event's turbine",
        "watch": "go through the weeks before the event and print the alarms",
        "gate": "stop with an error if the shipped event is not announced early enough",
    }.items():
        one = todo.add_parser(name, help=text)
        one.add_argument("--event", type=int, default=40, help="number of the event in the data")
        if name == "gate":
            one.add_argument("--days", type=float, required=True, help="at least so many days")
            one.add_argument("--healthy-alarms", type=int, required=True, help="at most so many")
    todo.add_parser("serve", help="the service on port 8000")
    given = ask.parse_args()
    if given.todo == "serve":
        import uvicorn

        from wind_turbine_early_fault import service

        uvicorn.run(service.create(), host="127.0.0.1", port=8000)
        return
    about = data.events().loc[given.event]
    hours, _ = data.hourly(given.event)
    if given.todo == "train":
        ours = product.train(hours, about.farm)
        product.save(ours)
        print(
            f"farm {about.farm}, turbine {about.asset_id}: {len(ours.boosters)} sensors, "
            f"{ours.about['healthy hours']:,} healthy hours, "
            f"{ours.about['healthy alarms']} alarms in them"
        )
        return
    ours = product.load()
    window = hours[~hours.train]
    before = hours[hours.train].tail(models.RECENT + 24 * 7)  # the averages start warm
    found = [
        a for a in ours.alarms(hours.loc[before.index[0] :]) if a["time"] > str(window.index[0])
    ]
    early = [a for a in found if a["time"] <= str(about.event_end)]
    lead = (
        (about.event_end - data.pd.Timestamp(early[0]["time"])).total_seconds() / 86400
        if early
        else 0
    )
    if given.todo == "watch":
        print(json.dumps(found, indent=1, ensure_ascii=False))
        kind = about.event_description if about.fault else "nothing, a calm window"
        print(f"what happened: {kind}, {about.event_end}; first alarm {lead:.1f} days before")
        return
    healthy = ours.about["healthy alarms"]
    print(f"first alarm {lead:.1f} days before the fault, {healthy} alarms in the healthy year")
    if lead < given.days or healthy > given.healthy_alarms:
        raise SystemExit("the gate is closed")
