# Model card

**Model.** One LightGBM model per temperature sensor of one turbine (100 trees each), trained by `uv run turbine train` on that
turbine's healthy year. It says what the sensor should read from wind, power, rotor speed and outside temperature. An alarm
rule turns lasting deviations into at most one visit a week. A small relative with one bearing runs in a browser (`web/`).

**For.** Learning, and comparing ways to watch turbines. **Not for** operating a turbine, for safety, or as a replacement of
the turbine's own protection.

**Data.** CARE to Compare, version 6: 36 turbines of three wind farms, one onshore and two offshore, anonymous. Shipped
example: event 40, turbine A10 of farm A, one of the turbines for choosing.

| On 20 turbines that were not used for choosing | |
| --- | ---: |
| Faults announced at least a day ahead | <!--=quiet/normal/caught a day ahead:n-->13<!--/--> of <!--=quiet/normal/faults:n-->28<!--/--> |
| of these, while the turbine still ran | <!--=running/normal/announced while running:n-->13<!--/--> |
| False alarms per turbine year in calm windows | <!--=quiet/normal/false alarms per turbine year:f1-->11.3<!--/--> |
| Median days ahead, when announced | <!--=quiet/normal/median days ahead:f1-->7.4<!--/--> |
| CARE score | <!--=quiet/normal/care:f3-->0.548<!--/--> |

By farm:

<!-- table farms -->
| Announced; false alarms per turbine year | Farm A | Farm B | Farm C |
| --- | ---: | ---: | ---: |
| Limit on the temperature above outside | 3 of 7, 3.4 | 3 of 4, 6.0 | 8 of 17, 7.5 |
| Normal behaviour, LightGBM per sensor | 2 of 7, 6.8 | 1 of 4, 4.0 | 10 of 17, 17.6 |
| Chronos-3 mini, not trained on turbines | 1 of 7, 6.8 | 0 of 4, 0.0 | 9 of 17, 8.8 |
<!-- /table -->

| The two examples that can be run, on event 40 | Shipped watch | Browser model |
| --- | ---: | ---: |
| Sensors | <!--=example/product/sensors:n-->24<!--/--> | 1 |
| First alarm, days before the fault | <!--=example/alarms/0/days before:f1-->9.1<!--/--> | <!--=example/browser/days before:f1-->8.4<!--/--> |
| Alarms in the healthy year | <!--=example/product/healthy alarms:n-->5<!--/--> | <!--=example/browser/alarms in the healthy year:n-->1<!--/--> |

**Known weaknesses.**

- On the test it could not be told from chance: with the labels of the windows exchanged, alarms before faults were as
  frequent in <!--=quiet/normal/exchanged/p of announced:pct-->32%<!--/--> of the draws. The plain limit did better; see the README.
- More than half of the faults are not announced. Loose caps, a wrong valve position or a communication card leave little or
  nothing in the temperatures.
- It rings more often than promised in farm C, about twice as often as in the healthy years.
- The sensors it names are a hint where to look, not a diagnosis: they named the faulty part no more often than three
  sensors drawn at random would.
- It needs a healthy year of the same turbine, and five weeks of history before its first verdict. A model from another
  farm does not work.
- The browser model is simpler than the watch: one bearing against its healthy year, without the recent weeks. Its weather
  and its fault are invented for the demonstration.

**Watching it.** The service names inputs outside the training range. Once a month compare the share of readings inside the
90% band of the healthy year; under 80%, train again (`evals/drift.py` tests that rule).
