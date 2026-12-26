# Analysis plan

Written after the pilot on the turbines for choosing and before any method was run on the test turbines.
`evals/score.py test` refuses to start before `tuned.json` exists.

## Question

How many days ahead can a fault be announced from the ten-minute records of a turbine, and at how many false alarms? Does
Chronos-3, which was never trained on turbines, beat a model of normal behaviour trained on the turbine itself, and does
that one beat a plain limit?

## Data and split

CARE to Compare, version 6: 95 events of 36 turbines, 45 lead to a fault. Each event has a year in which the model may
learn and then a window that is judged. So the past always comes before the future inside an event. Between events there
is no order in time, because the publisher shifted the dates of each one; therefore whole turbines are kept apart:

- **choosing**: 16 turbines, 17 faults, 22 calm windows (A10, A13, B5, B6, B12, C2, C5, C13, C14, C16, C23, C38, C43, C50, C55, C56)
- **test**: 20 turbines, 28 faults, 28 calm windows

A10 and B6 were opened while the reader was written and were therefore put on the first side; the rest was drawn with a seed
from the list of events. The split was in the first commit.

Everything runs on hourly means of the averages. The turbine's status is not an input. In farm A the publisher wrote it from
the fault logbook, so there it is ignored in the window.

## Methods

1. **Limit**: the temperature itself, or the temperature above the air outside.
2. **Normal behaviour**: LightGBM says from wind, power, rotor speed and outside temperature (now and as a fading memory)
   what each sensor should read; or from these and all other sensors. Learned on the healthy year of the same turbine.
   For 1 and 2 there is a third variant: the error against the median of the four weeks that ended a week ago.
3. **Foundation model**: Chronos-3 (mini or small) reads the last 56 days, or the last 56 healthy days, and says the next day,
   given that day's weather and load. It is a daily batch, so its verdict counts from midnight on.

All three hand their errors to the same alarm rule (`alarm.py`). Size 1 of a deviation is what 1% of the hours of the healthy
year reach, always measured on hours that the model had not learned.

## Choice

The limit of the rule is set per farm so that the healthy years of the turbines for choosing raise a given number of alarms per
turbine year, the budget (1, 2, 4, 8, 12 or 24). That uses no fault. The way of counting (12, 24 or 72 hours; one, two or three sensors; hot only or both sides;
temperatures or all sensors) and the variant of the method are then chosen:

- **quiet**, the main comparison: at most five false alarms in the 22 calm windows for choosing (1.1 turbine years); among
  those, most faults announced at least one day ahead, then fewest false alarms, then the CARE score. The cap is on the calm
  windows and not on the budget, because the pilot showed that the methods keep the budget to different degrees.
- **best score**: any budget, highest CARE score. Only to compare with published results.

## What is measured on the test, once

1. Faults announced at least one day ahead, days ahead, false alarms per turbine year in calm windows, CARE score and its
   parts. Intervals from 2,000 draws of turbines within farms. Differences are paired: normal behaviour against the limit,
   Chronos-3 against normal behaviour. A difference whose interval includes zero is "not shown".
2. Whether the alarms know anything: the labels "fault" and "calm" are exchanged between the events of a farm 5,000 times;
   and how many faults a blind alarm of the same frequency would have hit, given the length of the windows.
3. Budgets from 1 to 24 alarms a year with the way of counting kept.
4. The promise: alarms in calm windows against the budget; share of readings inside the 90% band.
5. Travelling: the choice (same rule, the cap as a rate per turbine year) and the limits of one farm in another; a trained
   model of one farm in another (`evals/travel.py`), on parts that both farms measure, one sensor being enough, with one
   limit for its three ways: two alarms per healthy year of the turbine's own model.
6. Ageing: first six months, then month by month; never, monthly, or when under 80% of the readings lie in the 90% band
   (`evals/drift.py`).
7. Reasons: the three sensors that were strongest in most of the 24 hours before the alarm. For faults whose description names
   a part, is a sensor of that part among them? The words are fixed in `evals/measure.py`; compared with three sensors
   drawn at random.
8. Money: see below.
9. Controls on the chosen normal behaviour model: without the comparison with the recent weeks; no wind speed among the
   inputs; no load at all; a random instead of a blocked split of the healthy year; the status as an input.

10. Was the turbine still running? Of the faults announced a day ahead, how many had an average power of at least 1% of
    the rated one in the 24 hours before the alarm. Added while the test was computing and before any of its results was
    read: the chart of event 40, a turbine for choosing, showed an alarm nine days before the dated fault, but the rotor
    had stopped by then. An announcement of that kind is worth less than the days ahead say.

## Money, all assumptions

- A turbine has 1.1 major repairs and 0.3 major replacements a year (Carroll, McDonald, McMillan 2016, about 350 offshore
  turbines). Only these 1.4 can be announced. Minor repairs are left out.
- A visit for nothing costs 5,000: a boat costs 2,000 to 4,000 pounds a day (Reuters Events 2019), plus the crew. **My
  assumption.**
- A fault announced at least a day ahead saves 20,000 over a surprise. **My assumption**, shown for 5,000 to 100,000 as well. For
  scale: the material of a gearbox replacement costs 230,000 euros on average, of a major repair mostly 1,000 to 5,000 (same
  paper).

The result is the table of alarm frequency against saving, not one number.

## What was chosen (`tuned.json`)

| | quiet: at most five false alarms | announced a day ahead, of 17 | false alarms |
|---|---|---|---|
| Limit | temperature above outside, mean of 72 h, one sensor, both sides | 9 | 5 |
| Normal behaviour | errors against the recent weeks, temperatures, mean of 24 h, two sensors, both sides | 10 | 5 |
| Chronos-3 | mini, last 56 days, temperatures, mean of 24 h, one sensor, both sides | 10 | 5 |

The three-step ladder is flat already here. I expect small differences and wide intervals with 28 faults, and will not
change the plan because of it. These counts were the best of many ways of counting on the same few faults, so they are
too good; the test says by how much.

The browser demonstration is smaller than the chosen method: one bearing, one sensor, against the healthy year only.
