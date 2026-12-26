# Wind Turbine Early Fault ML

An independent portfolio project, not an employer's system or data. Not for operating a turbine.

## Purpose

**The problem.** A wind turbine, above all one at sea, is far away, and a visit costs a boat and a crew. A fault known days ahead
can be planned for; a false alarm sends the boat for nothing. **The data** is public: ten-minute sensor records of three real
wind farms, with a list of their faults. **The method:** learn what each sensor reads in a healthy turbine, and ring when it
stays away from that. A trained model, a ready-made neural network and a plain limit get the same alarm rule and one test on
turbines kept aside until the end. **What it is for:** to show an early warning from the raw data to its cost, with the
mistakes that make such systems look better than they are.

**[Walkthrough notebook](walkthrough.ipynb)**: the project as a lesson, step by step: exploring the data, honest splits, scaling, the
models from KNN to LightGBM, rare faults and why accuracy misleads. Run from top to bottom on GitHub Actions. To open it
yourself: `uv run --group notebook --with jupyterlab jupyter lab walkthrough.ipynb`.

## In short

How many days ahead can a wind turbine fault be announced from the turbine's own sensors, how many false alarms does that
cost, and does a ready-made foundation model for time series beat a model that was trained on the turbine itself?

**The short answer: the plainest method did best, and nothing did well.** A limit on "temperature above the outside air"
announced <!--=quiet/threshold/caught a day ahead:n-->14<!--/--> of <!--=events/test/faults:n-->28<!--/--> faults at least a day
ahead, at <!--=quiet/threshold/false alarms per turbine year:f1-->6.3<!--/--> false alarms per turbine and year. The trained
model announced <!--=quiet/normal/caught a day ahead:n-->13<!--/--> at
<!--=quiet/normal/false alarms per turbine year:f1-->11.3<!--/-->, Chronos-3
<!--=quiet/foundation/caught a day ahead:n-->10<!--/--> at <!--=quiet/foundation/false alarms per turbine year:f1-->5.6<!--/-->. With
so few faults no difference in the faults announced can be shown. But only the limit rang more often before faults than
the same alarms would with the labels exchanged (p = <!--=quiet/threshold/exchanged/p of announced:f3-->0.020<!--/-->, weak evidence
when three methods are tried).

![Faults announced against false alarms](docs/trade.svg)

```mermaid
flowchart LR
  A[Healthy year<br/>of a turbine] --> B[What should each<br/>sensor read now?]
  W[Wind, power,<br/>speed, weather] --> B
  B --> C[Measured minus<br/>expected]
  C --> D[Lasting deviation,<br/>1 = largest 1% of<br/>the healthy year]
  D -- 12 hours over<br/>the limit --> E[Alarm, with<br/>its sensors]
  E --> F[A week of silence:<br/>one visit]
```

## Results

20 turbines, looked at once after the split, the settings and the [plan](docs/ANALYSIS_PLAN.md) were committed. All three
methods feed the same alarm rule. Brackets hold 95% intervals from drawing turbines again; "not shown" means that the
interval of a difference includes zero.

<!-- table ladder -->
| Method | Announced a day ahead | Alarms at random would hit | Turbine still running | Median days ahead | False alarms per turbine year | Calm windows with an alarm | CARE score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Limit on the temperature above outside | 14 of 28 (33% to 69%) | 5.8 | 13 | 15.6 | 6.3 (3.1 to 10.4) | 9 of 28 | 0.577 |
| Normal behaviour, LightGBM per sensor | 13 of 28 (29% to 62%) | 8.8 | 13 | 7.4 | 11.3 (6.4 to 17.4) | 13 of 28 | 0.548 |
| Chronos-3 mini, not trained on turbines | 10 of 28 (21% to 50%) | 5.3 | 9 | 2.5 | 5.6 (2.6 to 9.3) | 7 of 28 | 0.541 |
<!-- /table -->

<!-- table differences -->
| Paired difference | Faults announced, points | False alarms per turbine year | CARE score |
| --- | ---: | ---: | ---: |
| Normal behaviour against the limit | -4 (-27 to +19), not shown | +5.0 (-1.7 to +12.2), not shown | -0.030 (-0.094 to +0.036), not shown |
| Chronos-3 against normal behaviour | -11 (-30 to +9), not shown | -5.6 (-10.5 to -0.7) | -0.007 (-0.071 to +0.058), not shown |
| Chronos-3 against the limit | -14 (-29 to +0), not shown | -0.6 (-5.1 to +3.5), not shown | -0.037 (-0.113 to +0.041), not shown |
<!-- /table -->

### Do the alarms know anything?

The labels "fault" and "calm" change places between the windows of a farm, 5,000 times:

<!-- table chance -->
| Method | Windows of faults with an alarm | Labels exchanged | p | Earliness | Labels exchanged | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Limit on the temperature above outside | 14 | 9.8 | 0.020 | 0.194 | 0.131 | 0.035 |
| Normal behaviour, LightGBM per sensor | 13 | 11.7 | 0.323 | 0.129 | 0.114 | 0.311 |
| Chronos-3 mini, not trained on turbines | 10 | 8.3 | 0.219 | 0.089 | 0.060 | 0.049 |
<!-- /table -->

The limit passes. For the trained model and for Chronos-3 the number of windows with an alarm is what chance gives. Two
questions about the days ahead:

- **Was the deviation new?** Often not. In <!--=from the start/threshold/faults:n-->8<!--/--> of the windows before a fault the
  limit rings within the first two days, against <!--=from the start/threshold/calm:n-->1<!--/--> of the
  <!--=events/test/calm:n-->28<!--/--> calm ones. The window opens on a turbine that is already unusual, and how long it had been
  so cannot be seen.
- **Was the turbine still running?** Yes, in <!--=running/threshold/announced while running:n-->13<!--/--> of the
  <!--=running/threshold/announced:n-->14<!--/--> cases of the limit it made power on the day before the alarm. I had feared the opposite
  because of the example below.

### One fault

![The course of one fault and its alarm](docs/example.svg)

A warning about counting days, from one of the turbines for choosing. The alarm came <!--=example/alarms/0/days before:f1-->9.1<!--/--> days before the date of the
fault, which sounds good. But the rotor stood still by then, and the bearing sensor then showed 205 °C for four days on a
cold machine: a broken sensor or wire, not heat.

### How many alarms to allow

Faults announced; false alarms per turbine year. The limit of each rule is set on healthy years only, without any fault:

<!-- table budgets -->
| Alarms a year allowed in healthy years | Limit on the temperature above outside | Normal behaviour, LightGBM per sensor | Chronos-3 mini, not trained on turbines |
| --- | ---: | ---: | ---: |
| 1 | 13; 2.5 | 3; 3.1 | 10; 5.6 |
| 2 | 14; 6.3 | 7; 4.4 | 13; 7.5 |
| 4 | 15; 9.4 | 9; 8.2 | 14; 11.3 |
| 8 | 18; 14.4 | 13; 11.3 | 16; 14.4 |
| 12 | 19; 16.9 | 15; 15.7 | 17; 17.6 |
| 24 | 28; 17.6 | 25; 23.2 | 18; 25.7 |
<!-- /table -->

Read the lower lines with care. An alarm that starts with the window and never stops counts as one false alarm per calm
window: it would announce every fault at <!--=never stops/false alarms per turbine year:f1-->17.6<!--/--> false alarms a year. The
CARE score catches that trick, a count of alarms does not.

### Is the promise kept?

<!-- table promise -->
| Alarms per turbine year | Promised | Healthy years of the test turbines | Calm windows of the test turbines |
| --- | ---: | ---: | ---: |
| Limit on the temperature above outside, farm A | 2 | 0.9 | 3.4 |
| Limit on the temperature above outside, farm B | 2 | 1.3 | 6.0 |
| Limit on the temperature above outside, farm C | 2 | 2.0 | 7.5 |
| Normal behaviour, LightGBM per sensor, farm A | 8 | 9.2 | 6.8 |
| Normal behaviour, LightGBM per sensor, farm B | 8 | 8.8 | 4.0 |
| Normal behaviour, LightGBM per sensor, farm C | 8 | 8.6 | 17.6 |
| Chronos-3 mini, not trained on turbines, farm A | 1 | 0.7 | 6.8 |
| Chronos-3 mini, not trained on turbines, farm B | 1 | 0.9 | 0.0 |
| Chronos-3 mini, not trained on turbines, farm C | 1 | 1.0 | 8.8 |
<!-- /table -->

In healthy years the limits hold on turbines they were not set on. In the calm windows that follow, they ring two to nine
times as often in farm C, though the errors hardly grew
(<!--=promise/normal/error in the healthy year:f2-->1.85<!--/--> °C in the healthy years,
<!--=promise/normal/error in calm windows:f2-->1.84<!--/--> °C in calm windows, trained model). I do not know why, and it is the most useful
thing to find out next: the number of false alarms in healthy years says little about the one to expect.

### From farm to farm

A rule and its limit, chosen in one farm and used in another (trained model per turbine; announced; false alarms per turbine
year; CARE score):

<!-- table travelling rules -->
| Rule and limit chosen in | used in farm A | used in farm B | used in farm C |
| --- | ---: | ---: | ---: |
| Farm A | 2 of 7; 10.2; 0.471 | 3 of 4; 9.9; 0.542 | 9 of 17; 20.1; 0.528 |
| Farm B | 4 of 7; 10.2; 0.587 | 2 of 4; 13.9; 0.547 | 12 of 17; 25.1; 0.557 |
| Farm C | 1 of 7; 0.0; 0.522 | 0 of 4; 0.0; 0.000 | 5 of 17; 2.5; 0.536 |
<!-- /table -->

A trained model, used in another farm, on the parts that both farms measure:

<!-- table travelling models -->
| From farm to farm | Mean error, own / foreign model, °C | Own model | Foreign model, own scale | Everything foreign |
| --- | ---: | ---: | ---: | ---: |
| A to B | 2.9 / 11.7 | 1 of 4; 2.0 | 0 of 4; 2.0 | 4 of 4; 23.9 |
| A to C | 1.8 / 17.6 | 3 of 17; 5.0 | 2 of 17; 0.0 | 11 of 17; 31.4 |
| B to A | 2.6 / 13.6 | 1 of 7; 10.2 | 0 of 7; 0.0 | 1 of 7; 20.3 |
| B to C | 1.1 / 11.7 | 3 of 17; 1.3 | 0 of 17; 1.3 | 5 of 17; 16.3 |
| C to A | 2.7 / 19.9 | 1 of 7; 6.8 | 0 of 7; 0.0 | 6 of 7; 44.0 |
| C to B | 2.1 / 13.4 | 0 of 4; 0.0 | 0 of 4; 0.0 | 4 of 4; 43.7 |
<!-- /table -->

A rule can travel, with a different number of false alarms. A model cannot: the same part sits elsewhere and runs at another
temperature, so a foreign model is wrong by 12 to 20 °C. Scaled on the turbine itself it goes silent, unscaled it rings far
too often.

### By farm

<!-- table farms -->
| Announced; false alarms per turbine year | Farm A | Farm B | Farm C |
| --- | ---: | ---: | ---: |
| Limit on the temperature above outside | 3 of 7, 3.4 | 3 of 4, 6.0 | 8 of 17, 7.5 |
| Normal behaviour, LightGBM per sensor | 2 of 7, 6.8 | 1 of 4, 4.0 | 10 of 17, 17.6 |
| Chronos-3 mini, not trained on turbines | 1 of 7, 6.8 | 0 of 4, 0.0 | 9 of 17, 8.8 |
<!-- /table -->

### Ageing

Healthy years only. The model learns from the first six months and is then judged on the next six; the figures by month are the
share of readings inside its 90% band.

<!-- table ageing -->
| Trained again | Month 7 | Month 8 | Month 9 | Month 10 | Month 11 | Month 12 | Error in month 12, °C | Alarms per turbine year |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| never | 86% | 85% | 84% | 84% | 81% | 82% | 2.53 | 19.4 |
| every month | 86% | 87% | 88% | 89% | 87% | 88% | 2.14 | 17.6 |
| under 80% in the band | 86% | 85% | 86% | 86% | 84% | 85% | 2.40 | 20.4 |
| PSI of the outside temperature | 3.15 | 2.82 | 3.34 | 3.16 | 2.94 | 3.68 |  |  |
| PSI of the wind | 0.54 | 0.22 | 0.47 | 0.42 | 0.43 | 0.49 |  |  |
<!-- /table -->

Half a year is too short to learn from: the model has not seen the other half (a PSI over 0.25 counts as a large shift, here
it is about 3), and the alarms are more than twice as many as the eight a year that were allowed. New training every month
brings the band back and hardly fewer alarms. The rule "under 80% in the band" fired
<!--=ageing/trainings by the rule:f1-->0.6<!--/--> times per turbine and did not help. A whole year first, then retraining, is the lesson.

### What it is worth

Money saved per turbine and year, minus the visits for nothing. **All prices are assumptions**: a visit for nothing costs 5,000;
a turbine has 1.4 larger faults a year (Carroll et al. 2016); what an announcement saves is open, so four values are shown.

<!-- table money -->
| Method, alarms a year allowed | Announced | Visits for nothing a year | Saving 5k a fault | Saving 20k a fault | Saving 50k a fault | Saving 100k a fault | Pays from a saving of |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Limit on the temperature above outside, 1 | 46% | 2.5 | -9k | +0k | +20k | +52k | 19,303 |
| Limit on the temperature above outside, 4 | 54% | 9.4 | -43k | -32k | -10k | +28k | 62,734 |
| Limit on the temperature above outside, 12 | 68% | 16.9 | -80k | -66k | -37k | +10k | 89,148 |
| Normal behaviour, LightGBM per sensor, 1 | 11% | 3.1 | -15k | -13k | -8k | -1k | 104,556 |
| Normal behaviour, LightGBM per sensor, 4 | 32% | 8.2 | -39k | -32k | -18k | +4k | 90,615 |
| Normal behaviour, LightGBM per sensor, 12 | 54% | 15.7 | -75k | -63k | -41k | -3k | 104,556 |
| Chronos-3 mini, not trained on turbines, 1 | 36% | 5.6 | -26k | -18k | -3k | +22k | 56,460 |
| Chronos-3 mini, not trained on turbines, 4 | 50% | 11.3 | -53k | -42k | -21k | +14k | 80,658 |
| Chronos-3 mini, not trained on turbines, 12 | 61% | 17.6 | -84k | -71k | -45k | -3k | 103,326 |
<!-- /table -->

Only the limit with one alarm a year breaks even at my assumption of 20,000. More alarms find more faults and lose money.
The visits decide, not the model.

### Does it name the part?

The three sensors that stood out most before the alarm, for faults whose description names a part:

<!-- table reasons -->
| Fault, in the publisher's words | Farm | Days ahead | Strongest sensors | Named it |
| --- | ---: | ---: | ---: | ---: |
| Hydraulic group | A | 6.2 | Temperature inside generator in stator windings phase 1, Temperature in the hub controller | no |
| Generator bearing failure | A | 10.0 | Temperature in HV transformer phase L1, Temperature in HV transformer phase L2, Temperature in HV transformer phase L3 | no |
| high temperature in transformer cell | B | 11.9 | Transformer cell temperature, Hub temperature, Slip ring temperature Generator | yes |
| Failure due to Rotorbrake and Hydraulic problemes - Hydraulic pump A disabeld, 2h later turbine back in production - Analysis indicates a longer anomaly in temp_hydraulic_oil_tank_1_average until 15.01.2024 which is neither confirmed nor refuted. | C | 4.1 | Hydraulic oil tank temperature 2, Temperature of stator winding W2, Hydraulic oil tank temperature 1 | yes |
| P20_spinner_carbonbrush defekt + P20_Accumulators_hydraulic system | C | 19.7 | Board temperature, Rotor bearing temperature 3, Rotor bearing temperature 2 | no |
| Pitchfailure - defect Beckhoffcard, Axis 2, rectified on 23/01 - Anomalie liegt aber länger an als der Fehler, Batterien waren ok | C | 6.0 | Axis1 Motor temperature KTY84 | yes |
| Randomn small failures regarding pitch resulting in a longer standstill due to a defect pitch encoder (26/02) | C | 17.6 | Axis 2 Motor temperature PT100, Axis2 Motor temperature KTY84, Water temperature flow TT1 | yes |
| Valve in water cooling system was left in wrong position after maintenance actions on 05-08-2020 | C | 20.9 | Board temperature, Oil temperature 2 main transformer | no |
| Failure 2023-04-05 03:30 - defective coupling between gear oil pump and motor | C | 2.1 | Hydraulic oil tank temperature 2, Hydraulic oil tank temperature 1 | no |
| Communication and Pitchfailure - slip ring and Beckhoff card | C | 8.6 | Oil temperature 2 main transformer, Temperature cooling air exit | no |
| Turbine has some issues with overpressure on the main transformer | C | 53.8 | Electrical cabinet temperature 3/4 | no |
| WEC in failure - hub battery charger defect | C | 0.4 | Board temperature, Hydraulic oil tank temperature 2, Temperature platform TBC200 | no |
| WEC in failure with pitch battery issues - rewiring | C | 2.9 | Board temperature, Temperature platform TBC200, Air temp. transformer container | no |
<!-- /table -->

<!--=reasons/part among the three:n-->4<!--/--> of <!--=reasons/with a named part:n-->13<!--/-->. Three sensors drawn at random would
name <!--=reasons/expected from any three:f1-->3.8<!--/-->. The reasons are not a diagnosis.

### Against published results

With the settings that gave the highest CARE score on the turbines for choosing:

<!-- table best score -->
| Method | Coverage | Accuracy | Reliability | Earliness | CARE score | Announced a day ahead | False alarms per turbine year |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Limit on the temperature above outside | 0.168 | 0.926 | 0.550 | 0.126 | 0.539 (0.472 to 0.604) | 12 of 28 | 6.9 |
| Normal behaviour, LightGBM per sensor | 0.242 | 0.902 | 0.491 | 0.163 | 0.540 (0.456 to 0.614) | 9 of 28 | 8.2 |
| Chronos-3 mini, not trained on turbines | 0.335 | 0.861 | 0.500 | 0.274 | 0.566 (0.485 to 0.642) | 17 of 28 | 19.4 |
<!-- /table -->

The publisher's autoencoder reaches 0.62 on average (0.64 at best per farm) in its
[own notebook](https://github.com/AEFDI/EnergyFaultDetector), and 0.66 in the
[paper](https://doi.org/10.3390/data9120138). Those use all 95 events, mine the 56 of the turbines I had not touched, so
the numbers are neighbours and not rivals. On the turbines for choosing the same three settings had
<!--=best score/threshold/choice/on the turbines for choosing/care:f2-->0.60<!--/-->,
<!--=best score/normal/choice/on the turbines for choosing/care:f2-->0.64<!--/--> and
<!--=best score/foundation/choice/on the turbines for choosing/care:f2-->0.61<!--/-->: what was lost since is the price of choosing among
many rules with 17 faults.

### Controls

<!-- table controls -->
| Control | Error in the healthy year, °C | Announced a day ahead | False alarms per turbine year | CARE score | False alarms with the limits of the first line |
| --- | ---: | ---: | ---: | ---: | ---: |
| The method as it was chosen | 1.85 | 13 of 28 | 11.3 | 0.548 | 18 |
| Without the comparison with the recent weeks | 1.92 | 14 of 28 | 11.3 | 0.552 | 19 |
| Without the wind speed | 2.00 | 13 of 28 | 9.4 | 0.556 | 15 |
| Without wind, power and rotor speed | 6.01 | 13 of 28 | 11.3 | 0.531 | 16 |
| Healthy year split at random | 1.37 | 17 of 28 | 15.7 | 0.582 | 26 |
<!-- /table -->

- **The load hardly matters for the alarms.** Without wind, power and speed the error is three times as large and as many
  faults are announced. That explains why the plain limit keeps up: what is visible here is large and lasts long.
- **A random split flatters.** Neighbouring hours are alike, so the healthy year looks better predicted than it is
  (<!--=controls/recent-random/error in the healthy year:f2-->1.37<!--/--> instead of
  <!--=controls/normal-recent/error in the healthy year:f2-->1.85<!--/--> °C), and with the same limits the false alarms rise from
  <!--=controls/normal-recent/false alarms with the limits of the real model:n-->18<!--/--> to
  <!--=controls/recent-random/false alarms with the limits of the real model:n-->26<!--/-->.
- **The comparison with the recent weeks** looked best on 17 faults and changed nothing on the test.

| Other control | Expected | Found |
| --- | --- | --- |
| The turbine's status as the only input, farm A | a perfect score that means nothing | <!--=controls/status as input, farm A/caught a day ahead:n-->7<!--/--> of <!--=controls/status as input, farm A/faults:n-->7<!--/--> faults, <!--=controls/status as input, farm A/false alarms:n-->0<!--/--> false alarms |
| A column that knows the answer | the training stops | it stops, `tests/test_product.py` |

The first line is a trap of the data set: in farm A the status was written afterwards from the fault logbook. Every model
that reads it wins.

### Cost

<!-- table cost -->
| Seconds for one turbine: healthy year and window | Farm A | Farm B | Farm C | Memory, GB |
| --- | ---: | ---: | ---: | ---: |
| Limit on the temperature above outside | 1.9 | 2.4 | 0.3 | 0.5 |
| Normal behaviour, LightGBM per sensor | 13.2 | 14.5 | 68.9 | 0.5 |
| Chronos-3 mini, not trained on turbines | 100.3 | 117.4 | 284.9 | 3.4 |
<!-- /table -->

Four processor cores of GitHub Actions, no graphics card. Chronos-3 needs no training and still takes longer, and its
verdict comes once a day.

## Try it

```bash
uv sync && uv run turbine train        # one turbine out of the publisher's archive (no account), about a minute
uv run turbine watch                   # the weeks before its fault: alarms and their sensors
uv run turbine serve                   # http://127.0.0.1:8000/docs
```

Other turbines: `--event` with a number of the data set. The service takes hourly readings, refuses impossible values and gaps,
and names inputs outside the training year. [web/](web) holds a small model of one bearing that runs in a browser without a
server; a test holds JavaScript and Python to the same numbers. Use and limits: [model card](docs/MODEL_CARD.md).

To repeat the experiments: `data.yml` once (reads 5.5 GB from Zenodo in parts), then `experiments.yml` and `analysis.yml`, with
`evals/score.py`, `travel.py`, `drift.py`, `tune.py`, `measure.py` and `readme.py`. CI turns red when a number on this page is
not the measured one. `quality.yml` trains the example again and turns red if its alarm comes later than eight days ahead.

## Decisions, and what did not work

- **The product is the trained model, although the limit won.** It was built and fixed before the test. For real use I would
  start with the limit at one alarm a year and ask for more faults before trusting anything else.
- **Chronos-3 without training is not better here.** It is given the weather and the load of the day, as the others are, and it
  reads the 56 days before: a fault that grows slowly becomes its new normal. Keeping it on the last healthy weeks was worse in
  the pilot.
- **Turbines are kept apart, not years.** The publisher moved the dates of each event, so there is no order in time between
  events. Inside an event the past always comes first.
- **An autoencoder** is left out; the publisher's own result is quoted instead.

## Changes to the plan

All in the history. While the test was computing and before any result was read: the check whether the turbine was still running,
and the cap of false alarms for the rules that travel. After the test: the alarms that ring from the start, and the alarm that
never stops. No setting and no method was changed after the test.

## Limits

- 28 faults in 20 turbines. A difference of less than about 20 points in the faults announced cannot be seen.
- Turbines A10 and B6 were opened while the reader was written, so they were put on the side for choosing.
- The healthy year is healthy because the publisher says so. The windows are 4 to 98 days long; a fault that announces itself
  earlier cannot be seen, and days ahead cannot be longer than the window.
- "Fault" ranges from a damaged gearbox to a missing cap. Many could not be seen in any temperature.
- The publisher's readme counts 44 faults and 51 calm events, the lists 45 and 50. I follow the lists.
- Money: materials and crew vary by a factor of ten; the table shows the shape, not a business case.

## Data and licences

[CARE to Compare](https://zenodo.org/records/15846963), version 6, by Christian Gück and Cyriana Roelofs (Fraunhofer IEE), [CC BY-SA
4.0](https://creativecommons.org/licenses/by-sa/4.0/), described in [Data 9(12), 138](https://doi.org/10.3390/data9120138): 36 turbines, farm A onshore in Portugal (from EDP open
data), B and C offshore in Germany. No row of it is in this repository; for the
second chart there are 32 days of hourly means of one bearing. What is derived from the data is under the same licence,
**CC BY-SA 4.0**: the charts in `docs/`, the results in `evals/results/` and the model in `web/model.json` (aggregated to hours or
scores, and trained). The code is MIT.

[Chronos-3 mini](https://huggingface.co/amazon/chronos-3-mini) (`amazon/chronos-3-mini`, Amazon, Apache-2.0). Its card lists the
training data, among them other wind farms, but not this data set, EDP or Fraunhofer. That is the publisher's statement; I
cannot check it.

Failure rates: Carroll, McDonald and McMillan 2016, [Wind Energy 19(6)](https://doi.org/10.1002/we.1887). Boats: 2,000 to 4,000
pounds a day, Reuters Events, 7 March 2019. The CARE score is computed as in the publisher's code and tested against it.
