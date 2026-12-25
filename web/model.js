// Runs web/model.json in the browser: one bearing of one wind turbine. No libraries, no network,
// nothing that is typed is sent anywhere. A demonstration, not a tool for running a turbine.
//
// watch(model, hours) returns, as src/wind_turbine_early_fault/webmodel.py does,
//   hours: for every hour the expected temperature, the strength of the lasting deviation
//          (1 = the largest 1% of a healthy year) and the level of the counter
//   alarm: the number of hours after which the alarm is raised, or null
// Each hour is { wind, power, speed, outside, measured }: m/s, share of rated power, rotor rpm, °C, °C.

export function expected(model, row) {
  let total = 0;
  for (const nodes of model.trees) {
    let node = nodes[0];
    while (node.length > 1) node = nodes[row[model.columns[node[0]]] <= node[1] ? node[2] : node[3]];
    total += node[0];
  }
  return total;
}

export function watch(model, hours) {
  const names = model.columns.filter((c) => !c.includes("_"));
  const halves = [3, 12];
  const top = halves.map(() => names.map(() => 0));
  const bottom = halves.map(() => 0);
  const errors = [];
  const out = [];
  let level = 0;
  let alarm = null;
  hours.forEach((hour, at) => {
    const row = {};
    for (const c of names) row[c] = hour[c];
    halves.forEach((half, h) => {
      const keep = 0.5 ** (1 / half);
      bottom[h] = bottom[h] * keep + 1;
      names.forEach((c, i) => {
        top[h][i] = top[h][i] * keep + hour[c];
        row[`${c}_${half}h`] = top[h][i] / bottom[h];
      });
    });
    const should = expected(model, row);
    errors.push(hour.measured - should);
    const recent = errors.slice(-model.window);
    let strength = 0;
    if (recent.length >= Math.max(1, Math.floor(model.window / 3))) {
      const mean = recent.reduce((a, b) => a + b, 0) / recent.length;
      strength = Math.abs(mean - model.middle) / model.size;
    }
    level = Math.max(0, Math.min(10 * model.hold, level + (strength > model.limit ? 1 : -1)));
    if (level >= model.hold && alarm === null) alarm = at + 1;
    out.push({ expected: should, strength, level });
  });
  return { hours: out, alarm };
}

// Names of the inputs that lie outside anything the model has seen.
export function outside(model, hour) {
  return Object.keys(model.limits).filter(
    (k) => hour[k] < model.limits[k][0] || hour[k] > model.limits[k][2],
  );
}

// An invented course of weather for the demonstration, the same for the same seed. The load follows
// the wind on a plain power curve; `drift` adds that many degrees per day to the bearing from day
// `from` on. The healthy reading is what the model expects, plus noise of its usual error.
export function invent(model, { days = 30, wind = 7, outside = 12, drift = 1, from = 10, seed = 1 } = {}) {
  let state = seed >>> 0;
  const random = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const clip = (v, k) => Math.min(model.limits[k][2], Math.max(model.limits[k][0], v));
  const hours = [];
  let gust = 0;
  for (let h = 0; h < days * 24; h++) {
    gust = 0.95 * gust + 0.6 * (random() + random() + random() - 1.5);
    const w = clip(wind + 2.5 * gust, "wind");
    const load = Math.min(1, Math.max(0, (w - 3) / 9)) ** 2;
    const o = clip(outside + 4 * Math.sin(((h % 24) - 9) / 24 * 2 * Math.PI), "outside");
    const top = model.limits.speed[2];
    const speed = w < 3 ? 0 : clip(top * Math.min(1, 0.55 + 0.6 * load), "speed");
    hours.push({ wind: w, power: clip(load, "power"), speed, outside: o, measured: 0 });
  }
  const calm = watch(model, hours).hours;
  return hours.map((hour, h) => ({
    ...hour,
    measured:
      calm[h].expected + model.middle + 1.5 * model.mean_error * (random() - 0.5) * 2 +
      Math.max(0, h / 24 - from) * drift,
  }));
}
