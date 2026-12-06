# Bosch line setup + functions used by the app
# values are from Stage 4 (parameters) and Stage 6 (warm up)

import numpy as np
import pandas as pd

import model as M

STAGES = ["S0", "S1", "S2-3", "S4-5", "S6-7", "S8", "S9-11"]
CT = 10.86            # cycle time in seconds (Bosch data, stage 4)
MTTR = 19.38 * CT     # mean repair time in seconds (Yu and Matta 2016)
WARM = 2000           # warm up in seconds (Welch method, stage 6)
DELTA = 0.10          # 10% speed up for ground truth
METHODS = ["utilisation", "queue length", "active period", "turning point"]

SCENARIOS = {
    "Baseline": dict(buffer=5, breakdowns=True, e=0.8571),
    "No breakdowns": dict(buffer=5, breakdowns=False, e=0.8571),
    "e = 0.90": dict(buffer=5, breakdowns=True, e=0.90),
    "Buffer 50": dict(buffer=50, breakdowns=True, e=0.8571),
}


def mttf_for(e):
    # e = MTTF / (MTTF + MTTR)  ->  MTTF = e/(1-e) * MTTR
    return e / (1 - e) * MTTR


def speeds_from(settings):
    sp = [1.0] * len(STAGES)
    if settings["stage"] != "None":
        sp[STAGES.index(settings["stage"])] = 1 + settings["change"] / 100
    return sp


def make_line(settings, seed, speed):
    n = len(STAGES)
    if settings["breakdowns"]:
        return M.ProductionLine(STAGES, [CT] * n, [settings["buffer"]] * (n - 1), seed=seed, speed=speed,
                                mtbf=[mttf_for(settings["e"])] * n, mttr=[MTTR] * n,
                                uptime_shape=0.7, downtime_shape=1.3)
    return M.ProductionLine(STAGES, [CT] * n, [settings["buffer"]] * (n - 1), seed=seed, speed=speed)


def analyse(states, arrivals, departures, buffers, start, end):
    u, u_pick = M.utilisation_method(states, STAGES, start, end)
    q, q_pick = M.queue_method(buffers, STAGES, start, end)
    ap, ap_pick, mom = M.active_period_method(states, STAGES, start, end)
    tp, tp_pick = M.turning_point_method(states, STAGES, start, end)

    # number of times the momentary bottleneck changes
    b = mom["bottleneck"].tolist()
    changes = 0
    for i in range(1, len(b)):
        if b[i] is not None and b[i - 1] is not None and b[i] != b[i - 1]:
            changes += 1

    hours = (end - start) / 3600
    return {
        "throughput": M.throughput_per_hour(departures, start, end) * 60,  # parts per hour (time is in s)
        "wip": M.wip_average(arrivals, departures, start, end),
        "changes_per_hour": changes / hours,
        "shares": M.state_shares(states, STAGES, end, start=start),
        "picks": {"utilisation": u_pick, "queue length": q_pick,
                  "active period": ap_pick, "turning point": tp_pick},
        "queue": q, "active_period": ap, "turning_point": tp, "momentary": mom,
    }


def run(settings, seed):
    end = WARM + settings["hours"] * 3600
    line = make_line(settings, seed, speeds_from(settings))
    states, arrivals, departures = line.run(until=end)
    buffers = line.log.buffer_table()
    out = analyse(states, arrivals, departures, buffers, WARM, end)
    out.update(settings=settings, seed=seed, start=WARM, end=end,
               states=states, departures=departures, buffers=buffers)
    return out


def ground_truth(settings, reps, seed0, progress=None):
    # for every replication: 1 base run + 7 runs with one stage 10% faster (same seed)
    # stage with the biggest throughput gain = true bottleneck
    base = speeds_from(settings)
    end = WARM + settings["hours"] * 3600
    gains = np.zeros((reps, len(STAGES)))
    rows = []
    count = 0
    for r in range(reps):
        seed = seed0 + r
        line = make_line(settings, seed, base)
        st, ar, dep = line.run(until=end)
        res = analyse(st, ar, dep, line.log.buffer_table(), WARM, end)
        th0 = res["throughput"]
        for k in range(len(STAGES)):
            sp = list(base)
            sp[k] = sp[k] * (1 - DELTA)
            _, _, d = make_line(settings, seed, sp).run(until=end)
            th = M.throughput_per_hour(d, WARM, end) * 60
            gains[r, k] = (th / th0 - 1) * 100
            count += 1
            if progress:
                progress(count / (reps * len(STAGES)))
        row = {"rep": r + 1, "seed": seed, "throughput": round(th0, 1),
               "true bottleneck": STAGES[int(np.argmax(gains[r]))]}
        row.update(res["picks"])
        rows.append(row)

    mean = gains.mean(axis=0)
    ci = np.array([M.ci95(gains[:, k])[1] for k in range(len(STAGES))])
    best = int(np.argmax(mean))
    # if another stage's CI overlaps the best one -> tie (report fig 3.1)
    tied = [STAGES[k] for k in range(len(STAGES)) if k != best and mean[k] + ci[k] >= mean[best] - ci[best]]
    per_rep = pd.DataFrame(rows)
    hit = {m: (per_rep[m] == per_rep["true bottleneck"]).mean() for m in METHODS}
    return {"mean": mean, "ci": ci, "best": STAGES[best], "tied": tied, "per_rep": per_rep, "hit": hit}


def snapshot_data(res, t0, t1):
    # state of every stage / buffer between t0 and t1, used for the line drawing
    states = res["states"]
    buffers = res["buffers"]
    mom = res["momentary"]
    data = {"stage_t": [], "stage_s": [], "buf_t": [], "buf_l": []}
    for s in STAGES:
        d = states[(states.station == s) & (states.time <= t1)]
        data["stage_t"].append(d.time.to_numpy())
        data["stage_s"].append(d.state.to_numpy())
    for b in range(len(STAGES) - 1):
        d = buffers[(buffers.buffer == b) & (buffers.time <= t1)]
        data["buf_t"].append(d.time.to_numpy())
        data["buf_l"].append(d.level.to_numpy())
    m = mom[(mom.end > t0) & (mom.start < t1)]
    data["bn_start"] = m.start.to_numpy()
    data["bn"] = m.bottleneck.to_numpy()
    data["dep"] = res["departures"].time.to_numpy()
    return data


def state_at(data, t):
    stage_state = []
    for k in range(len(STAGES)):
        i = np.searchsorted(data["stage_t"][k], t, side="right") - 1
        stage_state.append(data["stage_s"][k][i] if i >= 0 else "starved")
    levels = []
    for b in range(len(STAGES) - 1):
        i = np.searchsorted(data["buf_t"][b], t, side="right") - 1
        levels.append(int(data["buf_l"][b][i]) if i >= 0 else 0)
    i = np.searchsorted(data["bn_start"], t, side="right") - 1
    bn = data["bn"][i] if i >= 0 else None
    done = int(np.searchsorted(data["dep"], t, side="right"))
    return stage_state, levels, bn, done
