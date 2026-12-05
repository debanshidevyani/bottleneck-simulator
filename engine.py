"""Runs the Bosch line, applies the four methods, and finds the ground truth.

Every value below comes from Stage 4 (parameters) and Stage 6 (warm-up); see the
"Model and sources" tab of the app.
"""
import numpy as np
import pandas as pd

import model as M

STAGES = ["S0", "S1", "S2-3", "S4-5", "S6-7", "S8", "S9-11"]
CT = 10.86                      # s per part, Bosch data (Stage 4)
MTTR = 19.38 * CT               # mean repair, s (Yu and Matta 2016, Table 2)
UPTIME_SHAPE, DOWNTIME_SHAPE = 0.7, 1.3   # Law (2015), Sec. 14.4
WARM = 2000                     # s, Welch's method on the Bosch line (Stage 6)
DELTA = 0.10                    # ground truth: each stage 10% faster in turn (report 3.6)
METHODS = ["utilisation", "queue length", "active period", "turning point"]

PRESETS = {
    "Baseline": {"buffer": 5, "breakdowns": True, "e": 0.8571},
    "No breakdowns": {"buffer": 5, "breakdowns": False, "e": 0.8571},
    "Efficiency 0.90": {"buffer": 5, "breakdowns": True, "e": 0.90},
    "Buffer 50": {"buffer": 50, "breakdowns": True, "e": 0.8571},
}


def mttf_for(e):
    """Mean busy time to failure that gives efficiency e with the fixed mean repair (Law 2015)."""
    return e / (1 - e) * MTTR


def make_line(cfg, seed, speed=None):
    speed = list(speed) if speed is not None else [1.0] * len(STAGES)
    kw = {}
    if cfg["breakdowns"]:
        kw = {"mtbf": [mttf_for(cfg["e"])] * len(STAGES), "mttr": [MTTR] * len(STAGES),
              "uptime_shape": UPTIME_SHAPE, "downtime_shape": DOWNTIME_SHAPE}
    return M.ProductionLine(STAGES, [CT] * len(STAGES), [cfg["buffer"]] * (len(STAGES) - 1),
                            seed=seed, speed=speed, **kw)


def stage_speeds(cfg):
    """Processing-time factor per stage from the 'change one stage' setting (1.0 = unchanged)."""
    s = [1.0] * len(STAGES)
    if cfg.get("changed_stage") in STAGES:
        s[STAGES.index(cfg["changed_stage"])] = 1 + cfg.get("change_pct", 0) / 100
    return s


def run(cfg, seed):
    """One run: warm-up, then cfg['hours'] hours of data. Returns the logs and the analysis."""
    end = WARM + cfg["hours"] * 3600
    m = make_line(cfg, seed, stage_speeds(cfg))
    states, arrivals, departures = m.run(until=end)
    buffers = m.log.buffer_table()
    return {"cfg": cfg, "seed": seed, "start": WARM, "end": end, "states": states, "arrivals": arrivals,
            "departures": departures, "buffers": buffers, **analyse(states, arrivals, departures, buffers, WARM, end)}


def analyse(states, arrivals, departures, buffers, start, end):
    u, u_pick = M.utilisation_method(states, STAGES, start, end)
    q, q_pick = M.queue_method(buffers, STAGES, start, end)
    ap, ap_pick, mom = M.active_period_method(states, STAGES, start, end)
    tp, tp_pick = M.turning_point_method(states, STAGES, start, end)
    b = mom["bottleneck"].to_numpy()
    changes = int(np.sum((b[1:] != b[:-1]) & (b[1:] != None) & (b[:-1] != None)))  # noqa: E711
    hours = (end - start) / 3600
    return {
        "throughput": M.throughput_per_hour(departures, start, end) * 60,   # helper gives parts per minute when time is in seconds
        "wip": M.wip_average(arrivals, departures, start, end),
        "changes_per_hour": changes / hours,
        "shares": M.state_shares(states, STAGES, end, start=start),
        "picks": {"utilisation": u_pick, "queue length": q_pick, "active period": ap_pick, "turning point": tp_pick},
        "utilisation": u, "queue": q, "active_period": ap, "turning_point": tp, "momentary": mom,
    }


def ground_truth(cfg, reps, seed0, progress=None):
    """Throughput gain when each stage in turn is made 10% faster, with common random numbers.

    For each replication: one base run plus one run per stage with that stage 10% faster, all with
    the same seed. The stage whose speed-up raises throughput most is the true bottleneck (report 3.6).
    """
    base_speed = stage_speeds(cfg)
    end = WARM + cfg["hours"] * 3600
    gains, picks, rows = np.zeros((reps, len(STAGES))), [], []
    total, done = reps * (len(STAGES) + 1), 0
    for r in range(reps):
        seed = seed0 + r
        m = make_line(cfg, seed, base_speed)
        st, ar, dep = m.run(until=end)
        res = analyse(st, ar, dep, m.log.buffer_table(), WARM, end)
        th0 = res["throughput"]
        picks.append(res["picks"])
        done += 1
        for k in range(len(STAGES)):
            sp = list(base_speed)
            sp[k] *= 1 - DELTA
            _, _, d = make_line(cfg, seed, sp).run(until=end)
            gains[r, k] = (M.throughput_per_hour(d, WARM, end) * 60 / th0 - 1) * 100
            done += 1
            if progress:
                progress(done / total)
        rows.append({"replication": r + 1, "seed": seed, "throughput": th0,
                     "true bottleneck": STAGES[int(np.argmax(gains[r]))], **res["picks"]})
    mean = gains.mean(axis=0)
    half = np.array([M.ci95(gains[:, k])[1] if reps > 1 else np.nan for k in range(len(STAGES))])
    best = int(np.argmax(mean))
    # Ties within the confidence interval are flagged, as in report Figure 3.1
    tied = [STAGES[k] for k in range(len(STAGES))
            if k != best and reps > 1 and mean[k] + half[k] >= mean[best] - half[best]]
    table = pd.DataFrame({"gain (%)": mean, "95% CI ±": half}, index=STAGES)
    per_rep = pd.DataFrame(rows)
    hit = {m: float((per_rep[m] == per_rep["true bottleneck"]).mean()) for m in METHODS}
    return {"table": table, "best": STAGES[best], "tied": tied, "per_rep": per_rep, "hit": hit,
            "gains": gains}


ST = {"working": 0, "blocked": 1, "starved": 2, "down": 3}


def replay_payload(res, hour):
    """Event log of one hour of a run, in the compact form the line view plays back."""
    w0 = res["start"] + hour * 3600
    w1 = w0 + 3600
    states, buffers, dep, mom = res["states"], res["buffers"], res["departures"], res["momentary"]

    def state_before(s):
        d = states[(states.station == s) & (states.time <= w0)]
        return ST[d.state.iloc[-1]] if len(d) else ST["starved"]

    ev = states[(states.time > w0) & (states.time <= w1)]
    bv = buffers[(buffers.time > w0) & (buffers.time <= w1)]
    init_buf = []
    for b in range(len(STAGES) - 1):
        d = buffers[(buffers.buffer == b) & (buffers.time <= w0)]
        init_buf.append(int(d.level.iloc[-1]) if len(d) else 0)
    seg = []
    for s, e, b in mom[(mom.end > w0) & (mom.start < w1)].itertuples(index=False):
        k = STAGES.index(b) if b is not None else -1
        s, e = max(s, w0) - w0, min(e, w1) - w0
        if seg and seg[-1][2] == k and abs(seg[-1][1] - s) < 1e-9:
            seg[-1][1] = e
        else:
            seg.append([s, e, k])
    return {
        "stages": STAGES, "cap": res["cfg"]["buffer"], "span": 3600,
        "init_state": [state_before(s) for s in STAGES],
        "states": [[round(t - w0, 2), STAGES.index(s), ST[x]] for t, s, x in ev.itertuples(index=False)],
        "init_buf": init_buf,
        "buf": [[round(t - w0, 2), int(b), int(l)] for t, b, l in bv.itertuples(index=False)],
        "dep": [round(t - w0, 2) for t in dep.time if w0 < t <= w1],
        "bn": [[round(a, 2), round(b, 2), k] for a, b, k in seg],
    }
