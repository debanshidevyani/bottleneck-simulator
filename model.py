"""The verified line model and the four detection methods.

Copied from the Stage 6 notebook (model verified in Stages 2 and 3, methods tested in Stage 5).
The only addition is `speed`: a factor on each station's processing time (0.9 = 10% faster),
used by the ground-truth check. Drawing the random number first and scaling it keeps the
same random numbers in every run (common random numbers).
"""
import math

import numpy as np
import pandas as pd
import simpy
from scipy import stats

class EventLog:
    def __init__(self):
        self.states = []      # (time, station, state)
        self.arrivals = []    # (time, part_id)
        self.departures = []  # (time, part_id, entry_time)
        self.buffers = []     # (time, buffer index, level)

    def state(self, t, station, state):
        self.states.append((t, station, state))

    def arrive(self, t, part_id):
        self.arrivals.append((t, part_id))

    def depart(self, t, part_id, entry_time):
        self.departures.append((t, part_id, entry_time))

    def buffer(self, t, b, level):
        self.buffers.append((t, b, level))

    def buffer_table(self):
        return pd.DataFrame(self.buffers, columns=["time", "buffer", "level"])

    def tables(self):
        return (pd.DataFrame(self.states, columns=["time", "station", "state"]),
                pd.DataFrame(self.arrivals, columns=["time", "part_id"]),
                pd.DataFrame(self.departures, columns=["time", "part_id", "entry_time"]))

class ProductionLine:
    def __init__(self, names, proc_means, buffer_caps, seed=0, arrival_mean=None,
                 mtbf=None, mttr=None, uptime_shape=0.7, downtime_shape=1.3, uptime_dist="gamma",
                 speed=None):
        n = len(names)
        assert len(proc_means) == n and len(buffer_caps) == n - 1
        self.env = simpy.Environment()
        self.names, self.proc_means = names, proc_means
        self.speed = list(speed) if speed is not None else [1.0] * n
        self.log = EventLog()
        streams = np.random.SeedSequence(seed).spawn(2 * n + 1)
        self.rngs = [np.random.default_rng(s) for s in streams[:n]]
        self.arrival_rng = np.random.default_rng(streams[n])
        self.fail_rngs = [np.random.default_rng(s) for s in streams[n + 1:]]
        self.arrival_mean = arrival_mean
        self.buffers = [simpy.Store(self.env, capacity=c) for c in buffer_caps]
        self.next_part_id = 0

        self.phase = ["starved"] * n          # what the station is doing: working / blocked / starved
        self.down = [False] * n
        self.shown = [None] * n               # last state written to the log
        self.mtbf, self.mttr = mtbf, mttr
        self.uptime_shape, self.downtime_shape, self.uptime_dist = uptime_shape, downtime_shape, uptime_dist
        self.busy_left = [self._time_to_failure(i) for i in range(n)]   # busy time until the next failure

        if arrival_mean is not None:
            self.input_buffer = simpy.Store(self.env)
            self.env.process(self.source())
        for i in range(n):
            self.env.process(self.station(i))

    # ---- logging: "down" overrides the station's phase
    def _set(self, i, phase=None):
        if phase is not None:
            self.phase[i] = phase
        state = "down" if self.down[i] else self.phase[i]
        if state != self.shown[i]:
            self.log.state(self.env.now, self.names[i], state)
            self.shown[i] = state

    def _new_part(self):
        part = {"id": self.next_part_id, "entry": self.env.now}
        self.log.arrive(self.env.now, part["id"])
        self.next_part_id += 1
        return part

    def source(self):
        while True:
            yield self.env.timeout(self.arrival_rng.exponential(self.arrival_mean))
            yield self.input_buffer.put(self._new_part())

    def _time_to_failure(self, i):
        """Busy time until the next failure (infinite when failures are switched off)."""
        if self.mtbf is None:
            return np.inf
        rng, mean = self.fail_rngs[i], self.mtbf[i]
        if self.uptime_dist == "weibull":            # sensitivity option: shape from the failure dataset
            k = self.uptime_shape
            return mean / math.gamma(1 + 1 / k) * rng.weibull(k)
        return rng.gamma(self.uptime_shape, mean / self.uptime_shape)

    def _downtime(self, i):
        rng, mean = self.fail_rngs[i], self.mttr[i]
        return rng.gamma(self.downtime_shape, mean / self.downtime_shape)

    def station(self, i):
        n = len(self.names)
        while True:
            # get a part
            if i == 0 and self.arrival_mean is None:
                part = self._new_part()
            else:
                buf = self.input_buffer if i == 0 else self.buffers[i - 1]
                if len(buf.items) == 0:
                    self._set(i, "starved")
                part = yield buf.get()
                if i > 0:
                    self.log.buffer(self.env.now, i - 1, len(buf.items))

            # process it; a failure can only happen while processing (busy time)
            remaining = self.rngs[i].exponential(self.proc_means[i]) * self.speed[i]
            self._set(i, "working")
            while remaining > 1e-12:
                if self.busy_left[i] >= remaining:          # finishes before the next failure
                    yield self.env.timeout(remaining)
                    self.busy_left[i] -= remaining
                    remaining = 0.0
                else:                                       # fails part-way through: pause, repair, resume
                    yield self.env.timeout(self.busy_left[i])
                    remaining -= self.busy_left[i]
                    self.down[i] = True
                    self._set(i)
                    yield self.env.timeout(self._downtime(i))
                    self.down[i] = False
                    self._set(i)
                    self.busy_left[i] = self._time_to_failure(i)

            # pass it on
            if i == n - 1:
                self.log.depart(self.env.now, part["id"], part["entry"])
            else:
                buf = self.buffers[i]
                if len(buf.items) >= buf.capacity:
                    self._set(i, "blocked")
                yield buf.put(part)
                self.log.buffer(self.env.now, i, len(buf.items))

    def run(self, until):
        self.env.run(until=until)
        return self.log.tables()

STATES = ["working", "blocked", "starved", "down"]

def state_shares(states, names, until, start=0.0):
    rows = []
    for s in names:
        d = states[states["station"] == s].sort_values("time", kind="stable")
        t, st = d["time"].to_numpy(), d["state"].to_numpy()
        ends = np.append(t[1:], until)
        totals = {}
        for a, b, x in zip(t, ends, st):
            a, b = max(a, start), min(b, until)
            if b > a:
                totals[x] = totals.get(x, 0.0) + (b - a)
        rows.append({"station": s, **{k: totals.get(k, 0.0) / (until - start) for k in STATES}})
    return pd.DataFrame(rows).set_index("station")


def wip_average(arrivals, departures, start, end):
    times = np.concatenate([arrivals["time"].to_numpy(), departures["time"].to_numpy()])
    steps = np.concatenate([np.ones(len(arrivals)), -np.ones(len(departures))])
    order = np.argsort(times, kind="stable")
    times, level = times[order], np.cumsum(steps[order])
    level_at_start = level[times <= start][-1] if np.any(times <= start) else 0.0
    inside = (times > start) & (times < end)
    t = np.concatenate([[start], times[inside], [end]])
    lv = np.concatenate([[level_at_start], level[inside]])
    return float(np.sum(lv * np.diff(t)) / (end - start))


def little(arrivals, departures, start, end):
    L = wip_average(arrivals, departures, start, end)
    done = departures[(departures["time"] > start) & (departures["time"] <= end)]
    lam = len(done) / (end - start)
    W = float((done["time"] - done["entry_time"]).mean())
    return L, lam, W


def ci95(values):
    v = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), half


def throughput_per_hour(departures, start, end):
    return ((departures["time"] > start) & (departures["time"] <= end)).sum() / (end - start) * 60

def utilisation_method(states, names, start, end):
    sh = state_shares(states, names, end, start=start)
    return sh["working"], sh["working"].idxmax()

def queue_method(buffers, names, start, end):
    avg = {}
    for i, s in enumerate(names):
        if i == 0:
            avg[s] = np.nan
            continue
        d = buffers[buffers["buffer"] == i - 1].sort_values("time", kind="stable")
        t, lv = d["time"].to_numpy(), d["level"].to_numpy()
        before = lv[t <= start]
        level0 = before[-1] if len(before) else 0
        inside = (t > start) & (t < end)
        tt = np.concatenate([[start], t[inside], [end]])
        ll = np.concatenate([[level0], lv[inside]])
        avg[s] = float(np.sum(ll * np.diff(tt)) / (end - start))
    avg = pd.Series(avg)
    return avg, avg.idxmax()

def active_periods(states, station, start, end):
    d = states[states["station"] == station].sort_values("time", kind="stable")
    t, st = d["time"].to_numpy(), d["state"].to_numpy()
    ends = np.append(t[1:], end)
    periods, cur = [], None
    for a, b, x in zip(t, ends, st):
        a, b = max(a, start), min(b, end)
        if b <= a:
            continue
        if x in ("working", "down"):
            if cur is not None and abs(cur[1] - a) < 1e-12:
                cur[1] = b
            else:
                if cur is not None:
                    periods.append(tuple(cur))
                cur = [a, b]
        else:
            if cur is not None:
                periods.append(tuple(cur))
                cur = None
    if cur is not None:
        periods.append(tuple(cur))
    return np.array(periods) if periods else np.empty((0, 2))


def active_period_method(states, names, start, end):
    per = {s: active_periods(states, s, start, end) for s in names}
    grid = np.unique(np.concatenate([[start, end]] + [p.ravel() for p in per.values()]))
    mids = (grid[:-1] + grid[1:]) / 2
    width = np.diff(grid)
    dur = np.zeros((len(names), len(mids)))
    pid = -np.ones((len(names), len(mids)), dtype=int)
    for k, s in enumerate(names):
        p = per[s]
        if len(p) == 0:
            continue
        j = np.searchsorted(p[:, 0], mids, side="right") - 1
        ok = (j >= 0) & (mids < p[np.clip(j, 0, None), 1])
        dur[k, ok] = p[j[ok], 1] - p[j[ok], 0]
        pid[k, ok] = j[ok]
    bn = np.where(dur.max(axis=0) > 0, dur.argmax(axis=0), -1)        # momentary bottleneck per interval
    bn_pid = np.where(bn >= 0, pid[np.clip(bn, 0, None), np.arange(len(mids))], -1)

    shifting = np.zeros(len(names))
    in_overlap = np.zeros(len(mids), dtype=bool)
    change = np.where((bn[1:] != bn[:-1]) & (bn[1:] >= 0) & (bn[:-1] >= 0))[0]
    for c in change:
        a, b = bn[c], bn[c + 1]
        P, Q = per[names[a]][bn_pid[c]], per[names[b]][bn_pid[c + 1]]
        lo, hi = max(P[0], Q[0]), min(P[1], Q[1])
        if hi > lo:
            shifting[a] += hi - lo
            shifting[b] += hi - lo
            in_overlap |= (mids > lo) & (mids < hi)
    sole = np.array([width[(bn == k) & ~in_overlap].sum() for k in range(len(names))])
    span = end - start
    result = pd.DataFrame({"sole": sole / span, "shifting": shifting / span}, index=names)
    result["total"] = result["sole"] + result["shifting"]
    momentary = pd.DataFrame({"start": grid[:-1], "end": grid[1:],
                              "bottleneck": [names[k] if k >= 0 else None for k in bn]})
    return result, result["total"].idxmax(), momentary

def turning_point_method(states, names, start, end):
    sh = state_shares(states, names, end, start=start)
    mb, ms = sh["blocked"].to_numpy(), sh["starved"].to_numpy()
    d, total, M = mb - ms, mb + ms, len(names)
    tps = []
    for j in range(M):
        if j == 0:
            ok = d[0] > 0 and d[1] < 0 and total[0] < total[1]
        elif j == M - 1:
            ok = d[M - 2] > 0 and d[M - 1] < 0 and total[M - 1] < total[M - 2]
        else:
            ok = (all(d[:j] > 0) and all(d[j + 1:] < 0)
                  and total[j] < total[j - 1] and total[j] < total[j + 1])
        if ok:
            tps.append(j)

    def index(j):
        if j == 0:
            return ms[1] / total[0]
        if j == M - 1:
            return mb[M - 2] / total[M - 1]
        return (mb[j - 1] + ms[j + 1]) / total[j]

    table = pd.DataFrame({"mb": mb, "ms": ms, "mb - ms": d, "mb + ms": total}, index=names)
    pick = names[max(tps, key=index)] if tps else None
    return table, pick
