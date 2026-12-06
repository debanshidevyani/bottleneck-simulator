# Bottleneck detection simulator - Bosch line L0
# Final year project, Dept. of Mechanical Engineering, NIT Silchar
# run with:  streamlit run app.py

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import engine as E

st.set_page_config(page_title="Bottleneck Simulator", layout="wide")
st.title("Bottleneck Detection Simulator - Bosch Line L0")
st.write("Final year project, Dept. of Mechanical Engineering, NIT Silchar. "
         "SimPy model of the 7 stage line made from the Bosch production line data.")

COLOR = {"working": "green", "blocked": "red", "starved": "orange", "down": "grey"}

# ---------------- sidebar ----------------
st.sidebar.header("Settings")
scenario = st.sidebar.selectbox("Scenario", list(E.SCENARIOS.keys()) + ["Custom"])
d = E.SCENARIOS.get(scenario, E.SCENARIOS["Baseline"])
if scenario == "Custom":
    buffer = st.sidebar.number_input("Buffer size", 1, 50, 5)
    breakdowns = st.sidebar.checkbox("Breakdowns", True)
    e = st.sidebar.slider("Efficiency e", 0.80, 0.99, 0.857, 0.005)
else:
    buffer, breakdowns, e = d["buffer"], d["breakdowns"], d["e"]
    st.sidebar.write(f"buffer = {buffer}, breakdowns = {breakdowns}, e = {e:.3f}")

st.sidebar.subheader("Change one stage (optional)")
stage = st.sidebar.selectbox("Stage", ["None"] + E.STAGES)
change = st.sidebar.slider("Change in processing time (%)", -30, 50, 20, 5)

st.sidebar.subheader("Run")
hours = st.sidebar.selectbox("Run length (hours)", [10, 20, 60], index=2)
seed = st.sidebar.number_input("Seed", 0, 10**9, 70000)
run_btn = st.sidebar.button("Run simulation")

settings = dict(buffer=int(buffer), breakdowns=breakdowns, e=round(float(e), 4), stage=stage,
                change=change if stage != "None" else 0, hours=hours)

if run_btn or "res" not in st.session_state:
    t = time.time()
    st.session_state.res = E.run(settings, int(seed))
    st.session_state.run_time = time.time() - t
res = st.session_state.res
s = res["settings"]

# ---------------- summary ----------------
st.header("Results")
st.write(f"**Run:** buffer {s['buffer']}, breakdowns {'on, e = ' + str(s['e']) if s['breakdowns'] else 'off'}"
         + (f", {s['stage']} changed by {s['change']}%" if s['change'] else "")
         + f", {s['hours']} h after warm up ({E.WARM} s), seed {res['seed']}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Throughput (parts/h)", round(res["throughput"], 1))
c2.metric("Bottleneck changes per hour", round(res["changes_per_hour"], 1))
c3.metric("Avg WIP (parts)", round(res["wip"], 1))
c4.metric("Simulation time (s)", round(st.session_state.run_time, 2))

# ---------------- 1. line ----------------
st.header("1. Line view")
st.write("States of the stages at a given time. Blue box = momentary bottleneck (active period method).")
col_a, col_b = st.columns([1, 3])
hour = col_a.number_input("Hour", 1, s["hours"], 1)
step = col_a.selectbox("Play step (s)", [5, 10, 30], index=1)
play = col_a.button("Play this hour")
t0 = res["start"] + (hour - 1) * 3600
minute = col_b.slider("Time in the hour (s)", 0, 3600, 0, 10)

data = E.snapshot_data(res, t0, t0 + 3600)


def draw_line(t):
    st_, levels, bn, done = E.state_at(data, t)
    fig, ax = plt.subplots(figsize=(12, 2.2))
    for k, name in enumerate(E.STAGES):
        x = k * 2
        edge = "blue" if name == bn else "black"
        lw = 3 if name == bn else 1
        ax.add_patch(plt.Rectangle((x, 0.15), 0.9, 0.7, facecolor=COLOR[st_[k]], edgecolor=edge, linewidth=lw))
        ax.text(x + 0.45, 0.55, name, ha="center", color="white", fontsize=9, fontweight="bold")
        ax.text(x + 0.45, 0.32, st_[k], ha="center", color="white", fontsize=7)
        if k < len(E.STAGES) - 1:
            ax.text(x + 1.45, 0.45, f"{levels[k]}/{s['buffer']}", ha="center", fontsize=8)
    if bn is not None:
        ax.text(E.STAGES.index(bn) * 2 + 0.45, 0.95, "bottleneck", ha="center", color="blue", fontsize=8)
    done_hour = done - int(np.searchsorted(data["dep"], t0, side="right"))
    ax.set_title(f"t = {int(t - t0)} s into hour {hour}   |   parts finished this hour: {done_hour}", fontsize=10)
    ax.set_xlim(-0.3, 13.2)
    ax.set_ylim(0, 1.1)
    ax.axis("off")
    return fig


box = st.empty()
if play:
    for tt in range(0, 3601, step):
        fig = draw_line(t0 + tt)
        box.pyplot(fig)
        plt.close(fig)
        time.sleep(0.05)
else:
    fig = draw_line(t0 + minute)
    box.pyplot(fig)
    plt.close(fig)
st.caption("green = working, red = blocked, orange = starved, grey = down (under repair), x/5 = parts in buffer")

# bottleneck over the hour
mom = res["momentary"].dropna(subset=["bottleneck"])
mom = mom[(mom.end > t0) & (mom.start < t0 + 3600)]
fig, ax = plt.subplots(figsize=(12, 2.8))
for k, name in enumerate(E.STAGES):
    m = mom[mom.bottleneck == name]
    bars = [((a - t0) / 60, (b - a) / 60) for a, b in zip(m.start, m.end)]
    ax.broken_barh(bars, (k - 0.4, 0.8), color="tab:blue")
ax.set_yticks(range(len(E.STAGES)))
ax.set_yticklabels(E.STAGES)
ax.invert_yaxis()
ax.set_xlim(0, 60)
ax.set_xlabel("minutes")
ax.set_title(f"Momentary bottleneck in hour {hour}")
st.pyplot(fig)
plt.close(fig)

# ---------------- 2. methods ----------------
st.header("2. Bottleneck detection methods")
picks = pd.DataFrame({"method": E.METHODS, "bottleneck picked": [res["picks"][m] for m in E.METHODS]})
st.table(picks)

sh = res["shares"]
ap = res["active_period"]
tp = res["turning_point"]
table = pd.DataFrame({
    "working %": (100 * sh["working"]).round(2),
    "blocked %": (100 * sh["blocked"]).round(2),
    "starved %": (100 * sh["starved"]).round(2),
    "down %": (100 * sh["down"]).round(2),
    "avg queue": res["queue"].astype(float).round(2),
    "AP sole %": (100 * ap["sole"]).round(2),
    "AP shifting %": (100 * ap["shifting"]).round(2),
    "AP total %": (100 * ap["total"]).round(2),
    "mb-ms": tp["mb - ms"].round(3),
    "mb+ms": tp["mb + ms"].round(3),
})
st.dataframe(table)
st.write("Utilisation = max working %. Queue length = max avg queue before the stage (S0 has no queue). "
         "Active period = max AP total (Roser et al. 2002). Turning point = where mb-ms goes from + to - "
         "(Li et al. 2009). If no stage satisfies the turning point conditions it shows None.")

fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(E.STAGES, 100 * ap["total"].to_numpy())
ax.set_ylabel("% of time")
ax.set_title("Share of time as bottleneck (active period)")
st.pyplot(fig)
plt.close(fig)

# ---------------- 3. ground truth ----------------
st.header("3. Ground truth (throughput sensitivity)")
st.write("Each stage is made 10% faster one at a time with the same random numbers. "
         "The stage that increases throughput the most is the true bottleneck. "
         "If the 95% CIs overlap we call it a tie.")
reps = st.number_input("Replications", 3, 20, 10)
if st.button("Run ground truth"):
    bar = st.progress(0)
    t = time.time()
    st.session_state.gt = E.ground_truth(s, int(reps), res["seed"], progress=lambda f: bar.progress(f))
    st.session_state.gt_for = (str(s), res["seed"], int(reps))
    st.session_state.gt_time = time.time() - t

if "gt" in st.session_state and st.session_state.gt_for == (str(s), res["seed"], int(reps)):
    gt = st.session_state.gt
    if gt["tied"]:
        st.write(f"**Result: no single bottleneck.** {gt['best']} has the highest gain but "
                 f"{', '.join(gt['tied'])} are inside its confidence interval.")
    else:
        st.write(f"**Result: true bottleneck = {gt['best']}**")

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(E.STAGES, gt["mean"], xerr=gt["ci"], capsize=3)
    ax.invert_yaxis()
    ax.set_xlabel("throughput gain when stage is 10% faster (%)")
    st.pyplot(fig)
    plt.close(fig)

    hit = pd.DataFrame({"method": E.METHODS,
                        "hit rate (%)": [round(100 * gt["hit"][m]) for m in E.METHODS]})
    st.write("Hit rate = % of replications where the method picked the true bottleneck "
             f"(random guess would be about {round(100 / len(E.STAGES))}%).")
    st.table(hit)
    st.write(f"{int(reps) * (len(E.STAGES) + 1)} runs, took {st.session_state.gt_time:.0f} s")
    with st.expander("All replications"):
        st.dataframe(gt["per_rep"])

# ---------------- 4. parameters ----------------
st.header("4. Parameters and sources")
params = pd.DataFrame([
    ["Layout", "S0 > S1 > S2-3 > S4-5 > S6-7 > S8 > S9-11", "Bosch data (stage A), Muller et al. 2025"],
    ["Cycle time", "10.86 s", "Bosch data, 100 part pooling (stage 4)"],
    ["Processing time", "exponential", "Muller et al. 2025"],
    ["Mean repair time", "19.4 cycles = 210 s", "Yu and Matta 2016, Table 2"],
    ["Mean time to failure", "e/(1-e) x MTTR (116 cycles at e = 0.857)", "Law 2015, sec 14.4"],
    ["Uptime / repair dist.", "gamma 0.7 / gamma 1.3", "Law 2015, sec 14.4"],
    ["Failures", "only while working (busy time)", "Law 2015, sec 14.4.2"],
    ["Buffers", "5 (baseline), 50", "West et al. 2023, Yu and Matta 2016"],
    ["Warm up", "2000 s", "Welch method (stage 6)"],
    ["Ground truth", "10% faster per stage", "Report section 3.6"],
], columns=["Parameter", "Value", "Source"])
st.table(params)
st.write("Model verified with M/M/1, Little's law and a two station check (stage 2). "
         "Methods tested on a line with a known bottleneck (stage 5).")
st.subheader("References")
st.write("""
- Law, A. M. (2015). Simulation Modeling and Analysis, 5th ed.
- Li, L., Chang, Q. and Ni, J. (2009). Data driven bottleneck detection of manufacturing systems. IJPR.
- Muller, Wenzel and Windisch (2025). LineFlow. ICML 2025.
- Nakajima, S. (1988). Introduction to TPM.
- Roser, C., Nakano, M. and Tanaka, M. (2002). Shifting bottleneck detection. WSC 2002.
- West, Schwenken and Deuse (2023). arXiv:2306.16120.
- Yu, C. and Matta, A. (2016). A statistical framework of data-driven bottleneck identification in manufacturing systems. IJPR 54(21).
""")
