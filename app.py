"""Bottleneck simulator for the Bosch line L0.

Run with:  streamlit run app.py
"""
import json
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import engine as E

st.set_page_config(page_title="Bottleneck simulator", layout="wide")
REPLAY = (Path(__file__).parent / "replay.html").read_text()
COLORS = {"working": "#2e7d32", "blocked": "#c62828", "starved": "#f2a516", "down": "#5f6468"}
BLUE = "#1f6fff"


@st.cache_data(show_spinner=False, max_entries=20)
def simulate(cfg_items, seed):
    return E.run(dict(cfg_items), seed)


# ---------------------------------------------------------------- settings
with st.sidebar:
    st.header("Line settings")
    preset = st.selectbox("Scenario", list(E.PRESETS) + ["Custom"],
                          help="The four scenarios of Stage 6. Choose Custom to set your own values.")
    p = E.PRESETS.get(preset, E.PRESETS["Baseline"])
    fixed = preset != "Custom"
    buffer = st.slider("Buffer between stages (parts)", 1, 50, p["buffer"], disabled=fixed, key=f"buf-{preset}")
    breakdowns = st.checkbox("Breakdowns", p["breakdowns"], disabled=fixed, key=f"bd-{preset}")
    e = st.slider("Efficiency e = MTTF / (MTTF + MTTR)", 0.80, 0.99, float(p["e"]), 0.005, format="%.3f",
                  disabled=fixed or not breakdowns, key=f"e-{preset}")

    st.subheader("Change one stage")
    changed = st.selectbox("Stage", ["None"] + E.STAGES,
                           help="Make one stage slower (+) or faster (−) than the line pace of 10.86 s.")
    pct = st.slider("Processing time change (%)", -30, 50, 20, 5, disabled=changed == "None")

    st.subheader("Run")
    hours = st.select_slider("Run length after warm-up (hours)", [10, 20, 60], 60,
                             help="60 hours is about 20,000 cycles, as in Stage 6.")
    seed = int(st.number_input("Random seed", 0, 10**9, 70000, 1,
                               help="The same seed and settings always give the same run."))
    go = st.button("Run simulation", type="primary", use_container_width=True)

cfg = {"buffer": buffer, "breakdowns": breakdowns, "e": round(e, 4), "hours": hours,
       "changed_stage": changed, "change_pct": pct if changed != "None" else 0}
key = (tuple(sorted(cfg.items())), seed)
if go or "result" not in st.session_state:
    t0 = time.perf_counter()
    with st.spinner("Simulating…"):
        st.session_state.result = simulate(key[0], seed)
    st.session_state.wall = time.perf_counter() - t0
    st.session_state.key = key
res, wall = st.session_state.result, st.session_state.wall
rcfg = res["cfg"]

# ---------------------------------------------------------------- header
st.title("Bottleneck simulator: Bosch line L0")
st.caption("Discrete-event simulation (SimPy) of the 7-stage line reconstructed from the Bosch Production Line "
           "Performance data, with the four rule-based bottleneck detection methods and a throughput-sensitivity "
           "ground truth.")
if st.session_state.key != key:
    st.info("Settings changed. Press **Run simulation** to simulate them.")

desc = (f"buffer {rcfg['buffer']}, " + (f"breakdowns at e = {rcfg['e']:.3f}" if rcfg["breakdowns"] else "no breakdowns")
        + (f", {rcfg['changed_stage']} {rcfg['change_pct']:+d}%" if rcfg["change_pct"] else "")
        + f", {rcfg['hours']} h, seed {res['seed']}")
c = st.columns(4)
c[0].metric("Throughput", f"{res['throughput']:.1f} parts/h")
c[1].metric("Bottleneck changes", f"{res['changes_per_hour']:.1f} per hour")
c[2].metric("Parts in the line (WIP)", f"{res['wip']:.1f}")
c[3].metric("Simulated", f"{rcfg['hours']} h in {wall:.1f} s")
st.caption(f"Run shown: {desc}. Warm-up of {E.WARM:,} s removed.")

tab_line, tab_det, tab_gt, tab_src = st.tabs(["Line", "Detection methods", "Ground truth", "Model and sources"])

# ---------------------------------------------------------------- line
with tab_line:
    hour = st.slider("Hour of the run to play back", 1, rcfg["hours"], 1) - 1
    payload = E.replay_payload(res, hour)
    components.html(REPLAY.replace("__DATA__", json.dumps(payload, separators=(",", ":"))), height=640, scrolling=False)
    st.caption("Played back from this run's event log: every state change, buffer level and finished part is "
               "what the simulation produced.")

# ---------------------------------------------------------------- detection methods
with tab_det:
    picks = res["picks"]
    cols = st.columns(4)
    for col, m in zip(cols, E.METHODS):
        col.metric(m.capitalize(), picks[m] or "none found")
    sh, ap, tp = res["shares"], res["active_period"], res["turning_point"]
    table = pd.DataFrame({
        "working %": 100 * sh["working"], "blocked %": 100 * sh["blocked"], "starved %": 100 * sh["starved"],
        "down %": 100 * sh["down"], "avg queue before (parts)": res["queue"].astype(float),
        "active period: sole %": 100 * ap["sole"], "shifting %": 100 * ap["shifting"], "total %": 100 * ap["total"],
        "mb − ms": tp["mb - ms"], "mb + ms": tp["mb + ms"]}, index=E.STAGES)
    st.dataframe(table.map(lambda v: "–" if pd.isna(v) else f"{v:.2f}"), use_container_width=True)
    st.caption("Utilisation: highest working %. Queue length: longest average queue before the stage (the first "
               "stage has none on a saturated line). Active period: largest sole + shifting share (Roser et al. 2002). "
               "Turning point: where mb − ms turns from positive to negative (Li et al. 2009).")

    span = st.slider("Hours shown in the chart", 0, rcfg["hours"], (0, min(4, rcfg["hours"])))
    mom = res["momentary"].dropna(subset=["bottleneck"]).copy()
    mom["from (h)"] = (mom["start"] - res["start"]) / 3600
    mom["to (h)"] = (mom["end"] - res["start"]) / 3600
    mom = mom[(mom["to (h)"] > span[0]) & (mom["from (h)"] < span[1])]
    mom["from (h)"] = mom["from (h)"].clip(lower=span[0])
    mom["to (h)"] = mom["to (h)"].clip(upper=span[1])
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Momentary bottleneck over the run")
        chart = alt.Chart(mom).mark_bar(color=BLUE).encode(
            x=alt.X("from (h):Q", title="Hours after warm-up", scale=alt.Scale(domain=list(span))), x2="to (h):Q",
            y=alt.Y("bottleneck:N", sort=E.STAGES, title=None),
            tooltip=["bottleneck", alt.Tooltip("from (h):Q", format=".2f"), alt.Tooltip("to (h):Q", format=".2f")])
        st.altair_chart(chart.properties(height=260), use_container_width=True)
    with right:
        st.subheader("Share of time as bottleneck")
        share = pd.DataFrame({"stage": E.STAGES, "share %": 100 * ap["total"].to_numpy()})
        bars = alt.Chart(share).mark_bar(color=BLUE).encode(
            x=alt.X("share %:Q", title="Sole + shifting time (%)"), y=alt.Y("stage:N", sort=E.STAGES, title=None),
            tooltip=["stage", alt.Tooltip("share %:Q", format=".1f")])
        st.altair_chart(bars.properties(height=260), use_container_width=True)

# ---------------------------------------------------------------- ground truth
with tab_gt:
    st.markdown("Each stage in turn is made **10% faster** (δ = 10%, report Section 3.6) with the same random numbers "
                "as the base run. The stage whose speed-up raises throughput most is the **true bottleneck**. "
                "Gains are averaged over several replications; a stage whose confidence interval overlaps the best "
                "one is reported as tied.")
    reps = st.slider("Replications", 3, 20, 10,
                     help=f"Each replication is {len(E.STAGES) + 1} runs of {rcfg['hours']} hours.")
    gt_key = (st.session_state.key, reps)
    if st.button("Find the true bottleneck", type="primary"):
        bar = st.progress(0.0, text="Running the speed-up experiments…")
        t0 = time.perf_counter()
        st.session_state.gt = E.ground_truth(rcfg, reps, res["seed"], progress=lambda f: bar.progress(f))
        st.session_state.gt_wall = time.perf_counter() - t0
        st.session_state.gt_key = gt_key
        bar.empty()
    gt = st.session_state.get("gt") if st.session_state.get("gt_key") == gt_key else None
    if gt is None:
        st.caption(f"About {reps * (len(E.STAGES) + 1)} runs; takes under a minute.")
    else:
        if gt["tied"]:
            st.warning(f"**No single bottleneck.** {gt['best']} has the largest gain, but "
                       f"{', '.join(gt['tied'])} {'is' if len(gt['tied']) == 1 else 'are'} within its confidence interval.")
        else:
            st.success(f"**True bottleneck: {gt['best']}.** Its speed-up raises throughput more than any other, "
                       "beyond the confidence intervals.")
        g = gt["table"].reset_index().rename(columns={"index": "stage"})
        g["low"], g["high"] = g["gain (%)"] - g["95% CI ±"], g["gain (%)"] + g["95% CI ±"]
        g["true"] = g["stage"] == gt["best"]
        base = alt.Chart(g).encode(y=alt.Y("stage:N", sort=E.STAGES, title=None))
        st.altair_chart((base.mark_bar().encode(
            x=alt.X("gain (%):Q", title="Throughput gain when the stage is 10% faster (%)"),
            color=alt.condition("datum.true", alt.value(BLUE), alt.value("#9fb0bb")),
            tooltip=["stage", alt.Tooltip("gain (%):Q", format=".2f"), alt.Tooltip("95% CI ±:Q", format=".2f")])
            + base.mark_rule(color="#10202a").encode(x="low:Q", x2="high:Q")).properties(height=260),
            use_container_width=True)
        per = gt["per_rep"]
        score = pd.DataFrame({
            "most common pick": [per[m].mode().iat[0] if per[m].notna().any() else "none" for m in E.METHODS],
            "matches the true bottleneck (% of replications)": [100 * gt["hit"][m] for m in E.METHODS]},
            index=[m.capitalize() for m in E.METHODS])
        st.subheader("How the four methods score")
        st.dataframe(score.style.format({"matches the true bottleneck (% of replications)": "{:.0f}"}),
                     use_container_width=True)
        st.caption(f"Each replication has its own true bottleneck (largest gain in that replication). Picking at "
                   f"random would match about {100 / len(E.STAGES):.0f}% of the time. "
                   f"{reps * (len(E.STAGES) + 1)} runs in {st.session_state.gt_wall:.0f} s.")
        with st.expander("Every replication"):
            st.dataframe(per.style.format({"throughput": "{:.1f}"}), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- sources
with tab_src:
    st.subheader("Model")
    st.markdown(
        "- **Line:** Bosch line L0, stations S0–S11, grouped into 7 stages in series; side-by-side machines form one "
        "stage (Stage A, transition counts; Müller et al. 2025, Appendix D).\n"
        "- **Rules:** saturated line, first in first out, one product type, blocking after service, finite buffers.\n"
        "- **Breakdowns:** failures build up only while a stage is processing (busy time); a failed part is paused "
        "and resumed after repair.\n"
        "- **Verified** against M/M/1 formulas, Little's Law and a two-station check (Stage 2); breakdown efficiency "
        "checked in Stage 3; the four methods tested on a line with a known bottleneck (Stage 5).")
    params = pd.DataFrame([
        ["Cycle time per stage", "10.86 s", "Bosch data, 100-part pooling (Stage 4)"],
        ["Processing-time shape", "exponential", "Müller et al. (2025), same dataset"],
        ["Mean repair time", "19.4 cycles (210 s)", "Yu and Matta (2016), Table 2"],
        ["Mean busy time to failure", "e / (1 − e) × mean repair (116 cycles at e = 0.857)", "Law (2015), Sec. 14.4"],
        ["Uptime / repair distributions", "gamma 0.7 / gamma 1.3", "Law (2015), Sec. 14.4"],
        ["Efficiency", "0.857 baseline; 0.90", "Yu and Matta (2016); Nakajima (1988)"],
        ["Buffers", "5 baseline; 50", "West et al. (2023); Yu and Matta (2016)"],
        ["Warm-up", "2,000 s", "Welch's method (Stage 6)"],
        ["Ground truth step", "δ = 10% per stage", "Report Section 3.6"],
    ], columns=["Parameter", "Value", "Source"])
    st.dataframe(params, use_container_width=True, hide_index=True)
    st.subheader("References")
    st.markdown(
        "- Law, A. M. (2015). *Simulation Modeling and Analysis*, 5th ed.\n"
        "- Li, L., Chang, Q. and Ni, J. (2009). Data driven bottleneck detection of manufacturing systems. *IJPR*.\n"
        "- Müller, Wenzel and Windisch (2025). LineFlow. ICML 2025.\n"
        "- Nakajima, S. (1988). *Introduction to TPM*.\n"
        "- Roser, C., Nakano, M. and Tanaka, M. (2002). Shifting bottleneck detection. WSC 2002.\n"
        "- West, Schwenken and Deuse (2023). arXiv:2306.16120.\n"
        "- Yu, C. and Matta, A. (2016). A statistical framework of data-driven bottleneck identification in "
        "manufacturing systems. *IJPR* 54(21).")
