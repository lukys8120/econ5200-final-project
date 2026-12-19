"""Streamlit dashboard: what-if scenarios for the betting-launch delinquency estimate.

Reads results.json only (written by `python -m src.analysis`); fits no model.
"""
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

RED, BLUE, GREY = "#B3261E", "#1F4E79", "#8A94A6"
r = json.loads((Path(__file__).parent / "results.json").read_text())
et = {d["e"]: d for d in r["event_time"]}
checks = {c["check"]: c for c in r["checks"]}

st.set_page_config(page_title="Betting launch and card delinquency", layout="wide")
st.title("Does legal mobile sports betting raise card delinquency?")
st.caption(f"{r['design']}. {r['n_states']} states, {r['n_state_years']:,} state-years, "
           f"{r['n_treated']} launch states (2019-2024). Outcome: {r['unit']}.")

# ------------------------------------------------------------ inputs
with st.sidebar:
    st.header("Your scenario")
    horizon = st.selectbox(
        "Years since launch", ["Average over all post-launch years"] + [f"Year {e} after launch" for e in range(6)],
        help="Year 0 is the first treated year. Later years rest on fewer, earlier cohorts.")
    spec = st.selectbox("Specification", list(checks), disabled=not horizon.startswith("Average"),
                        help="Robustness checks are estimated for the average effect only.")
    trend = st.slider("Pre-existing drift in launch states (pp per year)", -0.15, 0.15, 0.0, 0.005,
                      format="%.3f",
                      help="Positive: launch states were already drifting up relative to controls, so part of "
                           "the estimate is that drift. 0 trusts parallel trends.")
    st.divider()
    balances = st.number_input("Card balances you hold in the launch state ($ millions)", 1.0, 1e6, 500.0, 50.0)
    loss = st.slider("Share of 90+ day balances you expect to charge off (%)", 0, 100, 75, 5) / 100
    thr = st.number_input("Decision threshold (pp)", 0.0, 3.0, float(r["threshold"]), 0.1)

# ------------------------------------------------------------ counterfactual
if horizon.startswith("Average"):
    base, se, exposure = checks[spec]["estimate"], checks[spec]["se"], r["mean_exposure_years"]
else:
    e = int(horizon.split()[1])
    base, se, exposure = et[e]["att"], et[e]["se"], e + 1
est = base - trend * exposure                     # linear violation s*(e+1) removed
lo, hi = est - 1.96 * se, est + 1.96 * se
to_m = balances / 100                             # pp of balances -> $ millions

if lo >= thr:
    verdict, note = "Tighten", "the whole interval is at or above the threshold"
elif hi < thr:
    verdict, note = "Do not tighten", "the whole interval is below the threshold"
else:
    verdict, note = "Undecided", "the interval straddles the threshold"

def money(x):
    return f"{'+' if x >= 0 else '-'}${abs(x):,.2f}M"


cols = st.columns(4)
for col, label, value, sub in [
    (cols[0], "Effect on delinquency", f"{est:+.2f} pp", f"95% CI [{lo:+.2f}, {hi:+.2f}]"),
    (cols[1], "Extra balances 90+ days late", money(est * to_m), f"95% CI [{money(lo * to_m)}, {money(hi * to_m)}]"),
    (cols[2], "Expected extra charge-offs", money(est * to_m * loss),
     f"95% CI [{money(lo * to_m * loss)}, {money(hi * to_m * loss)}]"),
    (cols[3], "Based on the decision rule", verdict, note),
]:
    col.metric(label, value)
    col.caption(sub)

st.markdown(f"**Scenario:** {horizon.lower()}, {spec.lower() if horizon.startswith('Average') else 'baseline'}"
            f" specification, assumed drift {trend:+.3f} pp per year. On ${balances:,.0f}M of balances, launch "
            f"adds an estimated {money(est * to_m)} of 90+ day delinquent balances (95% CI "
            f"{money(lo * to_m)} to {money(hi * to_m)}).")

# ------------------------------------------------------------ charts
left, right = st.columns(2)
with left:
    ks = sorted(et)
    y = np.array([et[k]["att"] for k in ks]); s = np.array([et[k]["se"] for k in ks])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ks, y=y, mode="markers", marker=dict(color=BLUE, size=9),
                             error_y=dict(array=1.96 * s, color=BLUE), name="ATT by year since launch"))
    fig.add_hline(y=thr, line_dash="dash", line_color=RED, annotation_text="threshold")
    fig.add_hline(y=0, line_color=GREY, line_width=1)
    fig.add_vline(x=-0.5, line_dash="dot", line_color=GREY)
    if not horizon.startswith("Average"):
        fig.add_vrect(x0=e - 0.4, x1=e + 0.4, fillcolor=BLUE, opacity=0.08, line_width=0)
    fig.update_layout(title="Effect by years since launch (95% CI)", xaxis_title="Years relative to launch",
                      yaxis_title="pp", template="plotly_white", showlegend=False, height=400)
    st.plotly_chart(fig, width="stretch")
    st.caption("Leads (left of the dotted line) are flat. Years 3 to 5 come only from the 2019-2022 cohorts; "
               "year 5 only from 2019-2020.")

with right:
    grid = np.linspace(-0.15, 0.15, 61)
    mid = base - grid * exposure
    sl, sl_se = r["pretrend_slope"], r["pretrend_slope_se"]
    fig2 = go.Figure()
    fig2.add_vrect(x0=sl - 1.96 * sl_se, x1=sl + 1.96 * sl_se, fillcolor=GREY, opacity=0.15, line_width=0,
                   annotation_text="observed pre-trend, 95% CI", annotation_position="top left")
    fig2.add_trace(go.Scatter(x=grid, y=mid + 1.96 * se, line=dict(width=0), showlegend=False))
    fig2.add_trace(go.Scatter(x=grid, y=mid - 1.96 * se, line=dict(width=0), fill="tonexty",
                              fillcolor="rgba(31,78,121,0.18)", showlegend=False))
    fig2.add_trace(go.Scatter(x=grid, y=mid, line=dict(color=BLUE), showlegend=False))
    fig2.add_hline(y=thr, line_dash="dash", line_color=RED)
    fig2.add_hline(y=0, line_color=GREY, line_width=1)
    fig2.add_vline(x=trend, line_color=RED, line_width=1)
    fig2.update_layout(title="How much pre-existing drift would change the answer",
                       xaxis_title="Assumed drift in launch states (pp per year)", yaxis_title="Effect (pp)",
                       template="plotly_white", height=400)
    st.plotly_chart(fig2, width="stretch")
    st.caption(f"The grey band is the drift the pre-launch data allow ({sl:+.3f} pp per year, "
               f"SE {sl_se:.3f}). Drift outside it is an assumption, not evidence.")

# ------------------------------------------------------------ detail
with st.expander("Robustness checks (average effect)"):
    st.dataframe({k: [c[k] for c in r["checks"]] for k in ["check", "estimate", "se", "ci_low", "ci_high"]},
                 hide_index=True, width="stretch")
    b = r["balance_check"]
    st.write(f"Same design on card balance per capita: {b['estimate']:+.1f} $ (95% CI {b['ci_low']:+.1f} to "
             f"{b['ci_high']:+.1f}), so launch did not visibly change balances.")

st.info("**Limits.** The estimate is for states that launched in 2019-2024, measured with state totals. "
        "Applying it to a new launch state, or to years beyond 5, is an extrapolation. The charge-off share and "
        "balances are your inputs, not estimates. A shock that starts exactly at launch (not a drift) is not "
        "covered by the drift slider; see the report's Threats section.")
