"""Mobile sports betting launch and credit card delinquency: staggered DiD (Callaway-Sant'Anna by hand).

Functions used by notebooks/consulting_report.ipynb and by `python -m src.analysis`, which rebuilds results.json
(the only file the Streamlit app reads).

Data (data/raw/):
  area_report_by_year.xlsx  NY Fed state household debt, sheet creditcard_delinq (% of balances 90+ days late, Q4)
                            and sheet creditcard (card balance per capita, $)
  launch_data.xlsx          state, status, online launch date (OutKick state guide)
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
STATE_COL, LAUNCH_COL = "State", "Online Launch"
CUTOFF_MONTH = 6          # launch counts in year y if month <= 6, else y+1
LAST_DATA_YEAR = 2025
START_YEAR = 2012
RETAIL_ONLY = ["MS", "MT", "NE", "NM", "ND", "SD", "WA", "WI"]
THRESHOLD = 0.5           # client's decision threshold, pp
SEED, B = 42, 500

NAME_TO_CODE = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
    "colorado": "CO", "connecticut": "CT", "delaware": "DE", "district of columbia": "DC",
    "washington dc": "DC", "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY",
    "louisiana": "LA", "maine": "ME", "maryland": "MD", "massachusetts": "MA", "michigan": "MI",
    "minnesota": "MN", "mississippi": "MS", "missouri": "MO", "montana": "MT", "nebraska": "NE",
    "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM",
    "new york": "NY", "north carolina": "NC", "north dakota": "ND", "ohio": "OH",
    "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI",
    "south carolina": "SC", "south dakota": "SD", "tennessee": "TN", "texas": "TX",
    "utah": "UT", "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}
CODES = set(NAME_TO_CODE.values())


# ---------------------------------------------------------------- data
def to_code(name):
    s = str(name).strip()
    if s.upper() in CODES:
        return s.upper()
    key = re.sub(r"\s+", " ", re.sub(r"[.,]", " ", s.lower())).strip()
    return NAME_TO_CODE.get(key)


def load_nyfed(sheet="creditcard_delinq", value="cc_delinq90"):
    """NY Fed state sheet, wide Q4_YYYY columns -> long (state, year, value)."""
    df = pd.read_excel(RAW / "area_report_by_year.xlsx", sheet_name=sheet, header=8)
    df = df.rename(columns={df.columns[0]: "state"})
    df["state"] = df["state"].astype(str).str.strip()
    df = df[df["state"].isin(CODES)]
    year_cols = {c: int(m.group()) for c in df.columns if (m := re.search(r"(19|20)\d{2}", str(c)))}
    df = df[["state", *year_cols]].melt(id_vars="state", var_name="col", value_name=value)
    df["year"] = df["col"].map(year_cols)
    df[value] = pd.to_numeric(df[value], errors="coerce")
    return df[["state", "year", value]]


def parse_launch(x):
    if pd.isna(x):
        return pd.NaT
    if isinstance(x, (int, float, np.integer, np.floating)):
        return pd.Timestamp(int(x), 1, 1)
    return pd.to_datetime(str(x).strip(), errors="coerce")


def load_launch(cutoff_month=CUTOFF_MONTH):
    launch = pd.read_excel(RAW / "launch_data.xlsx")
    launch["code"] = launch[STATE_COL].map(to_code)
    launch["launch"] = launch[LAUNCH_COL].map(parse_launch)
    yr, mo = launch["launch"].dt.year, launch["launch"].dt.month
    launch["first_treat_year"] = np.where(mo <= cutoff_month, yr, yr + 1)
    launch["group"] = np.select(
        [yr < 2018,
         launch["first_treat_year"] <= LAST_DATA_YEAR,
         launch["first_treat_year"] > LAST_DATA_YEAR,
         launch["code"].isin(RETAIL_ONLY)],
        ["always_treated", "treated", "not_yet_in_data", "retail_only"],
        default="never",
    )
    return launch[["code", "launch", "first_treat_year", "group"]].rename(columns={"code": "state"})


def build_panel(cutoff_month=CUTOFF_MONTH, with_balance=True):
    """State-year panel, 2012-2025, NV dropped. Adds cc_balance_pc ($ per capita) if with_balance."""
    panel = load_nyfed().merge(load_launch(cutoff_month), on="state", how="left", validate="m:1")
    assert panel["group"].notna().all(), "a state is missing from the launch file"
    if with_balance:
        panel = panel.merge(load_nyfed("creditcard", "cc_balance_pc"), on=["state", "year"], how="left")
    panel = panel[(panel["year"] >= START_YEAR) & (panel["group"] != "always_treated")]
    panel["post"] = (panel["year"] >= panel["first_treat_year"]).astype(int)
    return panel.reset_index(drop=True)


def to_arrays(panel, outcome="cc_delinq90"):
    """Wide outcome matrix (states x years), cohort vector G (NaN = control), years, state index, groups."""
    Y = panel.pivot(index="state", columns="year", values=outcome)
    info = panel.drop_duplicates("state").set_index("state").reindex(Y.index)
    G = info["first_treat_year"].where(info["group"] == "treated").to_numpy(dtype=float)
    return dict(Ya=Y.to_numpy(dtype=float), G=G, years=Y.columns.to_numpy(),
                states=Y.index.to_numpy(), groups=info["group"].to_numpy())


# ---------------------------------------------------------------- estimator
def _wmean(x, w):
    ok = ~np.isnan(x) & (w > 0)
    return np.average(x[ok], weights=w[ok]) if w[ok].sum() > 0 else np.nan


def cs_att(Ya, G, years, w=None):
    """Callaway-Sant'Anna ATT: 2x2 DiDs vs states not treated by t (base year g-1), cohort-size weights.
    w = weight per state (ones, or bootstrap counts). Returns overall ATT and dict {(g, t): ATT(g,t)}."""
    w = np.ones(len(G)) if w is None else w
    cohorts = sorted(np.unique(G[~np.isnan(G)]).astype(int))
    cells, num, den = {}, 0.0, 0.0
    for g in cohorts:
        tr, b = G == g, np.flatnonzero(years == g - 1)[0]
        n_g = w[tr].sum()
        for j, t in enumerate(years):
            if t == g - 1 or n_g == 0:
                continue
            ctrl = (np.isnan(G) | (G > max(t, g - 1))) & (G != g)
            dY = Ya[:, j] - Ya[:, b]
            cells[(g, t)] = att = _wmean(dY[tr], w[tr]) - _wmean(dY[ctrl], w[ctrl])
            if t >= g and not np.isnan(att):
                num, den = num + n_g * att, den + n_g
    return num / den, cells


KS = [k for k in range(-6, 6) if k != -1]   # event times; -1 is the base year


def event_time(cells, G, w=None, ks=KS):
    """Aggregate ATT(g,t) to ATT(e), e = t - g, with cohort-size weights."""
    w = np.ones(len(G)) if w is None else w
    out = {}
    for k in ks:
        pairs = [(w[G == g].sum(), a) for (g, t), a in cells.items() if t - g == k and not np.isnan(a)]
        den = sum(n for n, _ in pairs)
        out[k] = sum(n * a for n, a in pairs) / den if den > 0 else np.nan
    return out


def bootstrap(Ya, G, years, B=B, seed=SEED, ks=KS):
    """State-cluster bootstrap (same draws as the notebook). Returns overall draws and ATT(e) draws."""
    n, rng = len(G), np.random.default_rng(seed)
    overall, et = np.empty(B), np.empty((B, len(ks)))
    for i in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        overall[i], cells = cs_att(Ya, G, years, w)
        et[i] = list(event_time(cells, G, w, ks).values())
    return overall, et


def estimate(Ya, G, years, label="Baseline", B=B):
    est, cells = cs_att(Ya, G, years)
    draws, _ = bootstrap(Ya, G, years, B)
    se = float(np.std(draws, ddof=1))
    return dict(check=label, estimate=float(est), se=se, ci_low=float(est - 1.96 * se),
                ci_high=float(est + 1.96 * se))


def mean_exposure(cells, G):
    """Cohort-size-weighted mean of (e + 1) over the post cells: a linear parallel-trends violation of
    s pp per year (zero at e = -1) biases the overall ATT by s * mean_exposure."""
    pairs = [((G == g).sum(), t - g + 1) for (g, t), a in cells.items() if t >= g and not np.isnan(a)]
    return sum(n * x for n, x in pairs) / sum(n for n, _ in pairs)


def robustness_value(t_stat, dof, q=1.0):
    """Cinelli and Hazlett's RV_q (share of residual variance a confounder needs to explain)."""
    f = q * abs(t_stat) / np.sqrt(dof)
    return 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)


# ---------------------------------------------------------------- checks
def robustness_table(panel, B=B):
    a = to_arrays(panel)
    Ya, G, years, st, grp = a["Ya"], a["G"], a["years"], a["states"], a["groups"]
    Ya_nc = Ya.copy(); Ya_nc[:, np.isin(years, [2020, 2021])] = np.nan
    Ya_pl = Ya.copy(); Ya_pl[years[None, :] >= G[:, None]] = np.nan

    def run(label, keep=None, Y_=None, G_=None):
        keep = np.ones(len(G), bool) if keep is None else keep
        return estimate((Ya if Y_ is None else Y_)[keep], (G if G_ is None else G_)[keep], years, label, B)

    rows = [run("Baseline"),
            run("Drop retail-only controls", keep=grp != "retail_only"),
            run("Drop MO", keep=st != "MO"),
            run("Drop 2020-21 years", Y_=Ya_nc),
            run("Drop 2020 + 2021 cohorts", keep=~np.isin(G, [2020, 2021])),
            run("Placebo: launch 3 yrs early", Y_=Ya_pl, G_=G - 3)]
    rows += [run(f"Leave out {int(g)} cohort", keep=G != g) for g in sorted(np.unique(G[~np.isnan(G)]))]
    oct_ = to_arrays(build_panel(cutoff_month=10, with_balance=False))
    rows.append(estimate(oct_["Ya"], oct_["G"], oct_["years"], "October cutoff for launch year", B))
    return pd.DataFrame(rows).set_index("check")


# ---------------------------------------------------------------- export
def export_results(path=ROOT / "results.json", B=B):
    panel = build_panel()
    a = to_arrays(panel)
    Ya, G, years = a["Ya"], a["G"], a["years"]
    est, cells = cs_att(Ya, G, years)
    draws, et_draws = bootstrap(Ya, G, years, B)
    se = float(np.std(draws, ddof=1))
    ks = KS
    et = event_time(cells, G, ks=ks)
    et_se = np.nanstd(et_draws, axis=0, ddof=1)
    # linear pre-trend slope from the CS leads (LS through the origin on x = e + 1), with bootstrap SE
    pre = [i for i, k in enumerate(ks) if k < -1]
    x = np.array([ks[i] + 1.0 for i in pre])
    slope = float(x @ np.array([et[ks[i]] for i in pre]) / (x @ x))
    slope_se = float(np.std(et_draws[:, pre] @ x / (x @ x), ddof=1))
    n_cohorts = {k: sorted({int(g) for (g, t), v in cells.items() if t - g == k and not np.isnan(v)}) for k in ks}

    table = robustness_table(panel, B)
    bal = to_arrays(panel, "cc_balance_pc")
    bal_row = estimate(bal["Ya"], bal["G"], bal["years"], "Card balance per capita ($)", B)

    pre_mean = panel.loc[panel["year"] < 2019, "cc_delinq90"].mean()
    treated_2025 = panel.loc[(panel["group"] == "treated") & (panel["year"] == LAST_DATA_YEAR), "cc_delinq90"].mean()
    results = {
        "question": "Does launching legal mobile sports betting raise credit card delinquency?",
        "client": "Credit card issuer deciding whether to tighten underwriting in launch states",
        "design": "Staggered DiD (Callaway-Sant'Anna, not-yet-treated and never-treated controls)",
        "estimand": "ATT: average effect in states that launched, 2019-2024 cohorts",
        "unit": "pp of card balances 90+ days delinquent",
        "estimate": float(est), "se": se, "ci_low": float(est - 1.96 * se), "ci_high": float(est + 1.96 * se),
        "threshold": THRESHOLD,
        "n_state_years": int(len(panel)), "n_states": int(panel["state"].nunique()),
        "n_treated": int((~np.isnan(G)).sum()),
        "baseline_pre_mean": float(pre_mean), "treated_2025_mean": float(treated_2025),
        "mean_exposure_years": float(mean_exposure(cells, G)),
        "pretrend_slope": slope, "pretrend_slope_se": slope_se,
        "event_time": [{"e": k, "att": float(et[k]), "se": float(et_se[i]), "cohorts": n_cohorts[k]}
                       for i, k in enumerate(ks) if not np.isnan(et[k])],
        "checks": [{**r, "check": c} for c, r in table.round(4).to_dict("index").items()],
        "balance_check": bal_row,
        "seed": SEED, "bootstrap_draws": B,
    }
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    return results


if __name__ == "__main__":
    r = export_results()
    print(f"ATT {r['estimate']:+.3f} pp (SE {r['se']:.3f}), 95% CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")
    for c in r["checks"]:
        print(f"  {c['check']:<34} {c['estimate']:+.3f}  [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]")
    b = r["balance_check"]
    print(f"  {'Balance per capita ($)':<34} {b['estimate']:+.1f}  [{b['ci_low']:+.1f}, {b['ci_high']:+.1f}]")
    print("ATT(e):", {d["e"]: round(d["att"], 3) for d in r["event_time"]})
    print(f"CS pre-trend slope {r['pretrend_slope']:+.4f} pp/yr (SE {r['pretrend_slope_se']:.4f}); "
          f"mean exposure (e+1) = {r['mean_exposure_years']:.2f}; wrote results.json")
