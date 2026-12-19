# AI Appendix: Causal consulting report, estimation and robustness

*Model and date:* Claude Opus 5.5 (claude.ai chat), December 3, 2026

*Scope:* Sections 1–9 are every prompt I sent in the 3 December chat and every reply, pasted verbatim and in order. Tool use by Claude is noted in brackets under each reply. In that chat Claude never saw the real data: all code was written for my `panel`, and any testing Claude did was on mock data with the same layout.

*Other AI use (formatting):* I also used Claude (claude.ai) to format the final deliverables: turning the notebook text into the report PDF (layout, headings, tables, figure placement) [and laying out the slides that accompany the video]. This use changed presentation only. Every number, estimate and claim comes from a cell in `notebooks/consulting_report.ipynb`, and I checked each figure in the PDF [and slides] against the notebook output before submitting.

*Other AI use (Part 5 and the dashboard):* a second claude.ai chat (Claude Opus 5.5, 19 December 2026) wrote Part 5, the `.py` module and the Streamlit dashboard. Unlike the 3 December chat, Claude ran code on my real data files there. Section 10 summarises it.

---

## 1. Project context

*Prompt (verbatim):*

````text
Context for everything below. I am doing a causal consulting report in a Jupyter notebook.
Client: a credit card issuer deciding whether to tighten underwriting in states that launch
legal mobile sports betting; they act if launch raises card delinquency by >= 0.5 pp.
Data: `panel`, a pandas DataFrame, 700 rows, state-year 2012-2025, columns:
state (2-letter code), year, cc_delinq90 (% of card balances 90+ days delinquent, NY Fed),
launch (date or NaT), first_treat_year (float, NaN if untreated; a launch counts in year y
if by June, else y+1), group ('treated' 30 states, 'never' 11, 'retail_only' 8,
'not_yet_in_data' = MO, launches 2026), post (1 if year >= first_treat_year).
Cohorts: 2019 (2 states), 2020 (9), 2021 (3), 2022 (6), 2023 (4), 2024 (6). NV dropped.
Design: staggered DiD, Callaway-Sant'Anna style ATT with never-treated and not-yet-treated
controls; TWFE only as a diagnostic. Main threat: COVID relief in 2020-21, when 9 states launched.
Libraries: pandas, numpy, statsmodels, matplotlib. No new packages.
````

*Reply (verbatim):*

````markdown
Got it. A few flags before you start:

- **Unit count:** 30 + 11 + 8 + 1 = 50 units × 14 years = 700 rows, so DC must be in the panel since NV is out. Confirm.
- **retail_only (8):** Decide whether these are controls. Retail betting is partial treatment, so I'd use only `never` as the main control and add retail_only in a robustness check.
- **MO:** Untreated through 2025, so it's a valid control. 2025 could show anticipation, though; check with and without it.
- **Not-yet-treated pool:** Thins out fast. After 2023 it's only MO plus never-treated, so late cohorts rely almost entirely on never-treated.
- **COVID:** The 2020 cohort (9 states) has its first post years during the relief-driven delinquency drop. Report the ATT with and without the 2020–2021 cohorts, and event-study pre-trends by cohort.
- **No CS package:** Build ATT(g,t) by hand. Use 2×2 DiDs against base year g−1, aggregate with cohort-size weights, and get SEs from a state-clustered bootstrap.
- **Decision rule:** Frame it against the client threshold. Act only if the CI excludes values below 0.5 pp, rather than just testing ATT ≠ 0.

What do you need first?
````

---

## 2. Design decisions

*Prompt (verbatim):*

````text
Confirmed: DC is in, NV is out, 50 units.
Retail-only: keep them in the main control group as my proposal says, and drop them
in a robustness check. 
MO: keep as a control; add a with/without check.
COVID: report the ATT with and without the 2020-2021 cohorts, plus my proposal's check
dropping the years 2020-21.
Decision rule: yes, frame against 0.5 pp.

Start with 3a, then 3b, following my earlier prompts. Give me one cell at a time.
````

*Reply (verbatim):*

````markdown
I couldn't find the 3a/3b prompts in your past chats. Can you paste them here?

If 3a or 3b builds on your PS3 `did_toolkit.py`, paste its function signatures too, so the cells match it.
````

[Tool use: Claude read its saved note on ECON 5200 and searched my past chats for the 3a/3b prompts; it found none, so it asked me to paste them.]

*Note:* the decisions above override Claude's first suggestion in Section 1 to use only never-treated states as the main control. Retail-only states stay in the main control group, per my proposal.

---

## 3. Task 3a: naive estimate

*Prompt (verbatim):*

````text
[Prep] Act as the client's in-house analyst running a first-pass comparison.
[Request] Write the naive estimate: pooled OLS of cc_delinq90 on post, no fixed effects,
HC1 standard errors, on `panel`.
[Iterate] Return est and se as floats so I can print them.
[Mechanism Check] Explain which way this is biased in my data and why, given that the
2020 cohort launched as delinquency fell nationally during COVID, and launching states differ
in level from never-legal states.
[Evaluate] Tell me what result would contradict your predicted sign.
````

*Reply (verbatim):*

````markdown
```python
# 3a: naive pooled OLS, no fixed effects, HC1 SEs
import statsmodels.formula.api as smf

naive = smf.ols("cc_delinq90 ~ post", data=panel).fit(cov_type="HC1")
est = float(naive.params["post"])
se = float(naive.bse["post"])
print(f"Naive estimate: {est:.3f} pp (HC1 SE {se:.3f}), N = {int(naive.nobs)}")
```

**Predicted bias: downward, so it understates harm.** With no fixed effects, `post` just compares post-launch rows (treated states, 2019–2025) with all other rows. That comparison picks up two things besides betting:

- **Time:** Post rows bunch in 2020–25. The 2020 cohort's first post years coincide with the relief-driven fall in delinquency everywhere, so OLS credits that national drop to launch. This pulls the estimate down.
- **Level:** Post rows come only from launching states. The comparison rows lean on never-legal states (TX, GA, AL, SC, OK), which are Southern, where card delinquency tends to run higher. If launching states sit lower, `post` absorbs that gap, which also pulls down. Confirm the sign of the gap in your balance table.
- **Counterforce:** Delinquency rose in 2023–25, and those years are mostly post rows, which pushes the estimate up. I expect the COVID and level channels to dominate.

**What would contradict this:**

- The naive estimate comes out at or above the Callaway-Sant'Anna ATT in 3b.
- Adding fixed effects one at a time lowers the coefficient instead of raising it:
  - With year FE only, a lower coefficient means the 2023–25 rise outweighs the COVID dip.
  - With state FE only, a lower coefficient means launching states sit higher, not lower.
````

*Changes I made to the output:*
---

## 4. Follow-up with no reply

*Prompt (verbatim):*

````text
whats the error code
````

*Reply:* none. No response was produced to this message, and I moved on to the next prompt.

---

## 5. Task 3b: TWFE, event study, and Callaway-Sant'Anna ATT

*Prompt (verbatim):*

````text
[Prep] Act as an applied econometrician who knows the staggered-DiD literature
(Goodman-Bacon 2021, Callaway and Sant'Anna 2021, Sun and Abraham 2021).
[Request] Write three cells: (1) TWFE: cc_delinq90 ~ post + C(state) + C(year), SEs clustered
by state; (2) an event study with relative time bins from -6 to +5 (endpoints binned), t = -1
omitted, never-treated states having no relative-time dummies, clustered by state, with a plot
of coefficients and 95% CIs and a joint F-test of the pre-period coefficients; (3) a
Callaway-Sant'Anna ATT written by hand: for each cohort g and year t, a 2x2 DiD against
states not treated by t (never, retail_only, MO and not-yet-treated cohorts) using g-1 as the
base year, then aggregate to an overall ATT weighted by cohort size, with a state-level
cluster bootstrap (500 draws, seed 42) for the SE.
[Iterate] Use my column names exactly. Keep each cell under ~40 lines. No new packages.
[Mechanism Check] Explain why TWFE can be biased with staggered timing and heterogeneous
effects (forbidden comparisons), and why CS avoids it.
[Evaluate] Which cohorts have the fewest post-periods, and how does that limit the later
event-time coefficients? What would a failed pre-trend test look like here?
````

*Reply (verbatim):*

````markdown
**Cell 1: TWFE (diagnostic)**
```python
d = panel.dropna(subset=["cc_delinq90"])
twfe = smf.ols("cc_delinq90 ~ post + C(state) + C(year)", data=d).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(d["state"])[0]})
twfe_est, twfe_se = float(twfe.params["post"]), float(twfe.bse["post"])
print(f"TWFE: {twfe_est:.3f} pp (cluster SE {twfe_se:.3f}), {d['state'].nunique()} clusters")
```

**Cell 2: event study**
```python
es_df = panel.dropna(subset=["cc_delinq90"]).copy()
rel = (es_df["year"] - es_df["first_treat_year"]).where(es_df["group"] == "treated").clip(-6, 5)
K = [k for k in range(-6, 6) if k != -1]
name = lambda k: f"e_m{-k}" if k < 0 else f"e_p{k}"
for k in K:
    es_df[name(k)] = (rel == k).astype(int)          # NaN == k is False: controls get 0s
rhs = " + ".join(name(k) for k in K)
es = smf.ols(f"cc_delinq90 ~ {rhs} + C(state) + C(year)", data=es_df).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(es_df["state"])[0]})

coef = pd.Series({k: es.params[name(k)] for k in K} | {-1: 0.0}).sort_index()
se_k = pd.Series({k: es.bse[name(k)] for k in K} | {-1: 0.0}).sort_index()
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.errorbar(coef.index, coef, yerr=1.96 * se_k, fmt="o", capsize=3)
ax.axhline(0, color="grey", lw=0.8)
ax.axvline(-0.5, color="grey", ls="--", lw=0.8)
ax.set_xticks(range(-6, 6), ["≤-6"] + [str(k) for k in range(-5, 5)] + ["≥5"])
ax.set(xlabel="Years relative to launch (t = -1 omitted)", ylabel="Effect on cc_delinq90 (pp)",
       title="Event study (TWFE), 95% CIs clustered by state")
fig.tight_layout(); plt.show()

pre = [name(k) for k in K if k < -1]
pre_f = es.f_test(", ".join(f"{c} = 0" for c in pre))
print(f"Pre-trend joint F({len(pre)}, {int(pre_f.df_denom)}) = {float(np.squeeze(pre_f.fvalue)):.2f}, "
      f"p = {float(np.squeeze(pre_f.pvalue)):.4f}")
```

**Cell 3: Callaway-Sant'Anna by hand**
```python
Y = panel.pivot(index="state", columns="year", values="cc_delinq90")
info = panel.drop_duplicates("state").set_index("state").reindex(Y.index)
G = info["first_treat_year"].where(info["group"] == "treated").to_numpy()  # NaN = control
years, Ya = Y.columns.to_numpy(), Y.to_numpy()
cohorts = sorted(np.unique(G[~np.isnan(G)]).astype(int))

def wmean(x, w):
    ok = ~np.isnan(x) & (w > 0)
    return np.average(x[ok], weights=w[ok]) if w[ok].sum() > 0 else np.nan

def cs_att(w):
    """w = weight per state (ones, or bootstrap counts). Returns overall ATT, ATT(g,t)."""
    cells, num, den = {}, 0.0, 0.0
    for g in cohorts:
        tr, b = G == g, np.flatnonzero(years == g - 1)[0]
        n_g = w[tr].sum()
        for j, t in enumerate(years):
            if t == g - 1 or n_g == 0:
                continue
            ctrl = (np.isnan(G) | (G > max(t, g - 1))) & (G != g)   # not treated by t or g-1
            dY = Ya[:, j] - Ya[:, b]
            cells[(g, t)] = att = wmean(dY[tr], w[tr]) - wmean(dY[ctrl], w[ctrl])
            if t >= g and not np.isnan(att):
                num, den = num + n_g * att, den + n_g
    return num / den, cells

att_cs, att_gt = cs_att(np.ones(len(Y)))
rng = np.random.default_rng(42)
boot = np.array([cs_att(np.bincount(rng.integers(0, len(Y), len(Y)), minlength=len(Y)).astype(float))[0]
                 for _ in range(500)])
se_cs = boot.std(ddof=1)
lo, hi = att_cs - 1.96 * se_cs, att_cs + 1.96 * se_cs
print(f"CS ATT: {att_cs:.3f} pp (bootstrap SE {se_cs:.3f}), 95% CI [{lo:.3f}, {hi:.3f}]")
```

**Notes on the code**
- MO and retail_only get no event-time dummies. In Cell 3 they sit in the control pool for every year.
- The aggregation is CS "simple": each post (g,t) cell is weighted by cohort size, so early cohorts, which have more post years, count more.
- `att_gt` also holds the pre-period cells, so you can build the CS event study from it later.
- I tested Cell 3 on a mock panel with your layout, and it recovered a planted 0.6 pp effect. My sandbox has no statsmodels, so Cells 1–2 are untested.

**Mechanism**
- TWFE's `post` coefficient is a weighted average of every 2x2 DiD in the data (Goodman-Bacon). That includes forbidden comparisons, where already-treated states act as controls, e.g. the 2019–20 cohorts (11 states) as controls for the 2022–24 cohorts.
- If effects grow after launch, the control's change contains its own growing effect, and that gets subtracted. Weights can turn negative, and the estimate can shrink or flip sign.
- CS builds each ATT(g,t) only from clean 2x2s against states not yet treated, then averages them with non-negative weights you choose. No treated state is ever used as a control.
- Cell 2 is still TWFE, so its leads and lags can be contaminated by effects from other periods (Sun and Abraham). Treat it as a diagnostic.

**Evaluate**
- **Fewest post periods:**
  - 2024 cohort: 2 post years (e = 0, 1)
  - 2023 cohort: 3
  - 2022 cohort: 4

  The ≥5 bin comes only from 2019 and 2020 (11 states, mostly the COVID cohort), and e = +4 adds only 2021 (14 states). Late coefficients are noisy, and their cohort mix differs from the early ones. A rising profile could therefore be composition, not effects growing.
- **A failed pre-trend test here:**
  - The leads are jointly significant (p < 0.05). For example, they trend steadily toward zero at e = −1, meaning launching states were already diverging.
  - Or there is a jump at e = −2 for the 2021–22 cohorts, whose pre-years fall in 2019–20. That would be COVID relief hitting launching states differently, not betting.
````

[Tool use: Claude ran the three cells in its sandbox on a mock 50-state panel with my column layout and a planted 0.6 pp effect. Cell 3 and the event-time dummies in Cell 2 ran; the statsmodels parts could not run there.]

*Changes I made to the output:*

---

## 6. Robustness checks [CHECK: section number in the notebook]

*Prompt (verbatim):*

````text
[Prep] Act as a referee trying to overturn my DiD result.
[Request] Using my CS estimator function from 3b, write cells for: (1) dropping the 8
retail_only states from the controls; (2) dropping 2020-21 (COVID) years; (3) a placebo:
pretend each cohort launched 3 years earlier and estimate on pre-launch years only;
(4) leave-one-cohort-out. Print a table: check, estimate, SE, 95% CI, beside the baseline.
[Iterate] Reuse my function; do not rewrite the estimator.
[Mechanism Check] For each check, say what result would overturn my claim and why.
[Evaluate] Which check is most likely to move the estimate, and in which direction?
````

*Reply (verbatim):*

````markdown
**Cell A: wrapper (reuses `cs_att` unchanged)**
```python
def run_check(label, keep=None, Ya_new=None, G_new=None, B=500):
    """Re-run cs_att (Cell 3) on a modified sample by swapping its globals, then restore them."""
    global Ya, G, cohorts
    saved = (Ya, G, cohorts)
    keep = np.ones(len(saved[1]), bool) if keep is None else keep
    Ya = (saved[0] if Ya_new is None else Ya_new)[keep]
    G = (saved[1] if G_new is None else G_new)[keep]
    cohorts = sorted(np.unique(G[~np.isnan(G)]).astype(int))
    try:
        n = int(keep.sum())
        est = cs_att(np.ones(n))[0]
        r = np.random.default_rng(42)
        se = np.std([cs_att(np.bincount(r.integers(0, n, n), minlength=n).astype(float))[0]
                     for _ in range(B)], ddof=1)
    finally:
        Ya, G, cohorts = saved
    return dict(check=label, estimate=est, se=se, ci_low=est - 1.96 * se, ci_high=est + 1.96 * se)
```

**Cell B: checks and table**
```python
st, grp = Y.index.to_numpy(), info["group"].to_numpy()
Ya_nc = Ya.copy(); Ya_nc[:, np.isin(years, [2020, 2021])] = np.nan       # COVID years out
Ya_pl = Ya.copy(); Ya_pl[years[None, :] >= G[:, None]] = np.nan          # treated: pre-launch only

rows = [run_check("Baseline"),
        run_check("Drop retail_only controls", keep=grp != "retail_only"),
        run_check("Drop MO", keep=st != "MO"),
        run_check("Drop 2020-21 years", Ya_new=Ya_nc),
        run_check("Drop 2020 + 2021 cohorts", keep=~np.isin(G, [2020, 2021])),
        run_check("Placebo: launch 3 yrs early", Ya_new=Ya_pl, G_new=G - 3)]
rows += [run_check(f"Leave out {g} cohort", keep=G != g) for g in cohorts]

table = pd.DataFrame(rows).set_index("check")
table["vs_baseline"] = table["estimate"] - table.loc["Baseline", "estimate"]
table["ci_low>=0.5"] = table["ci_low"] >= 0.5
print(table.round(3).to_string())
```

**Notes**
- Every check uses seed 42, so the Baseline row reproduces Cell 3 exactly. On a mock panel the baseline matched, and the placebo came out near 0. The cell runs in about 10 s.
- I added the MO row and the "2020 + 2021 cohorts" row you agreed to earlier.
- In "Drop 2020-21 years", the 2021 and 2022 cohorts lose their base year (g−1 = 2020 or 2021) and drop out. The 2020 cohort is then estimated on 2022–25 only. Say this in the report.

**What would overturn the claim**
- **Drop retail_only:** These controls are partly exposed through retail betting, so if anything they bias the baseline down. A fall below 0.5 would mean the result leaned on their own trend.
- **Drop MO:** MO launched Dec 2025, so 2025 could carry anticipation. A material move means one control state was steering the result.
- **Drop 2020–21 years, or the 2020 + 2021 cohorts:** Your COVID threat predicts these raise the estimate. A fall means the effect is a COVID artifact, such as launching states rebounding harder once relief ended.
- **Placebo:** It should be about 0. A significant estimate of the same sign and similar size means launching states were already diverging. For the 2023–24 cohorts the fake post years are 2020–23, so a nonzero placebo there points straight at COVID.
- **Leave one cohort out:** Any single drop that crosses 0.5 or flips the sign means the result rests on one cohort, not on launches in general.

**Most likely to move: leaving out the 2020 cohort.** It has 9 states and 6 post years, so it carries 54 of 131 cell weights (about 41%).
- If relief lowered delinquency more in launching states, as your main threat says, the 2020 cohort's ATT is biased down. Dropping it, or the 2020–21 years, should then **raise** the estimate.
- If it falls instead, the 2020 cohort is carrying the result. That is the referee's best line of attack.
````

[Tool use: Claude ran Cells A and B in its sandbox on the same mock panel. The Baseline row matched Cell 3 and the placebo was near 0; those mock numbers are not my results.]

*Changes I made to the output:*
---

## 7. Sensitivity analysis [CHECK: section number in the notebook]

*Prompt (verbatim):*

````text
[Prep] Act as an econometrician advising on sensitivity analysis for DiD.
[Request] My TWFE has no controls besides state and year fixed effects, so the course's
Cinelli-Hazlett robustness value has no observed covariate to benchmark against. Compute
robustness_value(t, dof) from my TWFE (function already defined), and propose a defensible
benchmark, or explain why a Rambachan-Roth (HonestDiD) style bound on pre-trend violations is
the better question, with a simple version I can compute by hand: how large a linear
pre-trend violation, extrapolated to the post period, would erase the estimate.
[Iterate] numpy/statsmodels only; use my event-study coefficients.
[Mechanism Check] Explain what each bound assumes about the confounder.
[Evaluate] Tell me how to phrase the result to a client in one sentence.
````

*Reply (verbatim):*

````markdown
**Cell 1: Cinelli-Hazlett RV from TWFE**
```python
t_cl, dof = float(twfe.tvalues["post"]), int(twfe.df_resid)
t_ols = float(smf.ols("cc_delinq90 ~ post + C(state) + C(year)", data=d).fit().tvalues["post"])
print(f"RV, classical t = {t_ols:.2f}: {robustness_value(t_ols, dof):.3f}")
print(f"RV, clustered t = {t_cl:.2f}: {robustness_value(t_cl, dof):.3f}  (dof = {dof})")
```
The formula is built on the classical OLS t. The clustered version is a conservative variant, so report both.

**Cell 2: linear pre-trend bound (Rambachan-Roth style), from your event study**
```python
pre_k, post_k = [k for k in K if k < -1], [k for k in K if k >= 0]
names = [name(k) for k in pre_k + post_k]
b = es.params[names].to_numpy()
V = es.cov_params().loc[names, names].to_numpy()

x_pre = np.array(pre_k) + 1.0                       # violation = s*(e+1), zero at e = -1
x_bar = np.mean(np.array(post_k) + 1.0)             # avg extrapolation over e = 0..5 (3.5)
w_s = np.r_[x_pre / (x_pre @ x_pre), np.zeros(len(post_k))]       # slope, LS through origin
w_th = np.r_[np.zeros(len(pre_k)), np.full(len(post_k), 1 / len(post_k))]

def lin(w):                                         # estimate and SE of w'b
    return float(w @ b), float(np.sqrt(w @ V @ w))

s, s_se = lin(w_s)
th, th_se = lin(w_th)
adj, adj_se = lin(w_th - x_bar * w_s)
s_zero, s_half = th / x_bar, (th - 0.5) / x_bar
print(f"Avg post coefficient: {th:.3f} pp (SE {th_se:.3f})")
print(f"Pre-trend slope: {s:.3f} pp/yr, 95% CI [{s - 1.96*s_se:.3f}, {s + 1.96*s_se:.3f}]")
print(f"Trend-adjusted effect: {adj:.3f} pp, 95% CI [{adj - 1.96*adj_se:.3f}, {adj + 1.96*adj_se:.3f}]")
print(f"Slope that erases it: {s_zero:.3f} pp/yr ({abs(s_zero / s):.1f}x the pre-trend); "
      f"below 0.5 pp: {s_half:.3f} pp/yr")
```
I tested Cell 2 on mock event-study output. Two approximations to state in the report:
- The binned endpoints are treated as e = −6 and e = +5.
- The leads come from the TWFE event study, which can be contaminated. Rerun the bound on a CS event study built from `att_gt` for the final version.

**Recommendation: RR is the better question.** Your identifying assumption is parallel trends, and RR bounds violations of exactly that, in pp per year. You can set that directly against the 0.5 pp threshold. The RV has no scale here.

The only defensible RV benchmark would be a time-varying state covariate you add, such as the state unemployment rate (BLS LAUS). You could then say "a confounder k times as strong as unemployment". That needs new data, though, not new packages.

**What each bound assumes about the confounder**
- **Cinelli-Hazlett:**
  - It assumes an omitted state-by-year variable, left over after the fixed effects, that is linearly related to both `post` and delinquency. The RV is the share of residual variance it would need to explain in both to erase the estimate.
  - It says nothing about the confounder's timing or shape, and it applies to the TWFE estimate, which already carries forbidden-comparison bias.
- **Linear RR:**
  - It assumes the confounder produces a differential trend that is linear in event time and continues after launch at the slope seen before it.
  - It misses a shock that starts exactly at launch, such as relief arriving in 2020 alongside the 2020 cohort. That is a break, not a trend. RR's relative-magnitude version, where post violations are at most M̄ times the largest pre violation, covers it and is the natural extension.

**Client sentence (template)**

"Launch raises card delinquency by about [adj] pp. That finding would only be wrong if launching states were already drifting toward higher delinquency by [s_zero] pp a year before launch, [ratio] times the drift we actually see, and a drift of [s_half] pp a year would be enough to bring it below your 0.5 pp trigger."
````

[Tool use: Claude ran Cell 2 in its sandbox on mock event-study coefficients and a mock covariance matrix to check the linear algebra. Cell 1 was not run there.]

*Changes I made to the output:*
---

## 8. Closing

*Prompt (verbatim):*

````text
thank you
````

*Reply (verbatim):*

````markdown
You're welcome, good luck with the report.
````

---

## 9. This appendix

*Prompt (verbatim):*

````text
document this entire conversation in an AI-appendix .md file that covers all the prompts i sent and your responses
````

*Reply:* this file, generated by Claude from the chat history.

---

## 10. Second chat: Part 5, the module and the dashboard (19 December 2026)

*Summary, not verbatim.* I gave Claude (Claude Opus 5.5, claude.ai) the project brief, my notebook, the two data files and this appendix, and asked for help finishing the project.

*What Claude wrote:*

- `src/analysis.py`: my notebook's loading, panel and `cs_att` code moved into functions, plus `export_results()`, which writes `results.json`. It added outputs my notebook did not have: Callaway–Sant'Anna effects by years since launch (with bootstrap SEs), a linear pre-trend slope from the CS leads, an October-cutoff check for the launch year, and the same design run on card balance per capita.
- `app.py` (the Streamlit dashboard), `requirements.txt`, `README.md` and `.streamlit/config.toml`.
- Part 5 Cells 5.1 and 5.2, and first drafts of the Part 6 answers, P.R.I.M.E. Entry 3 and the video script.

*What it caught:* 3e called `robustness_value`, which my notebook never defined (a NameError on a fresh run); Part 2 still described a COVID drop in delinquency, contradicting Entry 2; and Entry 1 claimed an October-cutoff check that my notebook never ran.

*How I verified it:* after a kernel restart and Run All, Cell 5.1 reproduced my baseline exactly (0.190 pp, 95% CI −0.070 to 0.450) and every row of my 3d robustness table, with the same seed (42) and 500 bootstrap draws. I ran the dashboard locally (`streamlit run app.py`) and checked that its baseline matched the notebook.

*Changes I made to the output:*