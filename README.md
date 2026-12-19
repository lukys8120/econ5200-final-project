# Mobile sports betting and credit card delinquency

ECON 5200 final project (consulting report). Lukas Sadil, Northeastern University, Fall 2026.

- **Video (5 min) & Report (PDF):** https://drive.google.com/drive/folders/1uy4B1u8XZuHVD6dKTvtLrj8CNO7VxObW?usp=sharing
- **Dashboard:** https://econ-5200-final-dashboard.streamlit.app/

## Question

A credit card issuer will tighten underwriting in states that launch legal mobile sports betting if launch raises
the share of card balances 90+ days delinquent by at least 0.5 pp. Does it?

## Answer

Callaway-Sant'Anna ATT: **+0.19 pp (95% CI -0.07 to 0.45)**, 30 launch states in six cohorts (2019-2024),
50 states, 2012-2025. The whole interval sits below 0.5 pp, so the client's rule says do not tighten. The effect
grows with time since launch (about +0.40 pp by year 3, 95% CI 0.01 to 0.79), and those later years rest on the
2019-2022 cohorts only. Key assumption: parallel trends (pre-launch leads are flat).

## Reproduce

```bash
git clone https://github.com/lukys8120/econ5200-final-project && cd econ5200-final-project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.analysis        # rebuilds results.json (about 20 s, 500 bootstrap draws, seed 42)
streamlit run app.py          # dashboard, reads results.json only
```

The notebook `notebooks/consulting_report.ipynb` prints every number in the report.

## Repository

| Path | What it is |
|---|---|
| `src/analysis.py` | Data loading, panel build, Callaway-Sant'Anna estimator, bootstrap, robustness checks, `results.json` export |
| `app.py` | Streamlit dashboard (what-if scenarios; fits no model) |
| `results.json` | Estimates the dashboard reads, written by `src/analysis.py` |
| `notebooks/consulting_report.ipynb` | Full analysis and report text |
| `data/raw/` | `area_report_by_year.xlsx` (NY Fed state household debt), `launch_data.xlsx` (launch dates) |
| `ai-appendix.md` | AI methodology appendix (P.R.I.M.E.) |

## Data

- **Outcome:** NY Fed Consumer Credit Panel / Equifax, State Level Household Debt Statistics, sheet
  `creditcard_delinq` (% of card balances 90+ days delinquent, Q4 of each year). Sheet `creditcard`
  (balance per capita) is used in one check.
- **Treatment:** online sports betting launch dates by state (OutKick state-by-state guide). A launch counts in
  year y if it happened by June, else y+1. Nevada dropped (treated since 2010); Missouri (Dec 2025) is untreated
  in the sample; 8 retail-only states are controls.

## Questions

Open a GitHub Issue. I answer every one in writing.
