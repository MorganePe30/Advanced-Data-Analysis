# Do house-price booms predict declines across US cycles?

Individual semester project, Advanced Data Analytics (UNIL HEC), Morgane Perrot.

## Paper and video

- Paper (PDF): `paper/Advanced_Data_Analysis.pdf`
- Video presentation (YouTube, unlisted): https://youtu.be/o81wURrkMos

The project asks whether a rule learned from house-price booms in one US cycle (1985-1996 or 2005-2012) transfers to the other cycle, using quarterly data for the 50 states and DC. All results are reported, including the negative ones; variants run after seeing results are flagged as exploratory (see `docs/analysis_log.md`).

## Data

Quarterly FHFA house price index by state, annual BEA income per capita by state, and the CPI, plus the national FHFA series (USSTHPI), all from FRED (https://fred.stlouisfed.org). Licence: FRED "Public Domain: Citation Requested". Raw files are in `data/raw/`; origin and download dates are in `docs/data_sources.md`.

## How to run

Python 3.12 (tested with 3.12.12).

```bash
pip install -r requirements.txt
cd notebooks
for nb in [0-9]*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb" || break; done
```

Each notebook also runs on its own, top to bottom on a fresh kernel, as long as the earlier ones have been run once. Running time for all 13 notebooks: about 4 minutes on Nuvolos (no GPU or other special resource needed).

## Notebooks (run in this order)

| Notebook | What it does |
|---|---|
| `01_get_data` | Loads and checks the raw FRED files in `data/raw/` (set `REDOWNLOAD = True` to rebuild them from FRED) |
| `02_build` | Builds the state-by-date table (real prices, features, target) in `data/processed/` |
| `03_models` | Main pooled models and transfer between the two cycles |
| `04_robustness` | Planned variants, plus two exploratory measurement-noise variants |
| `05_report_tables` | Tables used in the paper |
| `06_cross_section` | Relative (cross-state) analysis: per-date slopes, bootstrap, permutation test, Lasso |
| `07_national_series` | Check of the equal-weight national series against the official USSTHPI |
| `08_drawdown_target` | Alternative target: drawdown |
| `09_nonlinear_models` | Trees, random forest, boosting |
| `10_clustering` | k-means and Ward clustering of price paths (descriptive); figures 6-7 |
| `11_leave_one_state_out` | Leave-one-state-out transfer |
| `12_neural_network` | Small neural network (MLP) |
| `13_figures` | Figures 1-5 and 8 |

## Code and outputs

- `src/`: shared code used by the notebooks (`data.py`, `features.py`, `models.py`, `validation.py`, `crosssection.py`, `clustering.py`, `neural.py`, `plots.py`)
- `tables/`: all result tables (CSV); `figures/`: all figures (PNG)
- `docs/analysis_log.md`: order of the work and which steps are exploratory
- `requirements.txt`: pinned package versions
