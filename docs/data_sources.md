# Data sources

All series are downloaded from FRED (Federal Reserve Bank of St. Louis).

| Variable | FRED series | Source | Frequency | Link (example) |
|---|---|---|---|---|
| House price index, 50 states + DC | `<ST>STHPI` | FHFA (all-transactions) | Quarterly | https://fred.stlouisfed.org/series/FLSTHPI |
| House price index, United States | `USSTHPI` | FHFA | Quarterly | https://fred.stlouisfed.org/series/USSTHPI |
| Income per capita, 50 states + DC | `<ST>PCPI` | BEA | Annual | https://fred.stlouisfed.org/series/FLPCPI |
| Consumer price index | `CPIAUCSL` | BLS | Monthly (averaged by quarter in `cpi_quarterly.csv`) | https://fred.stlouisfed.org/series/CPIAUCSL |

`<ST>` is the two-letter state code (e.g. `CA` for California).

Download dates:
- `hpi_states.csv`, `income_states.csv`, `cpi_quarterly.csv`: 2026-10-12.
- `hpi_us.csv` (`USSTHPI`): 2026-12-01. FRED had returned HTTP 403 on 2026-11-17 and answered again on 2026-12-01. This series is used only as a robustness check for feature 3; the main specification uses the simple average of the state series.

Licence: the FRED pages of these series carry the tag "Public Domain: Citation Requested". Full citations are given in the paper's references.
