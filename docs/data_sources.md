# Data sources

All series are downloaded from FRED (Federal Reserve Bank of St. Louis).

| Variable | FRED series | Source | Frequency | Link (example) |
|---|---|---|---|---|
| House price index, 50 states + DC | `<ST>STHPI` | FHFA (all-transactions) | Quarterly | https://fred.stlouisfed.org/series/FLSTHPI |
| House price index, United States | `USSTHPI` | FHFA | Quarterly | https://fred.stlouisfed.org/series/USSTHPI |
| Income per capita, 50 states + DC | `<ST>PCPI` | BEA | Annual | https://fred.stlouisfed.org/series/FLPCPI |
| Consumer price index | `CPIAUCSL` | BLS | Monthly (averaged by quarter in `cpi_quarterly.csv`) | https://fred.stlouisfed.org/series/CPIAUCSL |

`<ST>` is the two-letter state code (e.g. `CA` for California).

Download date: 2026-10-12 (hpi_states.csv, income_states.csv, cpi_quarterly.csv). USSTHPI (national house price index) not downloaded yet: FRED returned HTTP 403 on 2026-11-17.

Licence: the FRED pages of these series carry the tag "Public Domain: Citation Requested". Full citations are given in the paper's references.
