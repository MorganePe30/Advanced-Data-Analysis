# Analysis log

Notebook numbers refer to the final numbering (renumbered on 2026-12-09 so that the figures notebook, 13, runs after the notebooks that produce its inputs).

## Main specification (announced in the proposal, fixed before any model was run)
Target: change in real prices over the next 8 quarters. Feature 1: change in real prices over the previous
20 quarters. Cycles: prediction dates 1985-1996 and 2005-2012. Each model is fitted on one cycle and tested on the other.

## Order of the work
1. Baseline, Lasso (3 features), polynomial regression, bootstrap by state (notebook 03). Result: no model beats the naive prediction with a 5-year window.
2. Nine pre-announced robustness variants (notebook 04), all reported.
3. Rise window of 3 to 10 years. EXPLORATORY: decided after seeing the variants. Cycle 1 fixed to 1990-1996 for all windows so the sample does not change.
4. Model comparison table, confidence intervals by state bootstrap (known limitation: they ignore overlap in time and the common national cycle, so they are probably too narrow) (notebook 05).
5. State residuals for 5- and 8-year windows (notebook 05).
6. Cross-sectional analysis (notebook 06). EXPLORATORY: added after reviewing the results above, because pooled regressions mix the national cycle with the differences between states. Includes block bootstrap, permutation test (descriptive only) and Lasso on relative data.
7. National benchmark check: feature 3 built with the FHFA national index (USSTHPI) instead of the average of the states (notebook 07). Robustness check.
8. Alternative target: worst peak-to-trough fall within 12 quarters, cross-sectional, windows 3 to 10 years (notebook 08). Robustness check.
9. Decision tree, random forest, gradient boosting on relative data (notebook 09). EXPLORATORY. Hyperparameter grids fixed in advance, chosen by cross-validation grouped by state on the training cycle only.
10. Clustering of the states by the path of their real prices, k-means and Ward (notebook 10). EXPLORATORY and descriptive only: the paths include prices after the prediction dates. The slope by group uses the 8-year rise window.
11. Leave-one-state-out validation of the transfer between cycles (notebook 11). Uses cycle 1 = 1985-1996.
12. Small neural network (MLP) on the same footing as the tree models (notebook 12). EXPLORATORY. Grid fixed in advance and not changed after seeing the results.
13. Figures of the paper (notebook 13).

## Changes after a full code review (2026-12-02)
- In data measured relative to the cross-state mean, the 5-year rise and "growth relative to the country" are identical (the national term is the same for all states at a date and is removed by the demeaning). Feature 3 was removed from the relative-data models (notebooks 06, 09, 12 only; it stays in the pooled models). Effect on results: small.
- Measurement-noise check added after the review (notebook 04, variants 7a and 7b: prices smoothed over 4 quarters; without HI, WV, VT, SD, AK, DC). EXPLORATORY, not pre-announced. Signs of the slopes unchanged, RMSE gain still not positive.
- Notebook 07 reads the national series from data/raw instead of downloading it at each run.

## Rules
- Every specification run is reported, whatever its sign.
- The 5-year pooled specification remains the main result. Steps 3, 6, 9, 10, 12 and the noise check are exploratory.
- No model or specification is tuned after seeing its test results.
