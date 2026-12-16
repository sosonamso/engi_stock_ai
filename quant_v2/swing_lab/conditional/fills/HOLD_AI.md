# Exit value after the third close

Predeclared after the price-only exit experiments. The third close is
motivated by that exploration. Same historical archive, no new evidence
about a future market, no deployment. The existing ten-point warning
comparison was launched separately. Never use a future close or future
constituents for an exit forecast.

* Primary population is B-only opening entries with original capital,
  costs, quantities and exits. Only consider survivors on their third
  close, without a current price-sale requirement, a changed price basis,
  an untradeable close or broken observations. Keep ordinary treatment
  of other holdings. Apply at most one extra next-open sale decision
  per original position. Do not trade before observing the third close.
* Train on B candidates from 2016, including unsuccessful outcomes.
  Fit at the beginning of each year 2022-26 on observations with both
  full potential maturity and actual baseline exit before that year.
  The label is the difference between the original net proceeds and
  selling at the first possible open after that close, divided by entry
  cost. Predicting a fresh 20-day purchase addresses a different question.
  Include relevant price discontinuity penalties and delayed exits.
* Test price-only ridge, market and current-rank additions, and a
  regularized extension with the original 50 factors and current 50.
  Standardize strictly on the training sample. Use the existing MLP,
  two-layer 1D CNN, LSTM and GRU with the same tabular information,
  fixed seeds and a 20-session view ending on the decision close for
  sequence models. Fit 8 epochs, batch 384, no test-set tuning. A sign
  decision based on their equal-weight mean estimated net advantage
  is the primary learned exit. Hold for nonnegative estimates. Require
  a half percentage point forecast margin as a sensitivity analysis.
  Never equate a higher likelihood of profit with higher net expectancy.
* Include no new sale, selling all third-close survivors, selling losers
  and selling by price and market alone as controls. Report both held
  trades and all forecastable offers, day-block uncertainty, downside,
  transactions, impact of a changed portfolio queue and short years.
  Compare a version with point scores and missing indicators only on
  the same 2022+ training observations against a matched input set
  without the points (test 2024 onward). No future cohort references.
* Use the same models on the separate touch portfolio, fitted separately.
  Reuse the baseline trained decisions under the adverse cost model for
  robustness. Keep the recovery policy independent of review. Report
  directional calibration, rank, P&L and controls even on weak results.
  Neither model weights nor individual holdings leave the runner.
