# Is the continuation model learning loss risk or just the position?

A retrospective extension after seeing the 0.724 AUC of the four-net
average for an 8 point disadvantage of holding on 505 historical funded
positions. This observation is not new market evidence. Freeze these
comparisons before the rerun. No dashboard, order or account changes.
All individual data, probabilities and weights remain private.

* Use the same B entry at the open, third-close survivors, purged
  expanding years, inputs, training seeds, costs, actual labels,
  timing and maturity. Produce the original relative-risk forecast
  as a reproduction control. Compare (a) continuation minus liquidating
  the same number of shares at the next opening at most -8 percentage
  points of original cost, and (b) absolute loss to entry cost of
  at least 8% on the ordinary B exit. Retrain the identical four
  networks with label (b)'s realized ordinary return. Never interpret
  the conditional tail output as the probability of the other event.
* Main diagnostic is the difference in ordinary pooled AUC between the
  four-net average and logistic regression using just current gain,
  distance to original stop, entry ATR, and planned stop. Use the B
  account in 2022+ and also the full sample with repeated offers.
  Include standalone distance, gain and ATR scores and regressions on
  the 22 price inputs and all numeric inputs. Compare annual training
  prevalence, calibration, log loss, Brier, same-date pairs,
  conditional effectiveness, and cross-predict the other event.
  For AUC comparisons resample paired trading days in circular
  blocks, keeping multiplicities and half ties. Report uncertainty
  for the main comparison. Split by current profit and loss,
  and regular historical periods. Results are post hoc.
* Apply the primary relative risk threshold of 15%, and separately
  the absolute risk threshold of 30%, once per third-close survivor.
  Execute at the first feasible next opening with the ordinary
  activation and cash constraints. Include price-only comparators.
  Use 20% for both as a sensitivity check and combine the primary
  thresholds with a negative forecast for holding versus selling.
  Preserve the existing stop. Treat a missed conditional forecast
  under harsher costs as an unchanged holding. Report portfolio
  results and the change in the same positions before replacement.
  A higher AUC or lower negative-event incidence alone cannot meet
  the adoption criteria of the original entry study.
