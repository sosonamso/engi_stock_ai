# Separating a missing score from a market recovery

This is an exploratory extension of the point-history checks. We have
already observed 134 opening fills for 160 possible orders spread across
only 13 dates, with strong fixed five-day and ten-day results and a
large market-wide rebound. The effective number of events is small.
Do not promote these results to a trading rule.

- A stock has to be score-eligible on both T-1 and T. "Blank" means
  >=90 on T-1 and no score on T. No future blank can change a T-1
  order. Compare against three nearby stocks of the same day,
  excluding old and current 90+ names. First try to match board,
  ATR and liquidity quintiles and then recent returns. Restrict
  the comparison group separately to stocks with a missing point
  on T. Calendar-weighted, submission-weighted, leave-one-out, and
  ex-largest-date and ex-largest-two-date outcomes all include misses.
  Equal-size ties in counts exclude the earlier date first. A separate
  check excludes new entries for the known week, 23 to 30 November.
- Compare definitions which do not require a missing score after a high.
  Check the prior defined recovery zone, B re-activation, or any
  increase in MA20 breadth. Repeat with a continuous 2016 archive and
  three-year rolling reference. Any ranking is by prior 20-session
  close-times-volume average. For the account control find unique
  nearest peers within each day's initial match pool in that same
  order; skip unmatched pairs on both sides.
- Re-run the 100 million won account. No special orders on a day with
  R2 candidates. Otherwise the special orders go before B, up to two
  concurrent and two attempted each day, 5% each. B uses remaining
  slots within the same prior cash and 10-seat limits, and may buy the
  original top names if the special rules do not apply. A funded
  special order replaces any simultaneous B order in the same stock.
  Normal and higher-cost exits at the fifth or tenth close.
- Include joint paired sensitivity intervals by horizon, period and
  metric. When there are only two large dates, the resulting intervals
  remain descriptive and cannot establish repeatability. No issuer
  numbers, dates of individual positions or portfolio credentials.
