# High score and traded value on B-off days

## Why test this again?

This is a post-selection stress test on the same Korean stocks. The
parent experiment detected a favorable return / drawdown combination
for a value screen, including >60% profitable incremental fills. It is
not fresh evidence. The primary variant from that study remains the
unfiltered 90+ group. No individual records, trading, account queries,
dashboard edits, new scheduled jobs or changes to the frozen study.

## Fixed decision

* Use the deployed B rank and reduced caps, and R2 first. Only when
  B is disabled and R2 leaves orders unused, use a 90+ chart score,
  previous 252 sessions of valid price history through the close, valid
  actual daily traded value for 21 sessions and the median of the most
  recent 20 sessions including the decision close at least 3 billion
  won. Order by that day's traded value, panel order for ties. The
  original R2 opportunities, their daily two-order quota and the
  account's ten holdings are unchanged. Both the order limit and
  unspent cash constrain the integer quantity.
* Next opening with 5% price and cost limit, no-trade on a pinned
  session or factor change. Confirm a close above the five-session
  mean, exit the next open. Hard time exit at ten sessions. Apply the
  full treatment of gaps and data breaks from the R2 study. No
  permission to use the high, low, close or actual volume at entry to
  rank, size or substitute missed orders. No automatic stop on the
  primary arm. A severe loss is possible before the recovery.
* Primary 2022–14 December 2026. 2024 onward, 2026 and annual windows
  are descriptive. Base B + R2 and all high plus R2 are references.
  Never compare the return of added trades with a whole portfolio
  without showing the opportunity cost in the existing positions.

## Robustness and economic attribution

1. Mirror the new order queue independently. Verify amounts and the
   full cash path versus the last comparison. Isolate risk from
   clustering by dates, rolling 20-day gaps, issuers, largest profits
   and losses, 2026 and the late-November interval. Repeat without
   the leading issuer(s), without each 20-day episode of new offers
   (not just realized fills), and omitting all decisions in the known
   market bounce. Change only supplemental orders and rerun the
   account from cash. Count every displaced B and R2 position and
   split the change into direct P&L, size differences, and substitutions.
2. Measure equity after entry until exit by close decision to overnight
   gap, adverse open and break exposure. Compare the fixed recovery
   exit with 1, 2, 5 and 10 sessions; hard 4%, 6% or 8% stop; 5-day
   moving average confirmation followed by the **second** open; profit
   limit and timeout variants. Include MA5 outcome before overnight
   gaps as an unattainable bookkeeping diagnostic, never as a trade.
   Report how many positions are exposed to large declines. Check the
   expected value, hit rate, average gains, average loss and ratio
   with 60-session clustered intervals for the same incremental fills.
3. One variable at a time. Try 80+, 85+, 95+, 90–94, and deleting 94;
   1, 2, 5 and 10 billion actual value, prior 20 excluding T, proxy
   median (regular close times volume), rank by five/twenty-session
   liquidity and by B rank, 1 or 2 orders, 5% per name and 10/15/20%
   event budget caps; separate the two exchanges. Check adverse costs,
   10m, 30m, 100m, 300m and 500m KRW, prior traded-value limits and
   capping only incremental orders. Include a limited chase and a
   delayed opening. Report age, turnover, opportunity costs, losses
   and exposure profile. These sensitivities cannot replace the
   frozen choice made after inspecting the earlier account results.
4. Ask how hard the results were to obtain just by picking other
   similarly liquid candidates on the same days. Recompute the entire
   B + R2 cash account at least 300 times with stable seed. Draw
   non-high peers without replacement and without seeing subsequent
   fills, match the board, trailing volatility and traded value.
   Use a liquidity-only comparison, shuffle the high basket's order
   and the non-high comparison, then test shuffling the entry dates
   within the same available market states. Use reference quantiles,
   not claims of significance from post-selection. Test restarts and
   calendar periods that include no candidate.
5. Older history. The dashboard did not exist then. Using the original
   definitions with only 2016 onward annual B scores, examine high
   cohorts for 2019–21 using prior complete observations only.
   Contrast that exposure with the original 2019 training start for
   2022 onward and rolling three-year references. Sparse scores or
   absence of excess in independent periods should be reported even
   when the in-sample account looks unusually favorable. The 2016
   history uses 2010 data to warm indicators and trains B beginning
   in 2014. No claim that these signals could have been seen then.
6. Evaluate interactions with prior alternatives only after freezing
   the core. Opening, +1% inclusive trigger, opening on liquid B
   candidates and switching on a breadth recovery with a five-day
   expiry pause are the reference routes. Preserve their B sizing.
   Compare risk, 60-day family-adjusted intervals, restart results
   and extra-order capacity at the standard and stressed limits.
   A future paper-only observation is required before changing a
   live strategy. One held-back day cannot establish an advantage.

### Earlier-market comparison detail

At the time of this design the later 2022+ study with annual scores is
known. Keep 2019–2021 as a chronological challenge in the opposite
direction and label it an earlier backtest. Rebuild the same 11 raw
thresholds by 6 regimes. Use 2016 onward for score cohorts, with all
20 sessions matured strictly prior to each new year. There are no
2016-era display scores archived. For a stitched 2019 onward ledger
use the early replica for 2019–21 and the ordinary score starting in
2022. Report a consistently expanded 2016-origin sample too, holding
the 2016–18 reference fixed, yearly rolling three years, quarterly
expansion and omitting the exceptional 2020 signal year. These are
sensitivities and can be empty. Include an alternative that uses the
T-close raw rank in the top ten or the top 5% of that date, regardless
of the displayed points. All still require the same liquidity condition,
R2 priority and B-off status. No full-sample thresholds.

## Additional matched-control and size diagnostics

The single deterministic nearest alternative returned more than the
candidate while random near matches usually did not. That pattern and
the unfavorable tail of individual trades are known before these tests.
Do not promote a new favorite or claim a fresh validation.

* Recreate the same primary offers from the last liquid-placebo study.
  Choose the 1st through 5th closest eligible non-high substitute. Probe
  nearby weights for the trailing five- and twenty-session returns.
  Retain the same exchange, risk and trailing liquidity priority.
  Add an alternative distance using today's known traded value. No
  adjustments by fills, coverage after T or return realized. Show
  diagnostics by period, substitutions, strict pool coverage and
  fallback to the nearest when the pool is too small. Compare replacing
  all high candidates only on signal dates, selecting weak returns
  ignoring the score on these dates and doing so on all B-off dates.
  Keep R2 first throughout. Distinguish prior order of candidates and
  actual funded trades. Use randomized ties only with frozen seeds.
* On the primary signal test caps of 2.5%, 5%, 7.5%, 10% per name,
  10/20/30% total extra budget at reservation, up to 1/2/3 additional
  holdings, one new supplemental order (after existing positions are
  skipped), and a half-percent account budget divided by twice the
  14-session ATR, clipped as in B. Exposure can exceed a limit after
  prices move. The nominal risk limit is not a stop and never caps
  losses. Include a narrower 10 billion won
  liquidity diagnostic using the same tests. Retain 3 billion won as
  primary even if another floor performs better. Preserve B and R2.
* Stress an immediate 10%, 20% or 30% loss in the additional positions
  as valued at each close plus simultaneous adverse quoted lows as a
  diagnostic. For the intraday test keep B and R2 at their regular
  closes and do not assume a recovery sale had exposure to later lows.
  In all such diagnostics use the preceding / same close equity peak,
  never claim to know observed intraday NAV. Record actual aggregate
  weight at the close, evolution of the 20% stress loss, portfolio
  tail, win rate and change vs B + R2 under ordinary and adverse costs.

### Risk portability

The earlier replica now shows larger losses in 2020, including a
drawdown over 30%. Size tests on 2019–2021 and 2019 onward therefore
use the chronological stitched replica above. This includes an
explicit calibration start change in 2022. Also compare an expanding
2016-origin window on the full interval. Include 2020 with its own
cash start, the pre-2026 interval and each annual boundary. Treat all
post-2020 mitigations as exploratory. Do not select the hindsight
best amount cap for use in a brokerage instruction.
