# Korean swing research: calendar scale and cup geometry

Manual research only. Price and reference snapshots, daily B queues, execution
engine and estimates of dated taxes are unchanged. No new schedule, trading
permissions, changes to the daily dashboard or persistent models. Only pooled
statistics, split metadata, tests and verification hashes may leave the runner.
The panel is the existing January 2010 to December 14, 2026 archive. Membership
and industry coverage are imperfect. No assumption of independent fresh data:
these historical windows were inspected in earlier research.

## Locked before the first test

1. Primary population is every original 50-session breakout retest in lead.signals.
   Do not first select the stocks which went on to succeed. Reuse the industry
   leadership + quiet volume subset as a small secondary test. Also examine the
   original impulse first-dips, a separate cohort chosen on weekly bars, cup
   breakouts, and the actual B queue. An input resolution is distinct from a
   formation rule or an exit interval. A weekly input does not change the fill
   time or permit waiting a week to stop.
2. Primary target is +8% before an intraday -4% stop in ten trading sessions
   including entry. Signal at close, next open at most +3% above signal, actual
   gaps at the opening price, require 10bp penetration intraday, stop first
   if ambiguous. Two-sided 10bp price concession, 1.5bp commission each side,
   dated sales tax. Losses may exceed stop. Reserve no cash from unfilled
   nominations in the independent per-order mean, set their return to zero.
   Contrast an uncapped ten-day exit retaining that stop, +30% in 20 sessions
   and cost stress as secondary outcomes. Require the appropriate full horizon,
   including for early hits. One comparison period is not added to another.
3. Primary model question: do earlier completed calendar weeks or daily + weekly
   charts improve the calibrated area under the ROC for this same outcome on
   the same opportunities? 40 daily bars vs 40 weekly bars, using only price
   and volume. Combine before thresholding by averaging output forecasts.
   Check early fusion separately. Evaluate Brier loss, within-day AUC, raw
   vs calibrated results, realized fill and order returns. Compare against the
   existing tabular plus 40-day classifier, simple controls and an extended
   daily history. Weekly uses OHLC, total volume divided by trading sessions
   to account for holidays. Default inputs end the preceding Monday-based
   trading week. Test a week to date through the signal close, strictly trailing
   5-session buckets, age-matched daily data, and equal-span daily histories.
   Never use a later weekly close in midweek. True weekly decisions are a
   separate Friday experiment. Do not treat a missed Friday as a known signal.
4. Primary evaluation from 2024 to the archive cutoff. Contrast 2020–2023
   and continuous 2020–cutoff. Train expanding through prior year, purge
   immature labels, first forecasts in 2019. Past out-of-year predictions
   only for monotone calibration and 90th percentile thresholds. The percentile
   is based on all past offers regardless of fill, calibration on matured
   fills. A score >=0.55 is a separate check, never a daily quota. Repeat
   seeds, no hyperparameter selection using realized test performance.
   Main contrasts with daily jointly cover weekly and the daily/weekly blend.
   Contiguous 20- and 60-session paired resampling, influence approximation
   for AUC with calendar date as sampling unit. Check direct AUC resampling
   for primary contrasts. Compare weekly-only and mixed networks with the
   daily network holding architecture, labels and seeds fixed. Distinguish
   outcome predictability from executable trading benefit.
5. Cup & handle is a particular long, rounded base with prior appreciation,
   recovery toward the old rim and an upper-half contraction. Related ideas
   include William O'Neil's cup with handle, Mark Minervini's trend template,
   VCP and pivot concepts. Use separate, explicitly defined rule labels and
   a 2-D convolutional classifier trained on chart pixels. Compare recognition
   of the rule-defined shape and prediction of returns. Only the second can
   support an investment claim. No names, dates, price labels, outcome marks,
   centering on a future breakout or oversampling the winners. Compare against
   non-visual signals. Test position-shuffled or direction-removed pixels and
   controls for depth, volatility, and volume. Detailed rules will be frozen
   before any cup or image labels are inspected.
6. Keep B and the low-volatility eight queue as controls. Use cash ledgers with
   unresolved orders and position conflicts. A reserve seat permits nine
   accumulated B positions and one pullback, no duplication. Compare free
   slots vs reserved slot, concentration, alternate starts and costs before
   interpreting extreme winners. No new promotion on repeated history. For
   the 55% goal keep the prior requirement of >=100 trades and >=40 dates,
   both 20/60 day 95% lower bounds above 55% and above zero EV, replication,
   stress and an independent future evaluation. A target-free exit has no
   barrier hit rate. All reported outcomes are historical simulations.

## Matched history challenge

Before examining the primary prediction scores, also lock a three-seed
temporal CNN on breakout retests. Contrast recent daily, preceding-week
daily with the same age, WTD, trailing five-session OHLC, completed
calendar, and the most recent eight completed weeks. Resolve the horizon
confound by preserving the daily sequence from exactly the same first
through last session of the 40 completed calendar weeks, left padded to
200 positions. Also repeat each encoded weekly bar on each of its own
trading days, for the identical dates and 200-position network. A
40-position control carries the last eight completed weeks right aligned,
with volume normalized within those eight. These controls share training
labels, seeds, splits, input transforms and loss with the 40-day CNN.
A final paired diagnostic uses only a volatility and prior-peak distance
linear reference, and timing by signal weekday. Controlled tests still do
not identify a causal effect of changing the trading frequency.
