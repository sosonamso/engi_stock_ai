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

## Image and formation definitions set before the first scan for shapes

* On a decision date, use the latest highest high in the last 25 sessions
  as the right rim (five weekly bars for the weekly definition). Require
  5–24 subsequent sessions in a handle or 1–4 weeks. Left rim is the most
  recent maximum 30–120 sessions before the right rim (6–24 weeks), with no
  intervening overrun above the higher rim by >3%. Left rim at least 20%
  above the prior 60-close low (12 weeks). Right rim within 5% of the left.
  Depth 12–35% measured from the left, trough in the middle 60% of elapsed
  time, at least 15% of inner closes in the lower 30% of the depth. Low of
  the handle in the upper half, drawdown 2–12%, final close at least 94%
  of right rim. Test a less restrictive geometry and a distinct pointed
  bottom comparison. No optimized tolerances.
* Quiet handle means mean per-session volume since the right rim <=80%
  of that in the last 50 sessions ending at that rim (10 weekly bars).
  Inspect the existing daily trend template and the peer-only industry
  condition on the actual decision date. Strong breakout means closing
  above the right rim on >=1.5x prior 20-session volume, or average
  per-day volume on Friday versus the prior four completed weeks.
  Weekly screens use Fridays only. Observed sessions build the candles.
  Setup decisions use through today. A closing breakout tests the shape
  through yesterday (weekly through last completed week) and decides
  after the confirming close. All ordinary purchases still use the next
  session's auction. Ready patterns do not require a future breakout.
  Separate first events with a 10-session per-symbol cooldown. The
  breakout evaluation deduplicates all breakout candidates prior to
  applying the shape, to retain honest whole-population comparators.
* First compare all completed shape outcomes to broad handle-like
  conditions and bar-level breakouts, with same-day matching among
  non-shapes on observable trend, return, liquidity and volatility.
  Secondary controls include upper-half, roundness, volume and prior rise.
  Compare dates where matching is possible and report support. A full
  periodic shape scan is separate from the matched daily retest task.
* Supervise recognition of the DAILY mechanical label on an unbiased
  Friday snapshot of plausible handles, including failures to break out.
  Keep every eligible evaluation row from the predefined sampling frame.
  Compare full-history grayscale/directional OHLCV raster with randomized
  time columns and reduced-history controls, using class-balanced training
  only within the historical window. Real inputs use no axes, tickers,
  marks, dates or post-signal data. This label is a proxy, not a visual
  annotation by a human. Evaluate PR, ROC and recognition yield, and test
  the return on its independently selected scores separately.
* Direct economic classifiers use 2-D convolutions on image pixels and
  the same four trading outcomes as temporal inputs. Compare 40 daily,
  40 weekly, their equal blend, a longer daily view, and controls that
  preserve observations but destroy order. Price range is normalized
  within the past chart only. Test transfer to the prior small peer
  cohort, true Friday setups and breakouts without choosing the best
  exit on each. Repeated chart tests are exploratory.

## Pixel comparison frozen before training on prices

Each 40 by 40 input uses a 32-pixel high log-price region and 8 rows
of relative volume. Time runs left to right, one candle per column, with
a thin wick intensity and brighter real body. The second plane signs both
body and volume by candle direction. No external model or pretrained data.
Two learned 4x4 convolutions (8 then 12 channels), a 32-unit hidden layer
and four logits. Seed-averaged economic probabilities, 2019–2026 expanding
fits. Compare a fixed independent per-chart column permutation fitted
from scratch. It retains the entire unordered price/volume column set.
Compare to the same daily/weekly numeric sequence model on the same sample,
including the same mixed forecasts. No price series, raster or model file
is exported. Numerical gradient and prefix invariance tested separately.

## Frozen recognition task on Friday closes

The sampling frame is all feasible daily handles present on an actually
traded Friday. No future breakout condition. Each evaluated observation
gets exactly one prediction. A separate, deduplicated first opportunity
per symbol over ten sessions is used to compare trading performance.
Train at the beginning of 2019, 2021 and 2024 (respective historical blocks
2019–20, 2021–23, 2024–cutoff). Use data available through the preceding
year only. Do not train on any evaluation block during the block itself.
Use the same rule-defined labels for clean and shuffled histories. Upweight
positives only in training (up to a quarter of 20,000 training examples), fit
monotone calibration and score cutoff on the complete unbalanced preceding
out-of-year predictions. The first block is for calibration only. Two seeds.
Main image is 208 sessions so the whole left approach can be seen. Compare
208 matching columns scrambled, 40 sessions, 40 calendar weeks including
the just completed Friday, a numerical CNN, and a price-risk linear
control. Primary metric is held-out average precision vs prevalence for
the strict label. Check detection of rounded vs pointed bottoms among
feasible comparators, confusion counts, calibration, change in the liveable
historical upper decile and differences in actual net returns. No expensive
or unmeasurable hand labeling, no inference on future winners.

## Weekly decision cohort

To avoid conditioning every comparison on a daily price pattern, test
Friday weekly closes directly. The highest weekly close in the last five
weeks must be one to four weeks old, above all of the preceding thirteen
closes and at least 20% above their low. Require a 4–12% current retracement
and no weekly close losing >12% from the peak since it formed. Use only
the first Friday per peak with ten trading sessions of cooldown. The 252-day
eligibility and liquidity filters remain common. Friday holidays are skipped
for decisions. Include current Friday in both daily and weekly inputs.
A shrinking-volume, 10>30-week rising-price filter is a secondary comparison.
Keep the same next-open +8/-4, 10-session economic target to isolate the
predictor frequency. Also fit a separate +12/-5, 20-session outcome and
compare selected +30% moves. All exits are evaluated on daily bars.

## Conditional pivot entry and slower exits

Freeze comparisons after first descriptive open-to-open shape estimates.
At each identical ready nomination compare next open with a buy stop at
1.001 times the right rim, valid for five trading sessions. Maximum fill
is the lesser of 1.015 times the trigger and +5% from the signal close.
Do not require the breakout day's eventual volume. Cancel on incompatible
adjustment, excessive open, blocked price, close below 94% of pivot before
entry or expiry. At a late fill the entire low can stop the trade on that
day. Show the opposite ordering as a diagnostic, never as a base case.
Net of costs and dated tax, unfilled orders contribute zero. Restrict
both alternatives to the same available max holding plus waiting horizon.
Primary +8/-4 for 10 trading days. Secondary +15/-7 over 20 and 40 trading
days, a structural stop behind the handle (2–6%, two times risk), failure
under the pivot and time-only exit with stop. Also measure gross gap/cost
fragility and a delayed five-day trigger's actual fills. Use paired
calendar draws for changes in per-order returns. Do not compare the ROI
of only successful breakouts against all candidate signals.

## Trading prediction directly on cup candidates

As separate tasks, freeze models at 2019, 2021 and 2024, predict the next
two, three and remaining years from the preceding history only. Recent
selection still uses a strictly past expanding calendar-year calibration
and 90th percentile. Train on historical eligible fills; if >20,000 take
one common uniform sample without replacement per fitting period, never
balance by outcome. Use all out-of-period outcomes. Frame 1 uses all
daily handle-like candidates. Frame 2 uses all new daily closes above
the preceding 25-session high. Same broad candidate deduplication as the
mechanical pattern scan. Do not require any later breakout for frame 1.
Separate the subset meeting the strict mechanical geometry. Primary
projection +8/-4 over ten sessions, daily 208-column 2-D CNN vs permuted
chart columns, 40 sessions vs 40 calendar weeks through current close,
long daily and weekly equal weight combination, 208-step temporal CNN,
static risk and geometry-only controls and a model combining context
and raster. All fits from scratch. Direct prediction does not train
against the strict shape label. Reject any implication that one can
profit solely by recovering a pattern which is easier to recognize.

## B queue holdout exercise

Keep B's 2016-onward real historical queues, liquidity and trading-day
eligibility fixed. Do not use the +8/-4 pullback label as B's label.
Simulate a one-share counterfactual on each B row under the strict execution
settings, 5% opening cap, original +15% target, 2 ATR (4–12%) closing stop,
sale at next opening, max 20 trading days. Treat a still locked/incompatible
fill as unavailable for learning. Predict profit, >=8% loss, +15% exit
and >=5% loss; no future outcome may suppress a decision. The main test
excludes the two largest estimated 8% loss risks and preserves B ordering.
The two references are the original ten and omission of the two highest
ATRs. The comparison of daily price-volume sequences, completed weeks,
their blend, daily and weekly 2-D charts, and a tabular reference uses
identical historical data and the same available dates. Check secondary
profit rerankings and calibrated absolute losses. If the common long chart
is incomplete for any of the ten, use the low-ATR eight unchanged for a
risk trim and original order for a full queue. Report fallback dates.
Reconcile each label with the actual account on comparable closed lots.
Keep 10 slots and 10% nominal caps, separate 100M KRW cash ledgers, old
stop and sale convention, and the strict 0.5% historical turnover limit.
Stress a more expensive fill model and a one-session delay. Compare daily
account log returns on the same 20/60-session blocks, covering all primary
queue comparisons jointly. Secondary observations include entry-cohort
losses and fresh period starts. Any learned score is research-only.
Daily B ordering uses the raw forecast to avoid arbitrary ties when a
past-only calibration has zero slope. Report statistical scoring on
calibrated probabilities. A loss is the final net loss on one filled
trade, independent of whether it touched an intraday threshold.

## Does a weekly channel improve the existing retest model?

Freeze the previous model, same reference seeds and late fixed +8/-4
training outcomes. Tabular controls, weekly replacing 40 daily sequence
positions, aligned earlier weekly and daily channels, weekly through this
close, and a 50/50 combination of the old raw probability with a pure
weekly sequence or image. Calendar-year expanding predictions. Fixed
past-only selection cutoff across the broad population. Evaluate
transfer to progressively wider eligibility groups (launch trend, volume
expansion, quiet retest, peer strength), without fitting the tiny core or
changing its score cutoff. Core account uses nine simultaneous B or low ATR
positions plus one slot, comparison with leaving it empty, ten unrestricted,
and using a free seat after B only. Always rank simultaneous core orders
by the old breakout-day trend rank. Compare time exit with -4% stop,
fixed +8/-4 counterpart, higher friction, re-simulation removing main winners
and paired calendar intervals. Primary comparison here is incremental to
the old hybrid classifier and to low ATR, not to doing nothing.

## Post-recognition diagnosis of a shortcut

The broad Friday classifier was able to identify the rule label, while its
U-vs-pointed discrimination was poor. This is exploratory follow-up after
inspecting those results. Next use daily candidates meeting every requirement
other than bottom dwell time, i.e. strict OR pointed with the trough in the
middle. Select the first per symbol with a 10-session cooldown. Predict
whether the percentage of interior closes in the lower 30% of the base is
at least 15%. No human drawing is treated as a verified label. Use THREE
predefined training periods, all fitting observations with a 208-session
gap to each evaluation period. The feature windows across that boundary
must be disjoint. Compare 208 daily sessions, 40 calendar weeks as of today,
and the period between the two known rims only, resampled into 64 columns.
Do not use the trough date or dwell fraction for cropping. Randomly permute
those 64 columns, remove volume, or retain only volume. A column shuffle can
preserve a time-at-price statistic, so discrimination after this shuffle
isn't evidence of learning the ordered path. Test a tabular model excluding
bottom dwell time and its rule derivatives. Independent descriptive
control: learn only idealized simulated noisy U/V paths and test transfer
to real candidates. No trade selection based on future prices. Compare
the measured rule itself with the opposite side, and the upper score half
with lower (threshold from earlier held-out scores), under the same policy.
These are explanatory experiments, not an investment signal.

## Distinguish a pattern from the slower payout policy

Exploratory after the 58 recent daily setup fills using +15/-7 and 20
sessions. No data here are new. Compare all eight combinations of 10/20
sessions, +8/+15% targets and -4/-7% stops. Apply identical price triggers
to each, including the five-session waiting window. Hold the decision
and last eligible date fixed between cells. Assess gain, loss, volatility,
and each coordinate's marginal change with joint calendar intervals. No
optimization of the eight cells. Stress 20bp each way and use sell-stop
friction. Check the old B market gate as a diagnostic, plus independent
evaluation by subperiod. For the two predesignated payout policies, compare
each daily strict ready nomination to three nearest non-strict handle-like
candidates observable that same day by price dynamics, ATR, liquidity,
RS, handle depth and distance to pivot. Match order feasibility (known
price ceiling) before any fill is observed; include unfilled offers as
zeros. Report support. Do not assume conditional independence or matched
future trade dates. Compare same-day average, and high-quality overlap
subset by observed distance. Also replay full cash ledgers giving B or the
low ATR reference first access to capital, then using free slots on strict
pivot orders, with waiting cash actually reserved. Original reference and
retest policies remain unchanged.

## Jointly learned daily/weekly interaction

Averaging independently trained networks or concatenating two sequences
at offset j does not specifically learn an interaction between the latest
daily handle and its weekly background. On the original retest sample
test a joint network with separate daily and previous-week encoders, 16
bounded features per encoder, their pairwise products and a nonlinear
head trained end to end on the original outcomes. Test both 1-D temporal
CNNs and 2-D pixel CNNs. Matched controls have two daily branches or two
weekly branches with separate weights and identical trainable dimensions,
to avoid attributing model capacity to the second time scale. Also test
the joint encoders with the existing point-in-time tabular features. Use
the same annual training window, seeds and predeclared thresholds. No
aligning by a future weekly close. Exploratory after the simple baselines.

## Attribution of B loss selection

After inspection of the B ledger, address the gap between pooled loss AUC
and investable outcomes. Refit original daily, weekly and tabular forecasts
with identical seeds, retain the out-of-year ranks, compare to ATR and
to each other on the same date, restrict to similar ATR within 0.5
percentage points, and split by actual B entries. Compute a new past-only
ridge logistic combination of the ATR input, rank, and out-of-year
forecasts to test residual loss information. Freeze a comparison with the
same prior fitting conventions using only ATR and rank. Retain the
chronological 20-day maturity embargo. Disaggregate final ledger changes
into removed, added and resized common positions. Compare the hard
eight-name restriction with halving rather than blocking the hottest two
positions. Examine repeated 12-month starts with complete calendar years
and extra costs. Interpret the extent to which prediction on all
opportunities represents the smaller set of executed orders. Do not pick
a threshold, stop or execution rule from these comparisons.

## Conditional neural forecast at a buy stop

Because the entry condition and holding interval both change, a classifier
trained for the next morning's +8/-4 is not a direct test of the newly
observed slower policy. Refit on the same broad daily handle-like signals,
before a breakout is known, on historically filled trigger orders only.
Use a 24-session label embargo (5 waiting + 20 held − 1), +15/-7, dated
fees. Fixed heads: target reached, net loss >=6%, positive net profit and
a soft target 0.5 + clip(realized return,−0.30,0.30)/0.60. The fourth
estimates a bounded conditional expectation by fractional log loss.
Net evaluation uses the original unclipped returns. Compare mechanistic
geometry, tabular linear context, daily and weekly paths, long daily
and weekly images, equal mixtures, and a conditional context model. No
future filling status or breakout day closing volume as a feature.
Apply historical 90th-percentile thresholds before observing any fills,
using the distribution of all historical opportunities and frozen block
fits (2019/21/24). Evaluate breadth, actual fills and unfilled orders
separately; no re-use of a hand-selected subset as a validation target.
Same chronological daily core, higher friction and comparison with the
strict rule. Treat all models as exploratory follow-up, including the
soft-return forecast and applying it to a more realistic cash account.

## Selection-free trend challenge on the common panel

A pullback-only test could miss a low-frequency effect. As a new exploratory
design, use all investible 252-session histories at the last calendar Friday
of each month, skipping holidays without moving the decision to a convenient
earlier close. No B rank, pullback, cup, breakout, sector or trend screen.
Reference: Jiang, Kelly and Xiu (2023), DOI 10.1111/jofi.13268. This is
an original Korean test with different trading labels and inputs.
Predict next-open to day-20 relative return above the same date's median
filled stock, plus 5 and 60 session labels and positive net return at day
20. No stops. Prior-day cap +5%, two 10bp concessions, commissions, sale
tax, incompatible opening adjustment is no fill, a discontinuity after
entry incurs the older 30% write-down and a full-loss challenge. Locked
expiry is marked conservatively the same way. Maturity 60 trading days for
fitting ALL heads. Train only earlier mature observations, at Jan 2019,
2021 and 2024. Uniform historical sample capped at 30,000; no filtering of
out-of-year scores. 40 daily / 40 complete weeks ending Friday, 1-D and
2-D models, equal mixture, dual-encoder and tabular reference. Controls
for 63-day return and low ATR. Primary statistic: average of same-date
rank correlations between the forecast and realized 20-session net return.
Examine same-date AUC, top ten, top decile versus the full equal-weight
universe and adverse costs. Nonfills are zero on nominal return comparisons.
3- and 6-observation circular blocks, simultaneous paired score changes,
equal weighting per decision date. These are independent nominations,
not continuous portfolio returns. This newly specified comparison reuses
the historical periods in all the earlier labs.

## Shape recognition combined with realistic entry, and definition sensitivity

Reproduce the frozen Friday pattern detectors exactly, including the original
training split and model digests. Transfer each shape score without fitting a
return model to the five-session pivot buy stop, +15/-7 over 20 sessions,
and compare with the mechanical Friday label, same nonshape opportunities,
union and intersection with the weekly score. Score all nominations before
fill. Also reproduce the original 10-session next-open test as a check.
Compare available cash in a stand-alone ledger and after low-ATR B.

External definition check: StockCharts ChartSchool, "Cup With Handle"
https://chartschool.stockcharts.com/table-of-contents/chart-analysis/chart-patterns/cup-with-handle
(accessed Dec 16 2026), attributes it to William O'Neil. Test a shallower
handle (no deeper than 1/3 of the cup recovery), handle duration at most
20 sessions and base depth relative to the preceding rally (up to half
and up to a third). Compare dry volume, old Minervini-inspired moving
average/trend condition and trade following a *known* high-volume closing
breakout. Add yield from the first valid setup per symbol as a sensitivity
to the broad cooldown. Both fixed swing exits and the slower rule. Same
recent/earlier snapshots, no claims about a precise human chart annotation
or a mechanical reproduction of any investor's method.

## Hold out both companies and entire price windows

Recognition is sufficiently strong to challenge with a harder question.
The broad Friday sample contains repeated names and price windows. Freeze
one model family before testing: 40 weekly bars, plus price-only,
volume-only and per-example permuted-column controls. Split identifiers
by three deterministic integer residues used *only* for holding out
symbols; every prediction must exclude that symbol's whole price history
from network fitting. Embargo 208 trading sessions, longer than the longest
feature and label window, before each block. Three blocks as in recognition.
Each held-out symbol is predicted once per eligible Friday with each
model. No date, identifier, earlier predictions or future trades used as
features. Fit post-processing only on earlier out-of-period predictions
from the other two symbol groups with the same embargo. Compare PR, AUC,
operating counts and most importantly paired precision-curve uncertainty.
Cluster by 60 trading sessions and, separately, resample entire issuers.
Also check class discrimination by week under a single observation per
symbol with a 10-session cooldown and compare U vs pointed shapes directly.
This is a historical leakage/shortcut diagnostic, not untouched future data.

## Transfer test after observing a surprising month-end concentration

On the last-Friday market test, there was a positive broad daily+weekly
rank-IC gain versus daily, approximately matching the low-volatility
control. In contrast, daily images had weaker global ranking but striking
top-ten returns in the recent window. These observations were already
seen. Challenge both on EVERY OTHER traded Friday without changing the
source fits or their seed pairs. Group by last vs non-last Friday and by
week of month as predeclared sensitivities. Include low ATR and past
63-session momentum, top 10, top decile, issuer-level dependence, issuer
concentration, cross-sectional residual ranks after known volatility,
past momentum, liquidity and breadth-related exposures. Check actual
portfolio returns net of all old costs on 100M KRW with position limits
and no same-day capital reuse, the exact source opening cap, and a
strict per-order liquidity ceiling. Main policy: hold up to 20 sessions,
no early stop or profit taking, sell at close unless locked, and trim
no more than 10% per stock. Last Friday: offer the top ten. Non-month-end
Fridays and all Fridays: offer at most three per week from each top ten
to stagger exposure, with no substitutions after a miss. Compare the
B ranking under the same calendar, plus the continuous original B
ledger only as context. Check a conservative cost mode, a one-session
delay and the original B exit. Do not call monthly overlapping forward
returns an account. All six-month/26-week intervals and weekly-date
transfers are sensitivity checks on reused market history. The dates
are not independent time holdouts.

For the image result, repeat with independent fixed initializations,
training and test with columns independently scrambled, no volume, no
price and different random seeds. Predefine top 5, 10, 20, 50 and
decile baskets, separate disjoint 11–20 and 21–50 ranks, and sensitivity
to concentration. Repeat after neutralizing known risk exposures.
Check whether the shape information adds to a simple usable filter.
No vendor images or non-aggregated data leave the runner.

Negative controls for the last calendar Friday image result: preserve
same-date training label counts while scrambling the association between
issuers and labels. Shuffle no test responses. Report risk-neutral
residual, same-date universe return, 20-session net premium, top names'
share of all nominations, and removal of the best five excess-return
contributors by issuer. Diagnose support across ranks without counting
different top-K choices as independent confirmations. Report issuer and
calendar uncertainty separately and include the original two seeds, four
additional seeds, and a fixed six-seed mean. No additional decision
timing or holding interval is selected as part of this test.

## Final transport check for the month-end signal

The daily-pixel basket did well recently but results varied across initial
seeds and historical intervals. Keep the two original fits, four repeats,
fixed six-seed mean, volume-only model and the two numerical resolutions
exactly as in the earlier last-Friday study. Do not fit to any additional
days or optimize entries or exits. Transfer the scores to all eligible
Fridays and to ordinary daily B shortlists. Only on non-Fridays the weekly
input is the trading week through the signal close. Assert identical fits
and unfiltered last-Friday baskets against previously recorded results.

1. For each top-ten invitation find three nearest neighbours outside the
   top ten on that same close, with replacement between invitations. Match
   seven cross-sectional percentile features from the neutralization test
   (including ATR, liquidity, trailing returns and moving average distances).
   Keep failed fills, discontinuities and locked outcomes. Report calendar
   intervals, match quality, ordinary and stressed excess, rate of breaks,
   market gate splits and an outlier diagnostic clipping both sides at
   30 percent. This diagnostic is descriptive, not randomized inference.
2. Repeat the 100M-won 20-day ledger with and without B's market gate and
   exactly the existing Friday slot limits. Pair on the same daily returns
   and compare against B under that *same* calendar. Keep the all-day
   production-style B simulation as a separate comparison.
3. Apply the scores from the market sample directly to the daily B Top 10.
   Either remove the bottom two while preserving the B priority of the
   remaining eight, or reorder just the pre-existing low-ATR eight. Preserve
   market timing, fallback for missing inputs, exits, and opportunity costs.
   Report both controls even if image transfer fails. Reused data, no
   migration to the actual dashboard and no claim of forward validation.

## Would the pivot still work for a person checking once a day?

Recent strict daily cups, after a five-session buy stop, yielded 58 fills.
55 needed an intraday cross. This motivated a separate, retrospective check
on EXACTLY the same signals, including missed orders in the denominator.
Keep a common 25-session maturity for all arms. Do not choose a parameter
from this test to deploy. Only pooled outputs. Fix the slower +15/-7 for
20 sessions, no reclamation requirement. Also scale notional by 4/7 to
compare planned stop risk with the earlier +8/-4 ten-session trade.

* First compare the original stop order and ordinary next-open purchase,
  then trigger prices 0.5% and 1% higher without improving the cap or
  assuming a favorable earlier fill. Check the stricter cost case.
* Keep the original crossing and cancel conditions. At the end of its
  first valid trigger day, consider buying at the NEXT open, within
  3% of that close. Compare unconditional next open, only after a close
  over the trigger, and after both a qualifying close and daily volume
  >=1.5 times the 20-session mean ending the day before the crossing.
  Retain a variant with the initial order's price cap and the stressed
  close-confirmation case. These are follow-up rules conditional on the
  first eligible cross. None may use a high before actual entry to realize
  a profit. Execution, cancellations and outcome windows use only the
  data known at the relevant step.
* Assess a pre-specified proxy for price-range contraction before the
  handle decision (three consecutive five-session high/low ranges narrow,
  final <=70% of initial), with and without dry volume. Show its complement.
  Compare against the same three-neighbour controls for each daily cup.
  Keep the older interval and simultaneous tests, report loss concentration
  and the number of contributors. One fixed eligible pool and no choice
  of entry sequence based on any later outcome.

## Audit what survives when a chart panel is blanked

The original lower eight rows encode relative volume by height **and**
close-vs-open sign by a second channel, as explicitly implemented in
pixels.raster. Earlier modes labelled volume isolate that entire panel.
They do not represent unsigned volume. For a sharper diagnostic, retrain
on exactly the same data, architectures, initializations and outcomes.
Split that panel into unsigned volume alone and direction alone (one
fixed-height strip only, with no shape, price level or volume information).
Also try the entire unsigned chart, a close-only chart and a last-five-bar
simple moving average of closes drawn on that same resolution. For a 40-bar
window the earliest one to four observations use expanding means only, no
extra history. Draw an uncoloured line segment from the preceding point
to each new close. Use the same two-channel size and 32-row log range.

Run this audit on the original daily retest images, the full issuer- and
calendar-blocked weekly shape task and the last-Friday daily-pixel market
experiment. Reproduce the original full and signed lower panel to check
hashes. Do not select a new model on these historical tests. The goal is
to tell if simple smoothing, price geometry, magnitude of traded volume,
and direction improve out-of-period discrimination for three separate
endpoints. Multiple contrasts are diagnostics, not independent validation.
