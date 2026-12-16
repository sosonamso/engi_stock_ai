# Pullback study, version 1

Manual research only. No live dashboard changes, account calls, scheduled jobs or orders.
The existing owner-only trail study selects these extensions only with the extra
horizon flag. The ordinary choices keep their original meaning. The chart extension
reports development outcomes ending in 2023 only. The price snapshot ends 2026-12-14.

## Decision and test registered before looking at outcomes

* Use eligible, fully observed domestic equities in the original 50-factor panel.
  Signal close T is 2 to 10 sessions after a fresh closing high that exceeded all
  prior 20 closes and advanced at least 20% from their minimum. First close 4–12%
  below the peak, with no intervening close below that band. Ignore repeats and
  skip the next ten sessions per symbol. Never use the future path to define an
  event. Secondary decision waits at most five more sessions for a close above
  the prior daily high, still below the old peak. A recovery or breakdown cancels it.
* Submit at T close for T+1 opening auction up to 103% of close, skip changing
  adjustment factors. Qualifying fills are the denominator. Pooled target is
  the higher of 108% of the entry open and the former closing peak. A win
  requires the target before the 96% intraday stop in ten sessions including
  entry day. Known open precedence, otherwise adverse barrier first. Require
  10 bp penetration at intraday targets. No target by expiry counts as a miss.
  Report actual net-positive outcomes separately. Liquidate at expiry close.
  Apply 10 bp slippage and 1.5 bp fee on each leg plus dated sell tax. Carry
  locked exits, penalize unresolved discontinuities at expiry. Stress harsher
  conditions. Omit incomplete windows regardless of apparent early outcome.
* Use annual expanding training with full label maturity strictly before Jan 1.
  The first forecasts start in 2016. Calibrate solely on earlier, out-of-fold,
  mature scores. Primary evaluation 2024 through snapshot, secondary 2019
  onward. Also freeze at Jan 2024 for an untouched-in-fit calendar check.
  Other studies have seen this history. No claim of live or untouched market data.
* Primary model uses equal contributions from a temporal CNN, LSTM and GRU
  with tabular inputs. Other controls include an intercept, logistic regression,
  MLP, all dips and simple price/volume conditions. Each network fits four
  binary outcomes: joint target, adverse exit, net profit, and peak recovery
  under the same stop. No class reweighting to manufacture high probabilities.
* Primary rule is a past-calibrated target forecast at least 0.55. Abstention
  is allowed. A separate diagnostic takes the highest historical score decile
  using cutoffs fitted to previous forecasts only. Never backfill to reach a
  quota. Also report rank discrimination, calibration and coverage. The 55%
  claim requires at least 100 fills, 40 distinct signal dates, a 20-session
  calendar-block 95% lower bound above 55%, positive cost-adjusted expectancy
  with a positive lower bound, and stability at 60 sessions, with fresh weights
  and higher costs. Do not infer success from accuracy including rejections.
* Compare matched stocks/days, stop lengths and execution assumptions. Replay
  cash accounts using fixed integer quantities submitted at the signal close,
  no replacement of missed orders, max ten names and 10% per name, max 0.5%
  of trailing traded value. Retain B and its original exit policy as comparator.
  Additional signals, cutoffs, and regime analyses are diagnostic only.
* A separate B study predicts net losses of 8% or worse among historically
  eligible B Top 10, using only prior matured outcomes. Test a two-name
  exclusion and half-size policy against B and simple highest-ATR controls.
  Lag investor observations a full session and report their shorter scope.
  Never convert a missing observation into observed neutral flow.

## Price models

With horizon selected, market_lstm fits the three-branch ensemble on first dips.
market_gru repeats with new initializations. market_cnn refits from scratch on
the later confirmation sample. These existing manual selectors only route the
study. Every deep ensemble uses all three families and two initializations per
family. Networks use 40 daily bars plus 50 signal-day percentiles, 19 absolute
factors and 34 path and market descriptors. Optimizer and seeds are fixed in
model.py and walk.py. Inference never sees the execution flag. The hard
threshold and the prior raw score decile are independent decisions.

## Severe B losses and strictly lagged supply

The extended flow study applies the same architecture to eligible B Top 10 lists
from 2016. Joint training estimates a net loss of at least 8%, a stop breach at
a close during the first three sessions, a nonpositive return, and a low at least
6% below entry within five sessions. Fit through the preceding calendar year with
20-session purging. Score from 2019. Keep the original B order. Exclude the
two highest risks or halve the initial cap for those two. Compare the identical
treatment of ATR and a separate absolute risk rule (20%). Use the original B
exits. The out-of-sample B price score and the pullback hit probability also
receive a small, ridge-regularized correction from 20 strictly lagged investor
features. Compare with intercept-only corrections on identical dated samples.
Use 2023 onward for the correction training, 2024 onward for its evaluation.
Missing history keeps the original price probability in both arms.

## Secondary diagnosis

The stages extension reports same-fill counterfactuals, subsequent highs strictly
after a stop, and fixed auction price ceilings. Its structural stop starts at
the trailing three-session low less 0.30 ATR and restricts the distance from
the actual opening price to 2–6%. It never removes a fill in hindsight.
Post-stop lows and later recoveries can both occur on the same path. Patterns,
regimes and alternative exits are exploratory and cannot replace the primary
objective. The development and comparison windows here each require full
maturity by their end, even for an early exit.

## Post-run checks

The extended calibration study replays the primary forecasts to assess whether
calendar clusters, initializations, barrier proximity, or one exceptional loss
drive apparent differences. A gap of at most 20 sessions links nearby panic
signals into one episode. The easier recovery test includes a separate
precommitted auction ceiling leaving at least 3% to the former peak.
These checks are conditioned on earlier findings and are exploratory.

## B risk controls

The check extension holds the nominated B stocks fixed. Compare losses of
at least 8% under the original exits, a fixed 7% closing stop, and the lowest
price in the first five sessions without any trading exits. In account replay
compare the original ten, the eight lowest ATR names, a half cap for the two
excluded, and a 0.5% nominal risk budget against a flat cap of equal average size.
The fixed-stop portfolio retains its original B rankings. Random controls
preserve B order and keep eight names per day. Selection is exploratory.

## Patience and retiming

The gate extension is an exploratory follow-up. The original peak must remain
intact, with no closing low below 88% of that peak. Refit each ensemble at its
new decision time. Compare waiting three more sessions, the first up candle
after a local low with a higher low and a higher close, and a three-session
range within 1.8 original ATRs with volume at most 60% of the five-session
average ending at the peak. Search for the two chart conditions on sessions
2–8 after the initial dip. Trade at the next opening auction after confirmation.

## Reusing an exact research checkpoint

The CLI in checkpoint.py accepts a locally authorized swing-lab panel and
the frozen numerical runtime. Its model contains only network tensors, the
feature normalizer, four calibrators, historical score cutoffs and a training
cutoff. It verifies the full SHA-256 digest before inference. A different
numerical environment can fail this check. Do not suppress the mismatch.
The private output file must be new, and should live outside this repository.

    python -m swing_lab.pullback.checkpoint --panel "$PANEL" --out "$MODEL" fit
    python -m swing_lab.pullback.checkpoint --panel "$PANEL" --out "$RESULT" score --weights "$MODEL" --day 20261214

Only 2026 observations after the training cutoff are accepted. Scoring uses
the requested date's prefix, even on a longer panel. It outputs anonymous
panel indices and four separately estimated conditional probabilities.
Only the first is the joint objective. The heads are not exclusive classes.
A high past rank does not authorize a trade. Empty lists are valid. There is
no broker call, daily refresh, dashboard update or automatic order.

The optional pullback_checkpoint choice of the existing owner-only manual
trail study requires horizon enabled. It fits in the uncredentialed numeric
step, verifies its identity, and checks inference from several date prefixes.
The separate archive step accepts only the exact model digest. It requires a
pre-existing private draft, verifies authenticated encrypted readback and
refuses replacement. It writes no trades, observations or stock-level outputs.

    python -m swing_lab.pullback.checkpoint --panel "$PANEL" --out "$RESULT" score --private --day 20261214

This last command is for an owner-authorized environment with access to the
private archive. Never place credentials in the command line or a result file.

## Order timing, exploratory sensitivity only

The duel extension uses next-session-only orders. A limit 2% below the
decision close can fill at a better opening print or on intraday penetration.
Skip openings above 128% of the decision close to exclude potential price locks.
A buy trigger 0.1% above the previous high must be at or below 105% of the
decision close. A gap above the ceiling cancels the trigger order. The two
models train separately conditional on fills. For limit fills after the open,
credit only a close that proves a subsequent target crossing. For late buy
triggers assume the daily low followed the purchase. Report favorable ordering
bounds to identify unresolvable ambiguity. These are label tests, not account
replays or assertions about order availability at a particular broker.

## Net payoff and dedicated short stops

The market_mlp extension is exploratory. Compare direct expected net payoff,
a 1.5 times loss penalty, profit probability and a linear ridge control. The
net models use the same inputs and six initializations as the original model,
but learn gain probability, conditional gain/loss amounts and tail risk from
net trades. Evaluate the previous score decile and two absolute calibrated
payoff cutoffs (positive and at least 50 bp). The calibration uses earlier
forecasts only with a slope shrunk toward zero. Refit the joint target with
a 3% stop, keeping the former peak and either 8% or 6% as the profit hurdle.
Also test the 3% stop with a dedicated net-payoff model. Match cash and stress
cost protocols. No revision to the primary hypothesis follows.

## Matched controls and rolling restarts

The transfer extension resamples the same number of nominations on the same
signal dates from the original opportunity sets, before looking at fills.
It computes 160 diagnostic cash paths per window. Compare to the original
AI account and to new accounts starting each month for 12 and 24 complete
months through November 2026. The windows overlap. Also prohibit new purchases
whose full observation horizon would extend past the last available session.
These are sensitivity checks on the same market history.

## Secondary bid audit

The retest extension checks whether the 2% limit result survives a second
initialization, a fixed cash budget, adverse intraday sequencing, skipped
fills, size caps and higher costs. All order variants use the decision-time
scores of the same limit-specific model, including the opening comparator.
Each proposed order without a fill earns zero in the equal-nominal comparison.
The cash book freezes quantity and slot at the prior close. This analysis was
motivated by the first order comparison. It is not an independent test.

## Information content and the other direction

The extended choice study is exploratory. Fix the architecture, training
dates, random numbers and input sizes. Retrain on the original first dips
using the full inputs, chart alone (seven channels, no market breadth), 50
cross-sectional factors alone, those 50 plus chart, and the 103 numerical
features alone. Missing channels are zeroed before fitting. Never select
an architecture by these outcomes. Contrast target and adverse exit forecasts
using pooled AUC, Brier error and AUC averaged equally across days with both
classes. Report full minus reduced. For each metric and head use paired
calendar blocks of 20 and 60 sessions and simultaneous intervals over the
four reductions. Pooled AUC uses an influence-function approximation.
Also inspect the bottom and top historical risk deciles, overlap of low risk
and high target score, a 75% adverse warning, and the first two with new
initializations. These rank rules are not a replacement for the original
55% target and are not live trading signals. No model persistence.
