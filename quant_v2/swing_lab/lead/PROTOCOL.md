# Leadership and a quiet retest, version 1

Manual research on the same point-in-time Korean daily panel ending 2026-12-14.
No trading instructions, website writes, scheduling or storage of trained models.
Only aggregate summaries leave the offline experiment. Methods take inspiration
from the trend template, supply absorption and pivot concepts in Mark Minervini,
Trade Like a Stock Market Wizard (2013) and Think & Trade Like a Champion
(2017). Numerical pattern rules here are research choices. There is no claim
of reproducing SEPA, IBD RS ratings or discretionary entries.

## Freeze before measuring

* Existing 20-day impulse first dips and the existing B ten are controls.
  Reproduce the old dip count, hits and net P&L and the original B cash ledger.
  Compare the same first dips before and after a trend filter. Separately
  require leadership and low selling volume on a **retest of the old pivot**.
  The latter is the primary new event. Compare new VCP and alternative
  confirmations as secondary, without choosing a new primary from their results.
* Trend today uses a 50 > 150 > 200 simple moving average stack, rising 200
  over 20 sessions, close above 50, within 25% of the 252-session high,
  at least 30% above the 252-session low, relative strength at least the 70th
  percentile of eligible stocks. Rank 40/20/20/20 weighted 63/126/189/251
  session cumulative returns with average ties on the decision date. Require
  valid and continuous price history. Original strength is checked at breakout.
* A launch is a close above the prior 50 daily highs, >=20% above the lowest
  close of the previous 60 sessions. Freeze the breakout pivot at that earlier
  high. Observe sessions 2 to 15 from launch, never anticipate a future pivot.
  Invalidate at a low below 94% or close below 97% of pivot, or discontinuity.
  Retest on a low no higher than 102% of pivot, close within 99-105%, and close
  at least 3% below the impulse intraday high. Use first touch only. The
  primary requires launch trend and volume >=1.5 times the preceding 20-session
  average, with mean volume of the latest two sessions <=80% of the 50 sessions
  before launch. Confirmation waits for a later close above the prior high
  within five sessions. Never count returns from before a decision.
* Also measure a 65-session two-correction base. Select the latest highest
  high, the deepest subsequent low before the most recent four sessions, then
  a rebound high through two days ago, then a higher low. Require a first decline
  of 8-35%, at least half recovered to within 10% of the first peak, a second
  decline of 1.5-9% at most 70% as deep, and a close no more than 4% below
  the second pivot. Observe declining volume and an optional subsequent
  closing breakout with volume. This is a path-based test, distinct from the
  earlier three fixed ten-session ranges. One decision per symbol and setup,
  skip the next ten sessions within each event family.
* Use the prior definition of success: buy at the next open with a +3% cap.
  Within ten sessions including purchase, the higher of +8% and reclaiming the
  measured peak must come before the -4% stop. Count timeouts as misses. A
  separate fixed +8% control removes variation in target distance. Require
  10 bp penetration at intraday targets. At an ambiguous bar take the stop
  first except when the open resolves order. Include dated sell taxes, fees
  1.5 bp and slippage 10 bp per side. Stress 20 bp, worse stop fills,
  unresolved gaps and delays. Report net wins, not just target frequency.
  Only evaluate full windows at each end date. For portfolios sell or
  conservatively mark open positions at each end date, even on the last day.
* Primary calendar is 2024-01-02 to 2026-12-14, compare 2019-2023 and
  2019-2026 separately. Historical markets were used in earlier research.
  A tradeable 55% claim still requires >=100 fills across >=40 dates, a
  20- and 60-session block lower 95% bound above 55% and above zero on net
  expectancy, and replication under higher costs and alternate seeds.
  Family-adjust the set of named formation comparisons. Report misses and
  insufficient samples. No selection from the evaluation period.
* Retrain the existing six temporal networks with leadership, accumulation
  and volume contraction context. Preserve their four outcomes, past-only
  calibration, annual mature training, new seeds and simple model controls.
  Compare the legacy signal population on identical rows as a primary
  model comparison. Report 55% opportunities independent of rank. A rank
  comparison uses previous out-of-year forecasts, never a quota from today.
* B risk continuation: lock B, removal of the highest two ATR names and
  halving their new size first. Test whether retaining a leader, a five-day
  delay before readmission or an absolute volatility limit changes losses.
  Separate severe realized losses (>=8%) from actual currency losses and
  annualized growth. Compare fill-level changes and entry-day clusters on
  matched calendars, cost stress, equal-size controls and different start
  dates. No new policy will be adopted on this retrospective study.

## B continuation details fixed before new B run

* Keep the original market gate and B order. No promotion of rank 11. Compare
  B, B ranks 1-8, lowest eight ATR among ten, half-size hot pair, excluding
  the hot pair only above 4.5% ATR, allowing an exception for trend-template
  leaders, and blocking the hot pair for five additional trading sessions
  including on days when they are no longer hot. Labels follow original
  ranks, not the other picks' fill status.
* Attribute differences to identical buy signals, missing signals and new
  orders enabled by changed capacity. Count subsequent admissions of skipped
  hot entries. Measure realized per-trade losses, cash absorbed, and exposure
  to a single loss worth >=0.8% of the account before entry. Show 5, 6, 8,
  10 and 12% loss thresholds together. Account errors, gaps, daily carry and
  each liquidation get independent replay checks. Test cost stress, complete
  follow-up, smaller participation and an extra day of delay.
* Synchronously resample 20/60 trading days and compare the strategies
  against B and the low-eight policy. Form simultaneous 95% intervals within
  each family. Separately permute excluded rank pairs across dates in the
  same calendar year. This is a diagnostic placebo, never a trading rule.

## Network details and exploratory specialists

On the original first dips, augment the original 103 values with 51 context
variables. They include two 40-return windows ending 20 and 60 sessions
before the signal, signed volume pressure, directional heavy volume, drawdown,
overhead supply, range contraction, price-vs-long-average structure, launch
distance and strength. Keep the 40x8 tape, the out-of-year thresholds and
the optimizer. Compare the identical structure with the 51 new channels
replaced by zeros, a reproduction of the previous 103-input model, a seed
change and logistic control. The primary neural comparison is the change
in AUC and Brier score on the same eligible original fills. For diagnostics
only, refit the models independently on all pivot retests and all two-pullback
bases. The latter need a different layout to cover longer formations. No
assumption that a dry-up is beneficial, and no trades inferred from a risk
warning. Compare historical top decile and 55% separately. An asset with
multiple candidate dates may trade only once at a time in the ledger.

## Dated peer and investor diagnostics

Industry leadership uses the project's published historical membership files.
Recognize a stock only on both code and company-name match. Require four other
eligible members and exclude the stock itself from peer returns and 20-session
breadth. Define leadership from 20-session mean peer return rank >=70th
percentile with at least half of peers over their own 20-session average.
Collect investor observations with a full trading session of delay. Positive
five-day net buys by both foreign investors and institutions are the joint
condition. No missing measurement counts as a negative. For B, hold the
eligible set fixed, allow exceptions to the high-ATR exclusion, test caps
per industry and reorder the same low-eight queue. Compare against the
unchanged cash controls. Use only pre-existing pinned public statement
snapshots available before the signal day and avoid back-propagating more
recent figures. A limited, descriptive sales-growth and margin comparison
cannot identify the cause of a rally. Public sources are read in a step
with no access to the market data or its credentials. Only numeric context
is indexed alongside the disposable local point-in-time panel.

## Exploratory decision at the pivot

The initial close-based VCP results motivate a separate threshold order.
Do not condition an intraday purchase on that session's final volume or
close. The trigger is 10 bp above the second pivot (for a retest, above
the retest day's high). Authorize at most 1.5% past trigger and 5% above
the signal close. Skip an opening gap above the cap, or a locked single
price. With an open below the trigger require another 10 bp of penetration
and assume the reported low happened AFTER the buy in the primary case.
An alternate order considers only a low forced by the closing price on
an ambiguous entry day. Cancel remaining unfilled instructions after five
sessions or an unfilled close below 94% of the reference pivot. No renewal
after a gap or an adjustment. Reserve quantities, cash and slots for live
orders and allow no replacement in the same auction. On the original
nominations compare net results per completed order including zero returns
on unfilled orders. Require the same 14 available sessions for both
policies. Separate the sample of filled orders from the cash ledger.

Track the original dual objective, fixed +8%, a stop 0.3% below the lowest
of the last five lows clipped to 2-6%, and a target of twice that risk.
Also test next-open exit on closing failure and a separate 30% runner
with a ten-session average trail after +8% over a 40-session maximum.
These success definitions must not substitute for the original 55% test.

## Source extension frozen before historical replication

The first industry comparison suggested a specific combination. Freeze
it verbatim before linking an additional earlier industry classification:
the original quiet retest, industry known from public information by that
signal date, at least four other eligible companies, peer-only mean 20-day
return rank >=70th percentile across mapped firms, and >=50% of those peers
above their own 20-day averages. No additional model, price, market or
fundamental filter. Keep entry, success, stop, tax and costs unchanged.

* The earlier classification is the 2018-02-21 snapshot in
  kh-kim/korea_stock_market_crawler, commit
  c0cd860c0a257ad9e4e1f24bfb2c5d4f495321ab, both listing files verified
  by Git blob digest. Match ticker AND name. Use 2018-03-01 through
  2020-11-30, ending before the first previously used dated listing.
  Hold every other definition fixed. Earlier prices were part of
  previous research. This is a new linkage and a retrospective challenge,
  not independent live data. No backfilling an earlier period with a
  current membership list.
* Report sign, 20- and 60-day calendar-block intervals, peer contrast,
  contribution by year, number of sectors/symbols, removal of the most
  profitable day, month, sector, symbol and trades. Compare 2021-2023 and
  2024 onward separately, then continuous books. Closed windows require
  full maturity. Check last-day valuation separately.
* Stress higher costs, later execution, lower targets without reclaim,
  opening ceilings and short stops as exploratory results only. Include a
  family of related non-selected signals and 95% simultaneous bands. Assess
  a paired industry by contraction interaction, differences by membership,
  and the mean return per order with unfilled orders valued at zero.
* For combined cash accounts reserve the original order budget before fills.
  Show the split of B and retest trades by entry-time market gate. A B-first
  queue is likely to admit few industry signals on B days. Compare priority
  and independent sleeves to expose that selection effect. All results
  remain in research, including those with a positive point estimate.

## Discrimination checks after first specialist results

Separate forecast value from proximity to the dual target. Compare the
retest model to a score equal to minus distance from signal close to
the higher of the peak and 108% of that close. Also give a trainable
control only target distance, ATR and their interactions. Train a
fresh separate model on a uniform +8% target and a further specialist
with the original target plus industry information. Keep identical price
architecture and retrain with alternate seeds. Industry predictors are
available only on their publication dates, with missingness flagged.
A diagnostic payoff model predicts profit probability and conditional
payoffs using the same out-of-year samples. Its rank and estimated
positive-return rule remain distinct from the 55% barrier. All extensions
are exploratory including split-sample results. No model artifacts are
retained.
The paired odds and payoff experiments start generating calibrating scores
in 2019, after the first observed industry year. The price-only comparator
uses the same shorter calibration history. Inspect the later 2021-2023
and 2024-2026 periods. Training still uses every past eligible mature label.
This avoids random weights on unobserved industry inputs in the first year.

## Follow-up sensitivity after the vintage and sector results

Only a few exact-identity industry trades were observed in the 2018-20
challenge. Report yearly code, name and four-other-peer coverage. As a
diagnostic only, repeat with normalized legal suffixes on identical codes.
Do not silently upgrade the exact sample or use a later sector list for
earlier years. Compare to a separate history of ten closest return peers,
using 120 market-demeaned daily log returns through T-20, selected before
measuring T-20 to T momentum. This is a correlation proxy, not an industry
classification. Its 2012-2017 results are only a test of transfer.

On the unchanged exact linkage, vary one criterion at a time: number of
other firms, peer statistic and date, rank cut, breadth cut, impulse volume,
relative volume of the test, and RS at impulse. Assess median and
outlier-resistant returns and a one-day lag in peer performance with signal-day membership. Compute
a joint maximum-statistic interval across the eligible sector/flow
comparisons inspected in the first peer study. Also perturb calendar-cluster
membership under a quarter-stratified permutation null and check date and
ticker concentration. No thresholds are promoted using these outcomes.

### Vintage coverage correction

Review found a 2020 floor in the peer aggregation loop inherited from
the first, shorter listing study. The first replica therefore did not
score 2018 or 2019, even when their listings were attached. Supersede
the first replica and re-run the same protocol from the first valid
listing, with a regression test for scoring 2018-19 and keeping absent
years unknown. The industry study's comparisons start after 2020 and
the separate neural benchmark scores the listing day-by-day directly.
The vintage results remain retrospective.

## Implementation challenge after observing low admission in B-first

* Compare three books on a single 100 million won, ten-position cash
  account. Keep ten B slots, reserve one of the ten and leave it in cash,
  or reserve it for just one industry-qualified quiet retest. Keep all
  remaining cash, 10% NAV per position cap, 0.5% participation and opening
  limits fixed. Price and cash rounding are shared. Place B orders first,
  then at most one new retest order if the retest slot is free. Do not
  reuse unfilled offers, buy a duplicate, sell to make room or fund a buy
  with that day's sale. Sort competing side signals as in the other books.
  Repeat with low-ATR eight. Compare on the same calendar and debit the
  opportunity cost of reserving that seat. Inspect uncertainty and repeat
  with doubled slippage.
* Decompose the fixed candidate returns into overnight gap groups and
  measure opening ceilings 0%, 1% and 3%, conditional next-day bids 1% or
  2% below T close (opening <= +3%, fill at better open or 10 bp through
  and no credit for intraday peaks before a late fill). Report zero on
  skipped orders for matched mean comparisons. Compare a structural stop
  below the actual pivot or three-bar low, clipped to 2-6% from entry.
  Compare target multiples while retaining the original definition as
  primary. None of these extra cases retroactively becomes the primary.
* On the continuing B study, check sensitivity to omission of the best
  calendar month or year of relative outperformance, maintaining all trades
  on the original path. Inspect the 2024 onward industry/flow ordering as
  a secondary comparison only. This is a retrospective sensitivity test.

## Paired follow-up to the exploratory fixed-target result

The simple fixed +8% label produced a promising small intersection between
industry-qualified retests and the prior 90th percentile of scores. This
hypothesis came from inspecting results. Do not rebrand it as an untouched
test. Do not refit on selected winners or choose a different threshold.

* Recreate the exact fixed-label peer ensemble and its alternative seeds.
  Add two untouched random initializations of the same two-per-architecture
  design. Apply each past-only 90th percentile to the original core as it
  was on the signal date. Hold each set of nominees constant when checking
  +8% with reclaim, plain +8%, a 3% stop, higher costs and a later open.
  Compare to the remaining core and to a random subset with exactly the
  same number of fills each year. Compare a logistic and the fixed-2024
  model, with no additional optimization.
* The model has forecasts from 2019 and the cutoff needs a prior mature
  forecast year. Use 2020 as an earlier challenge and 2020 onward for the
  longest matched evaluation. Report 2021-23, 2024 onward, annual counts,
  dates, variation by seed, historical confidence intervals and calibration.
  Keep the fixed target secondary to the original dual-target definition.
  Show the actual effect in one cash ledger and its opportunity cost.
* For a separate question, test the exact same date, using the strongest
  counterfactual available in the data. The main comparison is all other
  eligible firms in the same historic industry, equal capital, identical
  +8/-4 ten-session policy and costs. No reference company is chosen by a
  future fill. A failed opening auction means zero on that order. Repeat
  with each company's maximum high over the candidate's same age, a
  ten-day hold diagnostic, and a cost stress. Compare three closest sector
  peers on current ranks of ATR, liquidity, RS and 20-day performance, the
  eligible market and the day's B slate when present. Average each basket
  per signal before averaging signals. Bootstrap the paired difference
  in twenty- and sixty-day calendar blocks. No ticker-level outputs.

## Financial statements follow-up

The 15 first publication snapshots from the earlier provider cover too
few quiet retests. Use a separate, explicitly retrospective data source.
Credit: DartLab by eddmpython, CC BY 4.0, pinned at
https://huggingface.co/datasets/eddmpython/dartlab-data/tree/d165d19a300da938a81df57d403fe0b3f8410473
and https://creativecommons.org/licenses/by/4.0/. Changes include standard
account extraction, disclosure index matching, date and identity checks,
growth and margin calculations and aggregate comparisons. No republication
of the security lists, downloaded statements or weights.

* Read the two complete verified public tables before accessing any
  encrypted archive. Require agreement on code, name, year, report type
  and 14-digit receipt. Require an eligible code and identical company
  name in the market panel. Prefer CFS to OFS and never combine statements.
  Compare sales, operating margin and basic EPS in the report against the
  prior-year figures in that same report. Q1-Q3 are quarterly amounts.
  Treat the annual statement as annual, NOT as Q4 alone. Accept comparable
  KRW standard accounts filed in 80 calendar days (110 for annual).
  Age out after 175 days. Do not fall back to older data if the newest
  indexed report lacks reliable accounts. Compare acceleration within
  Q1 to Q2 and Q2 to Q3 only on a consistent basis.
* Require publication strictly before the signal day. Repeat after five
  more sessions. The underlying 2026 archive may exclude amended versions
  and former issuers. Its data coverage is itself a potential selection
  effect. No point-in-time completeness or forward-test claim.
* Retain sales growth >=15% plus improved operating margin as the primary
  accounting rule. Compare basic EPS growth >=25% with positive prior EPS,
  their intersection, a turnaround and losses as distinct secondary checks.
  Hold candidate definitions and entry times fixed. Compare the covered
  cases and report unknowns. Keep thin subsamples descriptive and suppress
  returns under ten fills in the accounting subgroup tables.
* Preserve the B10 and low-volatility-eight lists and give accounting
  qualifiers priority inside the existing list, with unknowns retaining
  original priority alongside other names. Compare shortfall risk and
  account growth against unchanged control books.
* Compare the fixed +8% peer model with additional accounting context and
  a same-width blank control. Run a second seed pair. Evaluate scores and
  the same past 90th percentile intersection. No further threshold tuning.
  Treat all comparisons here as follow-up only.

## Final mechanism check on opportunity size and stop cost

After the paired run the original peak objective looks substantially farther
away in the fixed-8 model's subset. Test a competing, purely price-based
explanation. At signal close freeze a single split: is the high since launch
more than 8% above that close? This is the already defined boundary of the dual
target. No thresholds will be fitted. Cross-tab that condition, the AI
selection and membership in all core signals. Compare to all remaining
industry-qualified signals in the same year, distance bin (8 and 15 percent)
and ATR band (4.5 percent). Count the actual number of interchangeable
decisions. Per-year shuffling does not establish causality.
* Compare the same nominations at fixed +8 and at the original dual target.
  Pair the difference after costs, including the cases where continuing past
  +8 turns a win into a loss. Include a 20-day +30% / -4% historical challenge,
  a wider comparison with no practical stop, and 10- and 20-day hold-only
  diagnostics. None is a new deployable exit rule. Report the effect of
  giving up the best one, three, five and ten winners, not just the mean.
* Hold this selector fixed and compare -3% vs -4% stops. Quantify extra
  stops, recoveries to target, effects of a delay and the days affected by
  ambiguous fills. Compare winners with lost initial breakouts, volume and
  leadership using only the observed signal. Give event-time summaries but
  never labels for individual stocks. No claim of untouched out-of-sample
  verification, even in the early history of the simple distance rule.

## Challenge of secondary findings (exploratory, no change of recommendation)

Two diagnostics surfaced after the main protocols. Measure their failure
modes with no new optimization. Only the preidentified fixed-8 peer selector
will be used. Do not add the newly inspected earnings information to it.

1. Previous basic EPS <= 0 and current basic EPS > 0 in a matched report
   (includes zero) was unusual. Compare the same known quiet retests with
   and without this crossing, inside and outside leading industries.
   Repeat with a strictly negative prior, quarterly reports only, positive
   operating margin, CFS only, a five-session filing delay and an extra
   day's execution delay. Combine industry OR crossover for an expanded
   diagnostic universe; report the incremental group separately. Quantify
   concentration and compare to shuffling the same number of flags within
   year and industry-leadership class, and a joint band with other
   accounting comparisons. No identifying data, no returns under 10 fills
   for a new accounting subgroup.
2. Rerun the B and low-ATR priority comparison with all three growth
   conditions. Compare a five-session lag, excluding annual reports, the
   alternative EPS crossing, adverse prices, omission of calendar segments,
   and random reordering that preserves promotion count and B-list
   composition each day. This is a portfolio test with real capacity,
   not a causal effect of reported earnings.
3. The earlier time-only diagnostic and larger targets suggest that exits
   matter. Test a fixed -4% stop and ten or twenty sessions without
   practical upside cap, a 20-day +30%/-4% and the existing 10-day rules.
   Inspect paired differences in won-normalized returns over all signals
   with the same complete 20-session window. Include best-winner removal,
   cost stress, calendar/issuer concentration and cash books with a
   reserved single slot. A time-only result without stops is only a risk
   illustration. Do not infer that an extreme high was tradeable after
   an earlier stop, or a winner was identifiable in advance.

## Replication of the time exit, frozen after the challenge run

The fixed stop with a ten-session uncapped sale is an exploratory result
from the preceding comparisons. Do not retune entry, ranking or duration.
Measure its difference vs +8 on identical completed 20-session windows
across the existing seeds and linear baseline, and include simultaneous
uncertainty over the existing peak, +30, 10- and 20-session exits. Diagnose
the delayed entry on nominations, stop at the low, larger costs, market
breadth off/on and matched permutations. No new entry filter from these
comparisons. Study transfers from previously profitable exits to losses.
In the account compare with B and the low-eight queue, with/without a
reserved spot, and with other 10-session exits. Preserve the whole period
through the final liquidation. Vary only the existing seeds, the equivalent
linear selection, and trading frictions. Remove the best executed pullback
orders (1/3/5) as a hindsight concentration stress and rerun the ledger.
For the low-eight reserve book, permute flags among nominations in the
same year, distance and ATR bins, including unfilled offers, 180 times.
Dates and event scores are never permuted in production. Do not attribute a
causal or independent discovery probability to any of these diagnostics.

## Handling a profitable pullback that later reverses

The previous comparison revealed give-back of profitable fixed exits. Keep
the original +8-trained selection, -4% stop, next open cap and ten sessions.
Compare full +8 exit, time-only exit, selling half at the existing +8 trigger
(primary added risk control), a stop raised to the quoted basis after a +8
trigger, and both protections. No search over fractions, triggers or delays.
A raised stop is effective only starting the FOLLOWING session. Opening gaps
can still lose more than the stop, and a sale at the quoted basis loses
costs. On a bar touching both boundaries assume the lower one first unless
the opening print settles the order. If the open sells half, the remainder
is still exposed to the original stop throughout that day.
Require 20 observable sessions for paired event comparisons as before.
Count losses saved vs the uncapped exit, new losses, aggregate net returns
and conditional deterioration after +8. Test all previous seeds, the linear
control and unranked cohort. Jointly assess return and profit-frequency
differences. Keep all price, liquidity and reservation limits for B and its
low-eight variant. In accounts round shares sold down, count a partial exit
as one trade and hold the slot until final sale. No newly received sale
proceeds can be spent the same day. Verify every individual leg identity,
fixed and time reference trades, and reserve-book NAV equivalence against
the existing implementations. Compare worse execution separately. Do not
equate a positive trade after a partial sale with a successful full exit.
