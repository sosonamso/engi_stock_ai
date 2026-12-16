# Does fitting to what can actually be bought help?

Retrospective new question after looking at the previous account results.
It is already known that admitted and all-opportunity returns differ,
and that a 1% activation and capacity limits can change performance.
Do not optimize the target on a calendar subset. No new tickers, prices,
parameters, training rows, coefficients or publications about issuers.
Use only the owner-authorized aggregate study, ending 2026-12-14.
The separate prospective observation is not eligible. No order system,
schedule, data repair, dashboard change, release of model weights or
parameter change in live B.

## Learning the investment problem

Reference is the existing annual B. Same 50 raw features, cross-sectional
transform and regularization. Daily centering and equal total weight
per date. Use signal year at least 2014 and last known outcome through
December 31 of the preceding test year for each forecast. First applied
year 2016. Test a new primary comparison: instead of the historical
15/7 barrier utility, use the realized, implementable one-share outcome of
the current B opening rule as the training target. Use the precommitted
ceiling, entry and exit costs, actual stop distances, no same-close
decision, 20-session limit, one day only at entry, no trade at zero
**profit**, and the existing treatment of interrupted positions. For
the primary alternative keep the same utility transform: truncate net
return to [-.07,.15] and multiply negative values by 1.5. No claim that
this utility is a cash return. Compare raw net with no truncation or
downside multiple. Failed bids have zero reward. Mark unresolved exits
at horizon unknown for fitting and score them in accounts where possible.
Do not select new eligibility from outcomes.

Key secondary comparison: use the matching +1% activation rule's target
instead of the opening target when making the +1% book. Evaluate both
labels under both execution mechanisms, and the original B under both.
For the +1% label the actual paid price sets the barriers, and the first
day's old high is ineligible. Match the preexisting touch engine exactly.
Cross-check both sets of labels independently against the existing
per-ticket implementation. Report first-day misses, exposure to lost
downside, and rank changes in aggregates, never pairs or daily holdings.
A cross-sectional predictive improvement is not an account improvement.

## Does the choice of dates in the training set matter?

Hold the label defined above fixed and either include every date or only
B-allowed sessions. Do the same for the original utility. For a separate
comparison weight every permitted date by 1 plus its number of opening
orders submitted by the fixed 2016+ baseline; before 2016 this is one.
These are known at the close. Use no future fill in computing the weights.
Never use the proposed model's own future order counts. Give daily
cross-sections equal weight within a given level. Keep the ridge parameter
at 0.03 times trace per feature. Require 100 observed names in a daily
training cross-section, and keep all currently eligible names at scoring.
Check exact reproduction of B before interpreting any changed labels.
Use the unmodified B eligibility, sizing, priority convention, exits and
replacement controls at inference. Separate score coverage from the
proportion of market returns and from returns available after costs.

## Contribution of the original features

Independently remove each of the five original 10-feature families and
all five columns of its transforms from the annual fit. Also compare
an additive model with no breadth interactions, a linear model without
polynomial terms, linear ranks plus their breadth interactions, and a
model without the last two turnover groups (price and relative moves,
trend and location only). Keep the original estimator, targets, gate,
costs, caps and cash eligibility unchanged. Excluding a factor from a
ranking does not remove it from an external risk cap or admission check.
Match B under a repeated unrestricted fit. Report Top 10 agreement, first
rank agreement, offer-level net returns for the same decision dates,
independent cash comparisons and aggregations over years. No prediction
or factor coefficient is emitted. Changes attributed to a feature family
include its substitutes' refit. Correlated features remain possible.

## Comparative design

Primary financial outcome is annualized net growth under the opening
account with B alone, the full 2016-to-December-2026 period, 100m KRW.
Inspect drawdown equally. Also use the identical 5-minute input cap,
cost and interruption stress, the fixed two daily R2 add-on orders on
B-off sessions, and the same book with +1% activation. Report 2016-21,
2016-25, 2022+, 2024+ and 2026 by full cash restarts. Use 4000 paired,
60-trading-session circular repetitions with a max-deviation adjustment
across the full set of alternatives within each comparison group. Retain
a finer choice of group for the descriptive cross execution contrasts.
History, fees, and the yearly learning procedure are shared. Repeating
the analysis across conditional routing rules does not provide new data.
If the primary fails do not select a winning arm based on the same sample.
