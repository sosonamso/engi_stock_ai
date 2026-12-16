# Why does the transformed execution label behave differently?

Follow-up on LEARN.md. The primary label and the plain net label have already
been observed for 2016 through 2026-12-14. This is an explanatory exercise
on those same observations. No variant is an independent discovery. Do not
update production, read the frozen forward day, change scheduling or activate
orders. Only anonymous aggregates may be emitted.

## Three factors, fixed before the decomposition

Fit each year on all available dates from 2014 whose full 20-day outcome
is known before January 1. Use the exact point-in-time features, daily
normalization, B breadth gate, cash ledger and ranking routine in LEARN.md.
Measure actual net returns of a hypothetical one-share order for the entry
under study. No fill earns zero. A still-locked exit at day 20 is unknown.
Use each of the eight subsets of three binary transforms, in this order:

* L, replace all losses below -7 percent by -7 percent
* H, replace all gains above +15 percent by +15 percent
* W, multiply resulting negative labels by 1.5

No transform equals the prior raw target. LHW equals the transformed
target. Recheck the two endpoints against the earlier results and the
B controls. The factor labels never modify the cash exit rule. Also
check equal-weight, single-ticket averages with each transform applied
to the **same completed positions** as a diagnostic. Show the fraction
beyond -7, -12 and +15 percent, loss in the bottom 5 percent, ATR,
holding time and slippage past stop levels. These are ex-post diagnostics,
never admissions. Use conservative aggregation for small groups.

## Contrasts

Main comparison is the difference made by adding L when H and W are
already used in the opening model for 2016 onward. The mechanism to
check is whether this hides fat downside tails in the actual labels.
Also attribute the full change from raw to LHW by the Shapley method,
averaging the change attached to each factor over all six orders. Check
the identity for both CAGR and MDD. Show all four one-change neighbors
per factor to indicate interactions. Use the exact same framework for
the +1 percent activation book, fitting its own labels. Include B as
a separate benchmark, not a transformation. Analyze both at normal
and 5-minute caps with the same 100m KRW before noting the effect of
higher costs plus full capital impairment, or two shared R2 admissions.
The latter two are secondary stress cases. Full restarts as in LEARN.md.

Use 4,000 circular samples of 60 consecutive trading sessions, paired
across all nine accounts. For each entry, window, case and metric handle
the 12 edges, three Shapley values, the eight single B contrasts and the
overall difference in one 24-comparison family. Do this in the full,
2022+ and 2024+ intervals under both normal and 5-minute conditions.
Shapley here is arithmetic attribution on one history, not a causal effect.
Ranges do not cover this and prior studies together. Do not select a new
model, coefficient, trade rule or weight based on these results.
