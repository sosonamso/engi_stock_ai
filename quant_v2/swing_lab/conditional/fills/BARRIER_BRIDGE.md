# Why is the existing B different from the truncated realized-payoff fit?

This is a follow-up to PAYOFF.md, which has already shown larger realized
losses after truncating the actual execution label. Existing B also uses
a nominal 7% training barrier. Do not attribute one result to the other.
Keep 2016-01-04 through 2026-12-14 from the same panel and use no forward
observation. No new order, brokerage connection, daily task or live
policy change. Publish only anonymous groups with adequate counts.

## Change the training problem, leave actual exits unchanged (fitrules)

Retain the exact annual B learner. Existing B has the original intraday
barrier, no fees in the label, its own validity mask, and no opening cap
in training. Refit and match B. Also reproduce the full previous openNet
and its variant with no loss floor (HW). Compare to a factorial cube of
16 training labels. Same known outcomes for all 16 variants, requiring
joint maturity by the end of T+20. Allow no use of T+21. Use the same
hypothetical one-share opening bid, nonfills worth zero, charges, early
loss realization on discontinuities only at the horizon using the last
quote, locked-down sale constraint, and a target with penetration.
Positive labels capped at +15%, negative labels multiplied by 1.5.
Compare each of the independent changes below.

* V: replace a fixed 7% stop **distance** with B's ATR distance, clipped
  to 4-12%. The information all exists at the decision close.
* C: change the training stop **event** from an intraday low at or below
  the line to a close there. The low rule uses an open through the upside
  target first, then an adverse low, then a remaining upside touch. The
  close rule uses the tradable target before the closing stop.
* N: replace the synthetic training payoff valued exactly at the stop
  line by a sale at the next feasible opening after the event. For an
  event on day 20, use the final close like the original execution model.
  The synthetic line payoff can be unattainable even on a gap and is
  only a way to teach a model about a stop event. It never prices an
  actual cash sale.
* U: stop truncating the training loss to 7% **after** costs. Without U,
  the minimum label before weighting is -7%, even if V provided a
  12% line. With U a greater loss is not hidden.

The first three changes are crossed with and without U. All other
conditions stay the same. VCN must reproduce the unrestricted openNet
on the common inputs; VCNU must reproduce the unrestricted HW. Compare
full and common training to identify any effect of changed eligibility.
At the legacy end, the difference from B to the fixed low and line
payoff includes *all* the other differences in sample, expenses,
eligibility, target or broken history, and cannot identify one of them.
Report event rates and net/shaped outcomes in groups of pre-signal
volatility (the 4 and 12 percent limits of B divided by two). Inspect
ambiguous bars. Always use the same cash model with realistic costs
and the original ATR *close* rule at test time. Repeat also with the
+1% entry as a transfer test; models are trained on opening labels only.

Primary outcome: 2016-on annualized growth of the 100m KRW B opening
account. Compare the three changes from the fixed-low proxy to VCN and
from its unlimited counterpart to VCNU. Average each change over the six
orders and verify full additivity. The principal individual contrast is
VCN minus VN, changing the trigger last; also report VCNU minus VNU.
Include all one-switch differences, adjacent bridge effects, Shapley
sums and B references in the paired family (60 consecutive dates, 4000
draws, max-standardized changes per metric, entry, window and case).
Repeat on the shared daily and five-minute caps in 2016+, 2022+ and
2024+. Show point estimates for the other windows, cost stress and R2
without expanding the statistical claim.

## Change a real exit, leave the ranking unchanged (fitstops)

Keep actual precommitted quantity, cap, target, costs, cash slots,
new purchases and admission days under the original B ranking engine.
Keep the upper exit first as in B; a target sale cannot be undone by
a subsequent low. Switch only the fixed 7% versus B ATR distance and
the test of close versus low. A low is seen at the close, and results
in a sale only at a later feasible opening. For +1% activation the low
of day 1 may predate the fill, so use the first close for either rule
on that day. Missing prices, locks, forced exits and original R2 rules
are unchanged. Separately flag bars where both target and a qualifying
low are possible and neither order is identified intraday. Compare the
four independent books with and without five-minute constraints and
the previously fixed stresses. Repeat for the +1% activation. Treat
B-ATR low minus B-ATR close under the regular opening book, from 2016,
as primary. Report all six pairs in one paired 4000-draw family per
metric and period. Same four thousand circular 60-day blocks procedure.

For the actual ATR and fixed-distance closing accounts trace each filled B
position with its own stop and exact exit. If it touched its stop line
but closed *above* it while still held, replay the same position with
a next-open sale from that first signal, not the best low. Pair on the
same quantity and original entry. Record time, split between outcomes,
cost gap and unweighted net changes. Separate a closing price returning
above cost from a close above only the stop, stop versus target later,
and days with still-open intraday ambiguity. Evaluate other orders
admitted with released cash only in the independent accounts. No new
thresholds are to be selected, and no cash rule is promoted by this
sample alone.

### Ordering check fixed before fitting

Two more models, F and FU, replay VN and VNU with the intraday
upside target given priority in a same-bar ambiguity. This separates a
change in the event test from a change in the priority convention.
Include their adjacent comparisons and the B benchmarks in the same
family. Never use the first-day low of a conditional fill for a cash
decision. These are all explanatory comparisons on an already-used
history. Endpoints are recomputed using the unchanged original labels.
