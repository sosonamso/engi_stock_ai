# Why might an earlier exit improve its own trades but hurt the account?

A follow-up to fitstops after inspecting the results. This cannot
independently confirm a new rule. Keep the original B choices, ATR
close and fixed-7% close alternatives, exit at +15% and 20-session
horizon. An early sale is the *first* low through a line followed by
a close back above it while still held, and a sale at a later eligible
opening. Do not use a trigger-day low on a +1% order.

Diagnose placement using the exact average over the two orderings of
the changes to per-share cash proceeds and to quantity. For each filled
B name and decision date, let q0 and q1 include zero for a missed trade.
Let p0 and p1 be the cash profit on one share at the original and early
exit. Add (q1-q0)*(p0+p1)/2 for placement and (q0+q1)*(p1-p0)/2 for
direct sales. Sum both and the difference in any R2 transactions.
Reconcile to the change in final NAV and the fitstops decomposition.

Split the placement effect by orders in both books, orders no longer
held and additions. Split additions in priority order. Was the same
stock still under its original closing rule in a hypothetical replay
of an earlier actual low exit in the fast book? If not, was the prior
session an accelerated low-only sale in that book? Put all other changes
in a later group. These are descriptive, not all downstream substitutions
can be uniquely assigned to an earlier individual exit. Never use a
completed counterfactual to select a trade.

For a separate set of feasible cash ledgers after each accelerated
sale, compare normal replacement, barring only that stock until its
old rule exits, a one-session reservation, blocking all B buys the
following day, and reserving both capital and the seat until the old
rule exits. The last is primary versus immediate replacement, with
the existing ATR distance and next-opening bids since 2016. Track the
old rule at each close without future information. Interest on idle
cash is zero. Use only realized proceeds and mark a reserve at par.
The reservation policies end no later than the old rule itself.
Report market exposure excluding idle reservations and identify
the reserved part separately. Measure R2 in the same portfolio.
The daily counters exclude a sale with no earlier release possible.

Intervals use 4000 paired 60-date paths over references and all
alternatives compared to immediate reinvestment, separately by
distance, period, entry, participation and overlay. Include 5-minute
sensitivity and R2 separately. Retain the earlier stress as a point
estimate. There is no intervention on the daily system or on real
accounts. Only anonymous aggregate values with enough trades.
