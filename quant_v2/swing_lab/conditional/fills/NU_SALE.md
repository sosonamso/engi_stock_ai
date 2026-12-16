# Exit quantity and occupancy stress

The standard ledger limits purchases. Once the price path authorizes a
sale, it assumes that every share can be sold at that moment, including
a stop after a gap. Stress this asymmetry. This is a scenario based on
daily data, not a measured order book, historical intraday fill rate,
substitute for the held-back 17 December observation, or live rule.

* Solo B and NU. Preserve path triggers, +15% target, ATR close stop,
  T+1 open / +1% activation timing, one-day expiry of unfilled buys,
  costs, original slots and sizes. Verify the unrestricted-sale account
  first, down to every cash close and trade. New simulator is limited
  to one pre-sized, one-session order source with no same-session reuse.
* Measure capacity in original whole shares. Convert trailing 20-day
  adjusted volume using the entry basis and unadjusted unit. Restrict
  the exit to either 0.5% of the daily average, 5/380 times 5%, or
  a thinner 5/380 times 1%. The first reading is strictly through T−1
  for the sale day T. Treat it as a hypothetical cap, not guaranteed
  supply. Separately stress a lower of this number and 5% of the
  realized full sale-day volume. This last constraint is ex post only;
  never use it in order choice or intraday recycling. No credit from
  pre-open preparation for real liquidity or fills.
* When quantity remains after the sale, leave the same issue occupying
  its slot, including periods longer than the original twenty sessions.
  Default: offer the balance on the next tradable opening and repeat
  until flat, even if the first partial sale was a target. Do not reuse
  realized amounts for other orders until the following session.
  Alternative for partial target exits: keep original hurdle, stop and
  age for the balance. If a target was only partly filled, there is no
  second draw on the same day's volume. At age twenty queue the rest
  for next open. Show an opening-stop-only stress separately.
* A broken segment retains the original valuation rule for the remaining
  units, with no fill claims. A pinned lower print delays sales. Keep
  the explicit forced terminal mark at net close for unplaced shares,
  record amount and count and stress 30% off that portion. Check a
  separate case stopping new signals 25 sessions before the end.
* B and NU are historical comparisons, already selected on this history.
  Run 2016 onward and 2022 onward, wallets of 10/30/100/300 million KRW.
  Primary: initial 100 million, solo opening, 2016–Dec 14 2026, first
  the usual purchase cap, then the five-minute equivalent, and compare
  one-sided vs symmetric caps. Show +1% separately. For each period,
  use the same 60-day blocks for every wallet, entry choice, cap and
  sale mode. Compute simultaneous uncertainty for both the absolute
  impact on each strategy and NU minus B under each like assumption.
* Keep one further set of reference orders exactly fixed, including
  quantities, and let *only* exits vary. This produces a non-tradable
  arithmetic cash effect. Reconcile the remainder to the actual capacity
  book in initial-capital points. Do not present that difference as a
  direct fee. No disclosure of private names or dated trades.
