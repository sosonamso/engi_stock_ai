# Frozen one-session paper check

Written before the 2026-12-17 regular session. No new order, account
access, subscription, schedule, dashboard edit or strategy approval.
This is an execution diagnostic. The observation unit is one market day.

- Fix T at 2026-12-16. Use the exact B entry list, order, eligibility and
  raw closing prices in the existing encrypted btrack2 archive. Its
  encrypted dashboard checkpoint was published by the existing job in
  0ddb40e on 2026-12-16. Require the timely flag, a permitted B session
  and the archived next session date 2026-12-17. Use those ten candidates,
  including misses. Do not add a substitute on failure.
- Compare a simulated +1% activation and a scheduled 09:00–09:04 purchase.
  Both may take at most 5% of each minute's printed volume over five
  clock minutes. Cap the former at min(1.015 × trigger, 1.05 × close)
  and the latter at 1.05 × close, with the upward trigger and downward
  cap rounded on the KRX grid. A first trade above that ticket's cap
  cancels. For the breakout, wait until the first continuous touching
  minute has closed. No trading in the call or extended hours. Apply the
  same strict limit penetration, tick, expense and integer sizing
  assumptions as the matched-volume study. As a secondary observation,
  require that the first touching minute itself end at or above the trigger.
- Start each 100 million won paper allocation independently from cash,
  with the 8 × 10%, 2 × 5% maximums and 0.5% of T's trailing 20-session
  mean close × volume. Preserve the 10% minimum unallocated cash in the
  absence of other reservations. No R2 or AI in this one signal session.
- Check whether all ten have a verified regular close and regular OHLC.
  Compare order counts, partial fills and the estimate of unfilled
  quantities. Volumes from the broker's regular session must be checked
  independently. Never inflate a minute to match a daily volume. An
  opening-window purchase is not an auction order. A minute print does
  not certify our place in line. Marking at the first close is diagnostic,
  not an early liquidation rule. The 20-day return is not yet observable.
- Keep a separate control of the 80 preselected public liquid companies.
  If data are unavailable, report the gap. No replacement day, rule,
  ranking, security or advance trigger may be chosen after observing prices.
- Read-only owner audit, manual after the close. Use only the same mixed
  public-symbol set and the same quote host as the first test. Log counts,
  aggregate quality and aggregate hashes only. No symbol-level prices,
  rankings, secrets, event lists or individual performance. Suppress
  P&L for fewer than ten filled names. The dated close and volume digest
  can be compared against the existing encrypted daily job when available.
