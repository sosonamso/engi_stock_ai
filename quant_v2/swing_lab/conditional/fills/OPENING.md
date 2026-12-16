# Follow-up to the opening-range observation

Decision recorded on 2026-12-16, after the fixed liquid 80-name study
and before looking at its extension. This is **not** an unseen calendar.
It does not change the B trial fixed in FORWARD.md. One read-only study
of public listing codes, with regular-session prices only.

### Frozen contrast

1. Use the same two ordered KOSPI/KOSDAQ lists and April 2026 snapshot.
   Ranks 1–40 per board are the original discovery set. Ranks 41–200
   per board are the additional names (not selected by the backtest).
   Never remove negative performers. Keep the same signal sessions as
   the original comparison except drop the left-edge 2026-11-05 day
   from all histories. That date's intraday volume was incomplete.
2. Require a full previous 20 trading sessions including regular volume
   checks and an identifiable opening range today. Compute the 09:00–09:04
   cumulative volume / historical same-window mean at 09:05. Threshold 2.
   Trigger one KRX tick above the high in the first five minutes. A
   continuous print at or above the trigger is eligible only after 09:05.
   Rest for five clock minutes after the hitting minute, up to 5% of volume
   each minute. Use the same 1.5% chase limit, 5% previous close ceiling,
   slippage, taxes and whole shares as the parity study. Reserve 10m won.
3. Primary endpoint is third regular close net return on fills in the new
   320 names compared with other filled opening-range breaks below
   RVOL 2 on the same date and board. Report the unallocated-cash effect
   and zero-return misses too. Test within-date and board label shuffles,
   leave one session out, and report concentration. No inference from
   separately explored thresholds or horizons, no annualization, no
   investment instruction. Calendar-level evidence is very limited.
4. Compare a 09:05 window without the breakout on the same RVOL signals,
   the converse without the volume screen, a short 10-session history,
   different order sizes, execution windows, entry slippage, and lower
   participation. Preserve a three-close horizon as primary. Check
   1/5/10 closes as available. Check the two boards separately. No
   artificial fills on a missing quote or substitutions of a later day.
5. Run an independent 10-seat paper portfolio, reserve before knowing
   fills, no reinvestment of same-day sale cash or canceled orders.
   Prefer higher 09:05 relative volume, break ties by lagged close ×
   volume. For the plain comparison sort by the latter only. Report
   marked/terminal liquidations separately. All results are retrospective.
6. This is an opening-range daily swing adaptation. The specific trader's
   discretionary news and risk assessments are not replicated. Never
   publish raw candles, ticket prices or per-issuer observations.
