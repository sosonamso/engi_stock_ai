# Liquidity and membership, conditional on the earlier findings

Previously, the realized difference between NU and B was concentrated in
a liquidity group. The two original books use different seats, prior
cash, names and orders. Adding the won from the best of each group
would not have described a tradable strategy. This follow-up does
not choose the split from a grid or change a production rule.

* Take the original B and alternate NU scores for the full eligible
  universe, unchanged as in RULE_CHECK.md, including the common market
  gate. For each of four initial capitals, define a high-liquidity name
  as one with the previous 20-observation average raw close times shares
  times 5% times 5 / 380 at least 10% of initial equity. This is the
  same 15.2bn KRW split for 100m. Low includes any issues below it.
  This **classification** stays relative to initial size to avoid
  feedback from account outcomes. Actual size and fills still depend on
  the evolving ledger and the original 8+2 ATR rule.
* Keep an ordered sequence of ten high/low slots from either model.
  Fill high slots with the best high names without replacement according
  to one model; independently fill low slots from the other. Use each of
  the eight combinations. Identity corners must reconstruct B and NU to
  the last name. The focal rule changes just the low names with B slots
  and B high ranks. Compare the opposite and all other corners fairly.
  As a sensitivity, hold the 100m split fixed across the other wallets.
  No knowledge of future liquidity or prices is used in this selection.
* Use paired estimates of CAGR before and after each change, averaging
  over all six orders of switching (slot pattern, low rank, high rank).
  The contributions must add exactly to the total NU change. Report
  60-day paired 4,000 draws with a simultaneous adjustment across all
  seven B contrasts, the three path averages and the equal-rank average
  versus B, entry types, two caps and four wallets **within period**.
  Include risk and trading summaries. Slot effects include the shares
  of each liquidity group and their order. Changed ATR ranks, sequence,
  capital and their interactions are not held fixed.
* Standard initial dates 2016, 2022 and current year. Use solo open,
  +1% next-day touch, and a third route selecting open when the name's
  original 5/10% ticket fits the flat five-minute estimate and otherwise
  +1% touch. This entry test is each wallet's own threshold. Require
  the same capacity assumption on both sides and do not call a daily
  signal a minute fill. As a control include the same R2 arm and adverse
  assumptions in separately labelled 100m sensitivity checks. No new
  model is chosen for the dashboard.
