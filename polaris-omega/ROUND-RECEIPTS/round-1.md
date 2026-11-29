# Round 1 (partial) — branch polaris-omega/round-1, baseline tag baseline/polaris-omega-2026-11-29 (59d2dcb)
Closed/verified: see ../AUDIT-RECONCILIATION.jsonl (counts: run `jq -r .status` on it).
Introduced: DZIG-EFF (disproven efficiency claim), PERF-ACTIVESET-SLOWER (withdrawn claim), LaneHandle API change.
Self-inflicted regression caught and fixed: wrong alpha scaling of active-set residuals broke spec0005_tests; fixed in r1e.
NOT done: kernels persistent pool, commitment validation, lowland/graphapp/babel integration, GraphBolt head-to-head,
clean-checkout reconstruction, de-slop independent review, LOC history, spec/threat model. No 10/10 claim made.
