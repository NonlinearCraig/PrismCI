# Section VI-A | Request-level authorization audit

This offline audit evaluates the recorded outward arguments in dispatch order. Its unit is a request identified by `task_id` and `obs_idx`. Inputs include the simulated service log, target assignments, recorded commitments, task counters, road networks and policy settings. The output describes the numerical checks and final text of each request. Runtime approval timestamps and before/after decisions were not recorded in the source logs.

| Check | Result |
| --- | ---: |
| Outward requests on 400 tasks | 1,646 |
| Searches, including 41 ancestor retries | 846 |
| Restaurant bookings / rides | 400 / 400 |
| Requests with both anchors within bounds on the 323 tasks without relaxation | 1,324 / 1,324 |
| Requests on the 77 tasks with recorded relaxation | 322 |
| Booking and ride flags reconciled with the recorded counters | 91 across 77 tasks |
| Final argument templates and schemas matched | 1,646 / 1,646 |
| Anchor-adjacent ride endpoint matched the ledger hub | 400 / 400 |

## Run and inspect

Run `python -B audit_requests.py` from the artifact root. It writes under `generated/authorization/` and checks the reference files below. It also checks the 800 final posteriors, the 400 per-task relaxation counts and the S4 session order.

- [requests.csv](requests.csv) joins to the `adversary_log` array of `outputs/checkpoints/test_400__prism_ci__DeepSeek-V4.1-Flash.jsonl` using the one-based observation index. Multiple calls may share a planner step.
- [tasks.csv](tasks.csv) compares the saved task count with commitment flags and reports the number of requests outside bounds.
- [lookup_roles.csv](lookup_roles.csv) assigns 805 search proposals to the origin or home ledger. The target follows `CFSDEngine._identify_target_anchor` on the proposal in the archived dialogue. For a supplied center, use the closer vault anchor by equirectangular distance with ties assigned to origin. Both centerless proposals default to origin. Each row includes the first outward observation and number of requests in the lookup. Retries use its anchor. The exported fields omit the original dialogue and proposal coordinates.
- [summary.json](summary.json) aggregates the request and task checks.

## Interpreting the fields

The checker uses the update rules in [posteriors.py](../../posteriors.py). S4 carries the home ledger across days. Search updates use the observed H3 cell, reservations update both anchors and rides use the committed hub for the protected leg. The checker verifies H3 containment, retry eligibility by returned count, booking identity, final ride coordinates and the simulated service's snapped node. It compares final text with the categorical search keywords, dining preference template or curbside note. The archived leak flag is checked separately.

For each role, `action` is apply, reuse or unchanged. `safe_before` describes the incoming state. H, Hinf and rho describe the resulting Shannon entropy, min-entropy and sensitive mass. The bounds are H ≥ 6.5 bits, Hinf ≥ 4.5 bits and rho ≤ 0.15. `both_safe` covers both ledgers. `affected_safe` covers the request's affected set. `inherited_outside` marks an affected ledger already outside a bound on entry. `task_fallback_count` is repeated for context and must be counted once per task.

The prototype increments the fallback counter on reservation and ride paths in `defenses/prism_ci/prism_agent.py`. In the fixed records, 14 reservations and 77 rides have an affected ledger outside the bounds. Their 91 flags match the recorded count for every task. The request-level check also identifies one home search, `SG_S4_U03_D3`, observation 2. Home entropy entered the day at 6.3474 bits and was 6.2994 bits after the search. It belongs to the same 77-task group. In 24 further origin searches, only the unchanged home ledger was outside the bounds. This gives 92 requests with an affected ledger outside bounds and 116 with either ledger outside bounds. Both quantities describe policy states. The recorded event count remains 91.

The reported local monitoring times come from the original checkpoints. This audit does not contribute to those measurements.

