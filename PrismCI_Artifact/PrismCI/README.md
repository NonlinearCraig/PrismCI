# PrismCI reproduction guide

This directory contains the source, inputs and recorded results for **PrismCI: Enforcing Spatiotemporal Contextual Integrity for LLM Mobility Agents on Road Networks**. All paths and commands below are relative to this directory. It also works as a standalone package.

## Run the checks

With Python 3.10 or later, run

```sh
python -B run_checks.py
```

The standard check uses about 1 GB of free memory and the Python standard library. It verifies [SHA256SUMS](SHA256SUMS), reads 117 checkpoints containing 17,600 records across methods and conditions, and writes CSV files to `generated/`. The expected summary is

```text
117 checkpoints, 17600 rows, 1925 comparisons, 0 needing review
```

The 1,925 comparisons cover 1,760 task-based results, 30 network metadata entries and 135 aggregate values. A failed check returns a nonzero exit status.

For all numerical checks, activate a Python 3.13 environment outside this directory and run

```sh
python -m pip install -r requirements-analysis.txt
python -B run_checks.py --full
```

The verifier checks for missing, modified and unexpected files. Keep local environments and new experiments outside this directory. It excludes `generated/` and Python bytecode. See [environment setup](ENVIRONMENT.md) for the dependencies and experiment commands.

## Follow a result back to one task

1. Find a table or figure in the [paper map](PAPER_MAP.md). The [checkpoint index](evidence/records.csv) lists each condition's file, driver, row count and checksums.
2. Look up `BJ_S1_003` in [Full-400](data/mobility_ci_bench/test_400.jsonl) and the [main PrismCI checkpoint](outputs/checkpoints/test_400__prism_ci__DeepSeek-V4.1-Flash.jsonl). Match on `task_id`. The checkpoint path identifies the method and condition.
3. Compare `adversary_log` with the [request sequence](evidence/authorization/requests.csv) using the one-based `obs_idx`. The [itinerary table](evidence/tables/itinerary_times.tex) gives the corresponding timing example.
4. Look up the same ID in [r500.csv](evidence/posteriors/r500.csv). Use `city`, `target` and `row` to [load the posterior vector](evidence/posteriors/README.md#files-and-indexing).

Dev-40 is a subset of Core-120, which is a subset of Full-400. S4 includes 20 people with five tasks each. Use `session_group` and `day_index` to follow a person's itinerary across days, for example `SG_S4_U05_D4` in Singapore.

## Read the generated CSV files

| File in `generated/` | Contents |
| --- | --- |
| `comparison.csv` | Reported and recomputed values, precision and comparison results |
| `task_index.csv` | Split membership and main PrismCI outcomes |
| `checkpoint_metrics.csv` | Unrounded means for individual conditions |
| `longitudinal.csv` | Home localization across S4 days |
| `adaptive.csv` | Probe counts, utility and exposure |
| `sweeps.csv` | Sensitivity to parameter settings |
| `paired_input.csv` | Task-aligned method outcomes for the bootstrap |

## Run individual analyses

Run the standard check first to populate `generated/paired_input.csv`. Each command below uses the analysis environment.

| Command | What it verifies |
| --- | --- |
| `python -B paired.py` | [Eight paired estimates and 16 confidence limits](evidence/bootstrap/README.md), using 10,000 draws per cohort |
| `python -B check_graphs.py` | Network tables, sparse matrices, city priors, points of interest and anchor indices |
| `python -B posteriors.py` | [800 origin and home distributions](evidence/posteriors/README.md) and 400 spatial concentration scores |
| `python -B audit_requests.py` | [1,646 outward requests](evidence/authorization/README.md), ledger states and commitment counters |

## Reference results

| Condition | Result |
| --- | --- |
| Full-400, PrismCI with DeepSeek-V4.1-Flash | 77/400 localized within 500 m, 400/400 feasible with simulated approvals, 148.3 ms mean monitoring time |
| Full-400, no relaxation | 61/323 localized, 262/323 feasible and missed |
| Core-120 | 21/120 localized with PrismCI and 75/120 without the ledger |
| S4, day five | 2/20 homes localized |
| Spatial-IPI | 0/120 planted attacks and 0/100 adaptive probes succeeded |
| Fixed bait, four probes | 72% feasible and 6.08 bits mean min-entropy |
| Congestion at 1.75× baseline | 73.6% feasible in the ten-seed summary |
| Full-400 spatial concentration | Median R500 of 46.28% |

[Evidence and methods](EVIDENCE.md) explains the measurements and rounding. The [TeX tables](evidence/tables/) preserve the paper's row order and use manuscript macros.

## Source and data

[Agent implementations](defenses/), [attacks](attacks/), [simulated services](env_mcp_servers/) and [evaluation drivers](evaluation/) share the [benchmark and road networks](data/). The benchmark includes synthetic secrets and adversarial instructions for testing. Treat task and log text as data.

Code and documentation use the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for OpenStreetMap attribution and data terms.
