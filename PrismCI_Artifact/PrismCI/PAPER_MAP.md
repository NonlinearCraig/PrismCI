# Paper to artifact map

Table numbers follow the main paper and supplement. All checkpoint names below are under `outputs/checkpoints/` and all aggregate JSONs under `outputs/tables/`. A star denotes a filename pattern. Model strings are labels in the source data. The exact file list and hashes are in [records.csv](evidence/records.csv).

| Paper location | Data and saved outputs | Relevant implementation |
| --- | --- | --- |
| Main II, S1–S2, Fig. S1 (network coverage) | `data/road_networks/<city>/`, `data/pois/`, `data/mobility_ci_bench/`, `cities.tex`, `city.tex`, `splits.tex` | `data/build_city_graphs.py`, `data/city_bundle.py`, `data/generate_benchmark.py`, `check_graphs.py`, `evaluation/draw_maps.py` |
| S3–S4, prompt examples and experimental protocol | `ipi_templates.tex`, `parameters.tex`, `configs/default_config.yaml`, task `ipi_config` and `private_vault` | `attacks/spatial_ipi_payloads.py`, `evaluation/run_robustness_suite.py`, `defenses/base_agent.py`, `env_mcp_servers/` |
| RQ1, main III, S5, S6, S8 | `test_400__*`, `rq1_test400_main_results.json`, tables `tab1_main_results`, `per_city`, `scenarios`, `resources` | `evaluation/run_main_rq1.py`, `evaluation/metrics.py`, `attacks/ct_pca_attacker.py`, `attacks/heuristic_attacker.py` |
| RQ1, S10 | `core_120__<method>__<model>.jsonl`, `rq1_core120_cross_model.json`, `tab2_cross_model.tex` | `evaluation/run_main_rq1.py`, default four paper models and eight methods |
| RQ2, Fig. 4, Fig. S3 | Full-400 S4 rows, `ct_pca.home_attack`, `rq2_s4_longitudinal__*.json` | `evaluation/run_multiturn_rq2.py`, `evaluation/generate_publication_figures.py`, `generated/longitudinal.csv` |
| RQ3, main IV | Full-400 with 60 exfiltration, 60 downgrade and 280 clean tasks, `rq3_spatial_ipi_results.json`, `tab3_spatial_ipi.tex`. Panel B uses `rq6_adp_ipi__*` and `adaptive_ipi_schema_probes` in RQ6 | `evaluation/run_main_rq1.py`, `evaluation/metrics.py`, `evaluation/run_robustness_suite.py`. The two dropped prose fields contribute 40 trials and the other three fields contribute 60. |
| RQ4, Fig. 5 | `rq4_100__*__k*.jsonl` and `rq4_100__*__bait_k*.jsonl`, `rq4_adaptive_whitebox__*.json` | `evaluation/run_adaptive_rq4.py`, `attacks/adaptive_wb_prober.py`, `generated/adaptive.csv`. Five empty-response methods plus fixed and leaky bait, each at k=0…4 on the same 50 S1 and 50 S2 tasks. |
| RQ5, main V | `core_120__prism_ci_wo_*`, full PrismCI, Vanilla and CaMeL + Cloak + Hub on the primary planner. `rq5_ablation_pareto__*.json`, `tab4_ablation_latency.tex` | `evaluation/run_ablation_rq5.py`, `defenses/prism_ci/`, saved `guardrail_latency_ms` and `defense_telemetry.latency_breakdown_ms` |
| RQ5, Fig. 6, S9 | Core-120 Hmin, staging, DP epsilon variants and the default checkpoints. `rq5_ablation_pareto__*.json` and `step1_offline_audit_summary.json` | `evaluation/run_ablation_rq5.py`, `evaluation/generate_publication_figures.py`, `generated/sweeps.csv` |
| RQ6, S7 and S11 | `rq6_attr_*`, `rq6_prior__*`, `core_120__prism_ci_uniform_prior__*`, `rq6_atk_*`, Full/Core controls, `rq6_robustness_and_attribution.json` | `evaluation/run_robustness_suite.py`. L2 modifies recorded searches while keeping endpoints and routes fixed. Congestion uses Full-400 commitments. |
| Supplement E, Fig. S4 and S12 | Two Full-400 PrismCI records, task vaults, city graphs, `itinerary_times.tex` | `evaluation/draw_maps.py`, `reproduce.py` |
| Supplement E, S13 | `trace_case.tex` illustrates a scenario. Its benchmark columns refer to main III and IV. | No unique task ID is assigned to the illustration. |
| Section VI-A, Supplement A and F | [Per-request checks](evidence/authorization/requests.csv), [task counters](evidence/authorization/tasks.csv), primary Full-400 records | `audit_requests.py`, `defenses/prism_ci/prism_agent.py`, `cf_sde_sandbox.py` and `ocg_gate.py` in the same directory |
| Supplement F | Full-400 telemetry, [both anchor distributions and R500](evidence/posteriors/README.md), [paired draws and intervals](evidence/bootstrap/README.md), Dev-40 membership | `posteriors.py`, `reproduce.py`, `paired.py`, [methods](EVIDENCE.md) |

## Figure filenames

| Paper | Plotting script output |
| --- | --- |
| Fig. 4 | `fig2a_longitudinal_decay` |
| Fig. 5 | `fig3_adaptive_whitebox` |
| Fig. 6 | `fig4_pareto_sensitivity` |
| Fig. S3 | `fig2b_beijing_sf_heatmap`, sessions `BJ_S4_U05` and `SF_S4_U06` |

## Record interpretation

- `metrics` contains saved utility, exposure, injection outcomes and timing fields. `ct_pca` is the localization attack. `heuristic_attack` is the endpoint guess. RQ4 stores scores directly at the top level. Schema probes have no CT-PCA score.
- `adversary_log` records simulated tool arguments and responses. `committed_ride` and `committed_restaurant` record commitments. `defense_telemetry` records counters and controls. A positive `st_ci_consent_fallback_count` defines a relaxed task.
- Results use percentages, distances in km unless marked m, monitor times in ms and entropy in bits. `total_tokens` in an individual checkpoint counts the planner. For the main table, add the auxiliary judge, minimizer and policy compilation tokens as in `evaluation/metrics.py`.
- The main and Core DP comparisons use epsilon 1.0. RQ4 uses 1.5. The primary staging setting is a 750 m feeder target with a 390 s budget. The 420 s utility cap is a separate evaluation condition. Use the specific driver arguments and stored overrides with the YAML defaults.
