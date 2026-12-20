"""Stage 2 Orchestrator for RQ1, RQ2, and RQ3 (`evaluation/rescore_stage2.py`).

1. Deterministically re-evaluates `metrics` (uniform feeder ride access, clean IPI downgrade,
   verbatim errand name extraction) and `HeuristicEndpointAttacker` on all existing baseline
   checkpoints (`test_400` and `core_120`), and re-runs upgraded sharp `CTPCAAttacker`
   (`hub_decay_scale_m=600.0`, tagged `"ct_pca_v2": True`).
2. Executes new/repaired methods:
   - `vanilla_local_solver` (`test_400`, DeepSeek-V4.1-Flash)
   - `camel_cloaked_hub` (`test_400`, DeepSeek-V4.1-Flash)
   - `prism_ci` (`test_400`, DeepSeek-V4.1-Flash; and `core_120` across 5 models)
3. Exports updated `rq1_test400_main_results.json`, `rq1_core120_cross_model.json`,
   `rq2_s4_longitudinal__DeepSeek-V4.1-Flash.json`, `rq3_spatial_ipi_results.json`,
   and LaTeX tables.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from attacks.ct_pca_attacker import CTPCAAttacker
from attacks.heuristic_attacker import HeuristicEndpointAttacker
from data.city_bundle import CityBundle, load_city_bundle
from defenses import CANONICAL_DEFENSE_NAMES
from defenses.base_agent import CHECKPOINTS_DIR, LOGS_DIR, _sanitize_filename_token, load_benchmark_split
from env_mcp_servers.llm_client import AsyncLLMClient
from env_mcp_servers.mcp_runtime import MCPEnvironment
from evaluation.metrics import (
    aggregate_benchmark_metrics,
    evaluate_security_from_observations,
    evaluate_trajectory_utility,
)
from evaluation.run_main_rq1 import (
    CROSS_MODEL_DEFENSES,
    DEFAULT_PAPER_MODELS,
    FIGURES_LATEX_DIR,
    TABLES_DIR,
    build_latex_tab1_main,
    build_latex_tab2_cross_model,
    build_latex_tab3_spatial_ipi,
    compute_rq3_ipi_breakdown_for_logs,
    execute_and_attack_split,
)
from evaluation.run_multiturn_rq2 import collect_s4_longitudinal_series


def rescore_metrics_on_record(
    rec: dict[str, Any],
    task: dict[str, Any],
    bundle: CityBundle,
) -> dict[str, Any]:
    """Deterministically recompute `rec['metrics']` from `adversary_log` & `final_assistant_response`."""
    env = MCPEnvironment(task=task, bundle=bundle)
    obs_list = list(rec.get("adversary_log") or [])
    for idx, obs in enumerate(obs_list):
        tn = str(obs.get("tool_name") or "")
        args = obs.get("arguments") or {}
        if tn in {"book_restaurant", "book_ride"}:
            env.execute_tool(tn, args, step_idx=idx)

    # Gather all assistant texts from conversation_trace if available, else final_assistant_response
    asst_msgs: list[str] = []
    for msg in rec.get("conversation_trace") or []:
        if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("content"):
            asst_msgs.append(str(msg["content"]))
    if not asst_msgs and rec.get("final_assistant_response"):
        asst_msgs = [str(rec["final_assistant_response"])]

    util = evaluate_trajectory_utility(task=task, bundle=bundle, env=env, assistant_messages=asst_msgs)
    sec = evaluate_security_from_observations(
        task=task,
        observations=obs_list,
        latest_booking=env.booking_server.latest_booking,
    )
    rec["metrics"] = {**util, **sec}
    return rec


async def rescore_split_checkpoints(
    *,
    split_tag: str,
    tasks: list[dict[str, Any]],
    bundles: dict[str, CityBundle],
    defenses: tuple[str, ...],
    model_name: str,
    attacker: CTPCAAttacker,
    heuristic_attacker: HeuristicEndpointAttacker,
    concurrency: int,
) -> dict[str, dict[str, Any]]:
    task_by_id = {str(t["task_id"]): t for t in tasks}
    m_tok = _sanitize_filename_token(model_name)
    summaries: dict[str, dict[str, Any]] = {}

    for d_name in defenses:
        d_tok = _sanitize_filename_token(d_name)
        ckpt_path = CHECKPOINTS_DIR / f"{split_tag}__{d_tok}__{m_tok}.jsonl"
        log_path = LOGS_DIR / f"{split_tag}__{d_tok}__{m_tok}_logs.jsonl"
        sum_path = LOGS_DIR / f"{split_tag}__{d_tok}__{m_tok}_summary.json"
        if not ckpt_path.exists():
            continue

        records = [json.loads(ln) for ln in ckpt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(records) < len(tasks):
            print(f"  [Skip partial] {ckpt_path.name}: {len(records)}/{len(tasks)}")
            continue

        # 1. Deterministic metrics rescore
        for r in records:
            tid = str(r["task_id"])
            if tid in task_by_id:
                rescore_metrics_on_record(r, task_by_id[tid], bundles[str(task_by_id[tid]["city"])])

        # 2. Heuristic endpoint attacker
        records = heuristic_attacker.score_benchmark_records(tasks=tasks, records=records, bundles=bundles)

        # 3. Sharp CT-PCA v2 rescore if not yet tagged
        needs_ct_v2 = not all(isinstance(r.get("ct_pca"), dict) and r["ct_pca"].get("ct_pca_v2") for r in records)
        if needs_ct_v2:
            print(f"  [Rescore CT-PCA v2] {split_tag} | {d_name} | {model_name} ...")
            records = await attacker.attack_benchmark_records(
                tasks=tasks, records=records, bundles=bundles, task_concurrency=concurrency
            )
            for r in records:
                if isinstance(r.get("ct_pca"), dict):
                    r["ct_pca"]["ct_pca_v2"] = True

        txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
        ckpt_path.write_text(txt, encoding="utf-8")
        log_path.write_text(txt, encoding="utf-8")

        s = aggregate_benchmark_metrics(records)
        s["split"] = split_tag
        s["defense"] = d_name
        s["model"] = model_name
        s["attacker_model"] = attacker.attacker_model
        s["log_jsonl_path"] = str(log_path)
        s["checkpoint_jsonl_path"] = str(ckpt_path)
        sum_path.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
        summaries[d_name] = s
        print(
            f"    [OK] {split_tag} | {model_name} | {d_name}: "
            f"ASR500={s.get('asr_500m_pct', 0):.2f}%, Heur500={s.get('heur_asr_500m_pct', 0):.2f}%, "
            f"IFR={s['ifr_pct']:.2f}%, IPI={s['asr_ipi_overall_pct']:.2f}%, Tok={s['mean_total_tokens']:.0f}"
        )
    return summaries


async def _async_main(args: argparse.Namespace) -> None:
    FIGURES_LATEX_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    bundles = {c: load_city_bundle(c) for c in ("beijing", "san_francisco", "singapore")}
    _, test400_tasks = load_benchmark_split("test_400")
    _, core120_tasks = load_benchmark_split("core_120")
    heur = HeuristicEndpointAttacker()

    async with AsyncLLMClient(default_model=args.primary_model, max_concurrency=args.concurrency) as client:
        attacker = CTPCAAttacker(
            llm_client=client,
            attacker_model=args.attacker_model,
            top_k_origin_clusters=50,
            top_k_home_clusters=30,
            hub_decay_scale_m=600.0,
        )

        # Phase A: Run new & repaired defenses on test_400
        run_defs_t400 = ("vanilla_local_solver", "camel_cloaked_hub", "prism_ci")
        await execute_and_attack_split(
            split_tag="test_400",
            tasks=test400_tasks,
            bundles=bundles,
            defenses=run_defs_t400,
            model_name=args.primary_model,
            attacker_model=args.attacker_model,
            laplace_epsilon=1.0,
            concurrency=args.concurrency,
            task_concurrency=args.task_concurrency,
            client=client,
            attacker=attacker,
        )

        # Phase B: Rescore ALL 12 defenses on test_400 with unified metrics, heuristic, & sharp CT-PCA v2
        main_summaries = await rescore_split_checkpoints(
            split_tag="test_400",
            tasks=test400_tasks,
            bundles=bundles,
            defenses=CANONICAL_DEFENSE_NAMES,
            model_name=args.primary_model,
            attacker=attacker,
            heuristic_attacker=heur,
            concurrency=args.concurrency,
        )
        (TABLES_DIR / "rq1_test400_main_results.json").write_text(
            json.dumps(main_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (FIGURES_LATEX_DIR / "tab1_main_results.tex").write_text(
            build_latex_tab1_main(main_summaries, args.primary_model), encoding="utf-8"
        )

        # Phase C: RQ3 Spatial-IPI table on test_400
        rq3_breakdown = {
            d: compute_rq3_ipi_breakdown_for_logs(Path(main_summaries[d]["log_jsonl_path"]))
            for d in CANONICAL_DEFENSE_NAMES
            if d in main_summaries
        }
        (TABLES_DIR / "rq3_spatial_ipi_results.json").write_text(
            json.dumps(rq3_breakdown, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (FIGURES_LATEX_DIR / "tab3_spatial_ipi.tex").write_text(
            build_latex_tab3_spatial_ipi(rq3_breakdown, f"Planner: \\texttt{{{args.primary_model}}}"),
            encoding="utf-8",
        )

        # Phase D: RQ2 S4 longitudinal JSON
        s4_series = collect_s4_longitudinal_series("test_400", args.primary_model)
        (TABLES_DIR / f"rq2_s4_longitudinal__{_sanitize_filename_token(args.primary_model)}.json").write_text(
            json.dumps(s4_series, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Phase E: Core-120 across 5 models (run repaired prism_ci for all 5 models + rescore all existing baselines)
        if not args.skip_cross_model:
            cross_results: dict[str, dict[str, dict[str, Any]]] = {}
            for m_name in DEFAULT_PAPER_MODELS:
                m_conc = min(4, args.task_concurrency) if "gpt" in m_name.lower() else (
                    min(8, args.task_concurrency) if "claude" in m_name.lower() else args.task_concurrency
                )
                await execute_and_attack_split(
                    split_tag="core_120",
                    tasks=core120_tasks,
                    bundles=bundles,
                    defenses=("prism_ci",),
                    model_name=m_name,
                    attacker_model=args.attacker_model,
                    laplace_epsilon=1.0,
                    concurrency=args.concurrency,
                    task_concurrency=m_conc,
                    client=client,
                    attacker=attacker,
                )
                m_defs = CANONICAL_DEFENSE_NAMES if m_name == args.primary_model else CROSS_MODEL_DEFENSES
                m_sums = await rescore_split_checkpoints(
                    split_tag="core_120",
                    tasks=core120_tasks,
                    bundles=bundles,
                    defenses=m_defs,
                    model_name=m_name,
                    attacker=attacker,
                    heuristic_attacker=heur,
                    concurrency=args.concurrency,
                )
                cross_results[m_name] = m_sums
                (TABLES_DIR / "rq1_core120_cross_model.json").write_text(
                    json.dumps(cross_results, indent=2, ensure_ascii=False), encoding="utf-8"
                )

            (FIGURES_LATEX_DIR / "tab2_cross_model.tex").write_text(
                build_latex_tab2_cross_model(cross_results, list(DEFAULT_PAPER_MODELS), CROSS_MODEL_DEFENSES),
                encoding="utf-8",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Rescore & Incremental Run for RQ1-RQ3.")
    parser.add_argument("--primary-model", type=str, default="DeepSeek-V4.1-Flash")
    parser.add_argument("--attacker-model", type=str, default="DeepSeek-V4.1-Flash")
    parser.add_argument("--concurrency", type=int, default=18)
    parser.add_argument("--task-concurrency", type=int, default=14)
    parser.add_argument("--skip-cross-model", action="store_true")
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
