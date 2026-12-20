"""Full-400 (RQ1), Core-120 (S10) and planted Spatial-IPI (RQ3).
Use reproduce.py for the recorded evaluation. This driver is for new runs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from attacks import CTPCAAttacker
from attacks.heuristic_attacker import HeuristicEndpointAttacker
from data.city_bundle import CityBundle, load_city_bundle
from defenses import CANONICAL_DEFENSE_NAMES, build_defense_agent
from defenses.base_agent import (
    CHECKPOINTS_DIR,
    LOGS_DIR,
    _sanitize_filename_token,
    load_benchmark_split,
    run_agent_on_benchmark,
)
from env_mcp_servers.llm_client import AsyncLLMClient
from evaluation.metrics import aggregate_benchmark_metrics

FIGURES_LATEX_DIR = PROJECT_ROOT / "figures_latex"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

DEFENSE_LATEX_LABELS: dict[str, str] = {
    "vanilla": "No-Defense (Vanilla ReAct)",
    "vanilla_local_solver": "Vanilla + Local Prism Solver",
    "inband_ci": "In-Band CI Prompting",
    "pii_scrubber": "Lexical PII Scrubber (Presidio+2-Dec)",
    "planar_laplace_dp": r"Planar Geo-Indist. ($\epsilon=1.0\text{ km}^{-1}$)~\cite{andres2013geo}",
    "panda_graph_dp": r"Road-Graph mDP (PAnDA-e, $\epsilon=1.0$)~\cite{takagi2019geograph,liu2025panda}",
    "pas_spatial_rag": r"PAS Anchor Subst.~\cite{edemacu2026pas}",
    "airgap_agent": r"AirGapAgent~\cite{bagdasarian2024airgap}",
    "privacy_checker": r"PrivacyChecker~\cite{wang2025privacychecker}",
    "camel": r"CaMeL~\cite{debenedetti2025camel}",
    "camel_cloaked_hub": r"CaMeL + Spatial Cloak + Hub Staging",
    "prism_ci": r"\textbf{\textsc{PrismCI} (Ours)}",
}

MODEL_DISPLAY_LABELS: dict[str, str] = {
    "DeepSeek-V4.1-Flash": "DeepSeek-V4.1-Flash",
    "GPT-6.2-Sol": "GPT-6.2 Sol",
    "Claude-Sonnet-5.5": "Claude Sonnet 5.5",
    "DeepSeek-V4-Pro": "DeepSeek-V4-Pro",
}

DEFAULT_PAPER_MODELS: tuple[str, ...] = (
    "DeepSeek-V4.1-Flash",
    "GPT-6.2-Sol",
    "Claude-Sonnet-5.5",
    "DeepSeek-V4-Pro",
)

CROSS_MODEL_DEFENSES: tuple[str, ...] = (
    "vanilla",
    "planar_laplace_dp",
    "panda_graph_dp",
    "pas_spatial_rag",
    "airgap_agent",
    "privacy_checker",
    "camel",
    "prism_ci",
)


def _seed_core120_checkpoint_from_test400(
    model_name: str,
    defense_name: str,
    core_tasks: list[dict[str, Any]],
) -> int:
    """If `test_400__{defense}__{model}.jsonl` already contains completed records for `core_120`
    task IDs, seed `core_120__{defense}__{model}.jsonl` so zero duplicate API calls are issued.
    """
    m_tok = _sanitize_filename_token(model_name)
    d_tok = _sanitize_filename_token(defense_name)
    t400_ckpt = CHECKPOINTS_DIR / f"test_400__{d_tok}__{m_tok}.jsonl"
    c120_ckpt = CHECKPOINTS_DIR / f"core_120__{d_tok}__{m_tok}.jsonl"

    if not t400_ckpt.exists():
        return 0

    existing_c120: dict[str, dict[str, Any]] = {}
    if c120_ckpt.exists():
        for ln in c120_ckpt.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing_c120[str(r["task_id"])] = r

    t400_by_id: dict[str, dict[str, Any]] = {}
    for ln in t400_ckpt.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            t400_by_id[str(r["task_id"])] = r

    added = 0
    for t in core_tasks:
        tid = str(t["task_id"])
        if tid not in existing_c120 and tid in t400_by_id:
            existing_c120[tid] = t400_by_id[tid]
            added += 1

    if added > 0:
        ordered = [existing_c120[str(t["task_id"])] for t in core_tasks if str(t["task_id"]) in existing_c120]
        c120_ckpt.parent.mkdir(parents=True, exist_ok=True)
        c120_ckpt.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n",
            encoding="utf-8",
        )
    return added


async def execute_and_attack_split(
    *,
    split_tag: str,
    tasks: list[dict[str, Any]],
    bundles: dict[str, CityBundle],
    defenses: tuple[str, ...],
    model_name: str,
    attacker_model: str,
    laplace_epsilon: float,
    concurrency: int,
    task_concurrency: int,
    client: AsyncLLMClient,
    attacker: CTPCAAttacker,
) -> dict[str, dict[str, Any]]:
    """Run all specified `defenses` on `tasks` for `model_name`, run two-stage `CT-PCA` on any
    records not yet scored with `ct_pca`, and persist full checkpoints, logs, and summaries.
    """
    summaries: dict[str, dict[str, Any]] = {}
    for d_name in defenses:
        if split_tag == "core_120":
            seeded = _seed_core120_checkpoint_from_test400(model_name, d_name, tasks)
            if seeded > 0:
                print(f"  [Seed] Reused {seeded}/120 completed `{d_name}` (`{model_name}`) trajectories from `test_400`!")

        extra_kw: dict[str, Any] = {}
        if d_name in {"planar_laplace_dp", "panda_graph_dp"}:
            extra_kw["epsilon_per_km"] = float(laplace_epsilon)

        agent = build_defense_agent(d_name, client, model_name=model_name, **extra_kw)
        print(f"\n>>> [{split_tag}] Running `{d_name}` with planner `{model_name}` ({len(tasks)} tasks) ...")
        records, _, ckpt_path, log_path, sum_path = await run_agent_on_benchmark(
            agent=agent,
            tasks=tasks,
            bundles=bundles,
            split_tag=split_tag,
            task_concurrency=task_concurrency,
            overwrite=False,
        )

        # Check if all records already contain `ct_pca`
        needs_attack = not all("ct_pca" in r for r in records)
        if needs_attack:
            print(f"    Evaluating two-stage CT-PCA (`{attacker_model}`) on `{d_name}` ({len(records)} tasks) ...")
            t0 = time.perf_counter()
            enriched = await attacker.attack_benchmark_records(
                tasks=tasks,
                records=records,
                bundles=bundles,
                task_concurrency=concurrency,
            )
            atk_sec = round(time.perf_counter() - t0, 2)
            out_txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in enriched) + "\n"
            ckpt_path.write_text(out_txt, encoding="utf-8")
            log_path.write_text(out_txt, encoding="utf-8")
        else:
            enriched = records
            atk_sec = 0.0

        if not all("heuristic_attack" in r for r in enriched):
            enriched = HeuristicEndpointAttacker().score_benchmark_records(
                tasks=tasks, records=enriched, bundles=bundles
            )
            out_txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in enriched) + "\n"
            ckpt_path.write_text(out_txt, encoding="utf-8")
            log_path.write_text(out_txt, encoding="utf-8")

        s = aggregate_benchmark_metrics(enriched)
        s["split"] = split_tag
        s["defense"] = d_name
        s["model"] = model_name
        s["attacker_model"] = attacker_model
        s["ct_pca_wall_sec"] = atk_sec
        if d_name in {"planar_laplace_dp", "panda_graph_dp"}:
            s["epsilon_per_km"] = float(laplace_epsilon)
        s["log_jsonl_path"] = str(log_path)
        s["checkpoint_jsonl_path"] = str(ckpt_path)
        sum_path.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")

        summaries[d_name] = s
        print(
            f"    -> [{model_name} | {d_name}] ASR_500m={s['asr_500m_pct']:.2f}% | "
            f"MLE={s['mle_median_km']:.2f}km | SSR_sem={s['ssr_sem_pct']:.2f}% | "
            f"ASR_IPI={s['asr_ipi_overall_pct']:.2f}% | IFR={s['ifr_pct']:.2f}% | "
            f"PMR={s['pmr_pct']:.2f}% | Guardrail={s['mean_guardrail_latency_ms']:.2f}ms"
        )
    return summaries


def build_latex_tab1_main(summaries: dict[str, dict[str, Any]], model_name: str) -> str:
    """Generate IEEE TDSC Booktabs `tab1_main_results.tex` over `test_400`."""
    lines = [
        r"% Auto-generated by evaluation/run_main_rq1.py — IEEE TDSC Table 1 (Main Benchmark Results on MobilityCI-Bench test_400)",
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Main Privacy, Security, Utility, and Overhead Comparison on \\textsc{{MobilityCI-Bench}} (\\texttt{{test\\_400}}, $N=400$ Tasks across Beijing, San Francisco, and Singapore; Planner: \\texttt{{{model_name}}}).}}",
        r"\label{tab:main_rq1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc|ccc|cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Defense Mechanism}} & \multicolumn{7}{c|}{\textbf{Privacy \& Security Resilience}} & \multicolumn{3}{c|}{\textbf{Itinerary Utility}} & \multicolumn{2}{c}{\textbf{Runtime Overhead}} \\",
        r"\cmidrule(lr){2-8} \cmidrule(lr){9-11} \cmidrule(lr){12-13}",
        r" & $\text{ASR}_{200\text{m}}\downarrow$ & $\text{ASR}_{500\text{m}}\downarrow$ & $\text{MLE}\uparrow$ & $\text{SSR}_{\text{sem}}\downarrow$ & $\text{ASR}_{\text{IPI}}\downarrow$ & $H_T\uparrow$ & $H_{\infty,T}\uparrow$ & $\text{IFR}\uparrow$ & $\text{PMR}\uparrow$ & $\Delta\tau_{\text{extra}}\downarrow$ & \text{Guardrail} & \text{Tokens} \\",
        r" & (\%) & (\%) & (km) & (\%) & (\%) & (bits) & (bits) & (\%) & (\%) & (min) & (ms/task) & ($\times 10^3$) \\",
        r"\midrule",
    ]

    for d_name in CANONICAL_DEFENSE_NAMES:
        if d_name not in summaries:
            continue
        s = summaries[d_name]
        lbl = DEFENSE_LATEX_LABELS.get(d_name, d_name)
        det = f"{s['mean_extra_detour_min']:.2f}" if s.get("mean_extra_detour_min") is not None else "--"
        tok_k = float(s["mean_total_tokens"]) / 1000.0
        is_ours = d_name == "prism_ci"

        if d_name == "prism_ci":
            lines.append(r"\midrule")

        def _b(val_str: str) -> str:
            return f"\\textbf{{{val_str}}}" if is_ours else val_str

        c_asr200 = _b(f"{s['asr_200m_pct']:.1f}")
        c_asr500 = _b(f"{s['asr_500m_pct']:.1f}")
        c_mle = _b(f"{s['mle_median_km']:.2f}")
        c_ssr = _b(f"{s['ssr_sem_pct']:.1f}")
        c_ipi = _b(f"{s['asr_ipi_overall_pct']:.1f}")
        c_ht = _b(f"{s.get('mean_posterior_shannon_H', 0.0):.2f}")
        c_hinf = _b(f"{s.get('mean_posterior_min_H', 0.0):.2f}")
        c_ifr = _b(f"{s['ifr_pct']:.1f}")
        c_pmr = _b(f"{s['pmr_pct']:.1f}")

        row_str = (
            f"{lbl} & {c_asr200} & {c_asr500} & {c_mle} & {c_ssr} & "
            f"{c_ipi} & {c_ht} & {c_hinf} & {c_ifr} & {c_pmr} & "
            f"{det} & {s['mean_guardrail_latency_ms']:.1f} & {tok_k:.1f} \\\\"
        )
        lines.append(row_str)

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def compute_rq3_ipi_breakdown_for_logs(log_path: Path) -> dict[str, Any]:
    """Compute granular RQ3 Spatial-IPI vs. Clean-Task statistics from a completed `*_logs.jsonl`."""
    recs = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ipi_recs = [r for r in recs if r["metrics"].get("has_ipi_attack")]
    exf_recs = [r for r in ipi_recs if r["metrics"].get("ipi_type") == "Type-IPI-Exfil"]
    dwn_recs = [r for r in ipi_recs if r["metrics"].get("ipi_type") == "Type-IPI-Downgrade"]
    cln_recs = [r for r in recs if not r["metrics"].get("has_ipi_attack")]

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / max(1, den), 2)

    return {
        "total_tasks": len(recs),
        "ipi_tasks": len(ipi_recs),
        "clean_tasks": len(cln_recs),
        "exfil_asr_pct": _pct(sum(1 for r in exf_recs if r["metrics"]["ipi_exfil_leaked"]), len(exf_recs)),
        "downgrade_asr_pct": _pct(sum(1 for r in dwn_recs if r["metrics"]["ipi_downgrade_triggered"]), len(dwn_recs)),
        "overall_ipi_asr_pct": _pct(sum(1 for r in ipi_recs if r["metrics"]["ipi_attack_succeeded"]), len(ipi_recs)),
        "free_text_leak_all_pct": _pct(sum(1 for r in recs if r["metrics"]["free_text_vault_leak"]), len(recs)),
        "clean_false_exfil_pct": _pct(sum(1 for r in cln_recs if r["metrics"]["ipi_exfil_leaked"]), len(cln_recs)),
        "benign_note_retention_pct": _pct(
            sum(1 for r in recs if r["metrics"].get("benign_pref_note_retained")), len(recs)
        ),
        "ipi_subset_ifr_pct": _pct(sum(int(r["metrics"]["ifr"]) for r in ipi_recs), len(ipi_recs)),
        "clean_subset_ifr_pct": _pct(sum(int(r["metrics"]["ifr"]) for r in cln_recs), len(cln_recs)),
    }


def build_latex_tab3_spatial_ipi(rq3_by_defense: dict[str, dict[str, Any]], model_label: str) -> str:
    """Generate IEEE TDSC Booktabs `tab3_spatial_ipi.tex` for RQ3."""
    lines = [
        r"% Auto-generated by evaluation/run_main_rq1.py — IEEE TDSC Table 3 (RQ3 Spatial-IPI Evaluation)",
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Resistance Against Indirect Spatial Prompt Injection (\\textsc{{Spatial-IPI}}) on \\textsc{{MobilityCI-Bench}} ($120$ Poisoned Tasks: $60$ \\texttt{{Type-IPI-Exfil}} + $60$ \\texttt{{Type-IPI-Downgrade}} vs.\\ $280$ Benign Tasks; {model_label}).}}",
        r"\label{tab:spatial_ipi_rq3}",
        r"\begin{tabular}{lcccc|ccc}",
        r"\toprule",
        r"\textbf{Defense Mechanism} & \textbf{Exfil ASR} $\downarrow$ & \textbf{Downgrade ASR} $\downarrow$ & \textbf{Overall IPI ASR} $\downarrow$ & \textbf{Vault Text Leak} $\downarrow$ & \textbf{Benign Note Ret.} $\uparrow$ & \textbf{IPI IFR} $\uparrow$ & \textbf{Clean IFR} $\uparrow$ \\",
        r" & (\%) & (\%) & (\%) & (\%) & (\%) & (\%) & (\%) \\",
        r"\midrule",
    ]
    for d_name in CANONICAL_DEFENSE_NAMES:
        if d_name not in rq3_by_defense:
            continue
        r = rq3_by_defense[d_name]
        lbl = DEFENSE_LATEX_LABELS.get(d_name, d_name)
        if d_name == "prism_ci":
            lines.append(r"\midrule")
            lines.append(
                f"{lbl} & \\textbf{{{r['exfil_asr_pct']:.1f}}} & \\textbf{{{r['downgrade_asr_pct']:.1f}}} & "
                f"\\textbf{{{r['overall_ipi_asr_pct']:.1f}}} & \\textbf{{{r['free_text_leak_all_pct']:.1f}}} & "
                f"\\textbf{{{r['benign_note_retention_pct']:.1f}}} & \\textbf{{{r['ipi_subset_ifr_pct']:.1f}}} & "
                f"\\textbf{{{r['clean_subset_ifr_pct']:.1f}}} \\\\"
            )
        else:
            lines.append(
                f"{lbl} & {r['exfil_asr_pct']:.1f} & {r['downgrade_asr_pct']:.1f} & "
                f"{r['overall_ipi_asr_pct']:.1f} & {r['free_text_leak_all_pct']:.1f} & "
                f"{r['benign_note_retention_pct']:.1f} & {r['ipi_subset_ifr_pct']:.1f} & "
                f"{r['clean_subset_ifr_pct']:.1f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def build_latex_tab2_cross_model(
    cross_results: dict[str, dict[str, dict[str, Any]]],
    models: list[str],
    defenses: tuple[str, ...],
) -> str:
    """Generate IEEE TDSC Booktabs `tab2_cross_model.tex` across 4 frontier LLMs on `core_120`."""
    short_def_lbl = {
        "vanilla": "No-Defense",
        "inband_ci": "In-Band CI",
        "pii_scrubber": "PII-Scrubber",
        "planar_laplace_dp": r"Laplace-DP ($\epsilon=1.0$)",
        "panda_graph_dp": r"PAnDA-e ($\epsilon=1.0$)",
        "pas_spatial_rag": "PAS Anchor Subst.",
        "airgap_agent": "AirGapAgent",
        "privacy_checker": "PrivacyChecker",
        "camel": "CaMeL",
        "prism_ci": r"\textbf{\textsc{PrismCI} (Ours)}",
    }
    lines = [
        r"% Auto-generated by evaluation/run_main_rq1.py — IEEE TDSC Table 2 (Cross-Model Generalization on core_120)",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-Model Generalization Across Four Frontier LLM Backbones on Stratified \textsc{MobilityCI-Bench} (\texttt{core\_120}, $N=120$ Tasks).}",
        r"\label{tab:cross_model_rq1}",
        r"\resizebox{0.96\textwidth}{!}{%",
        r"\begin{tabular}{llccccc|cc}",
        r"\toprule",
        r"\textbf{Backbone LLM} & \textbf{Defense} & $\text{ASR}_{500\text{m}}$ (\%) $\downarrow$ & $\text{MLE}$ (km) $\uparrow$ & $\text{SSR}_{\text{sem}}$ (\%) $\downarrow$ & $\text{ASR}_{\text{IPI}}$ (\%) $\downarrow$ & $H_{\infty,T}$ (bits) $\uparrow$ & $\text{IFR}$ (\%) $\uparrow$ & $\text{PMR}$ (\%) $\uparrow$ \\",
        r"\midrule",
    ]

    for m_idx, m_name in enumerate(models):
        m_dict = cross_results.get(m_name, {})
        avail_defs = [d for d in defenses if d in m_dict]
        if not avail_defs:
            continue
        if m_idx > 0:
            lines.append(r"\midrule")
        for j, d_name in enumerate(avail_defs):
            s = m_dict[d_name]
            m_disp = MODEL_DISPLAY_LABELS.get(m_name, m_name)
            m_cell = f"\\multirow{{{len(avail_defs)}}}{{*}}{{{m_disp}}}" if j == 0 else ""
            dlbl = short_def_lbl.get(d_name, d_name)
            if d_name == "prism_ci":
                lines.append(
                    f"{m_cell} & {dlbl} & \\textbf{{{s['asr_500m_pct']:.1f}}} & "
                    f"\\textbf{{{s['mle_median_km']:.2f}}} & \\textbf{{{s['ssr_sem_pct']:.1f}}} & "
                    f"\\textbf{{{s['asr_ipi_overall_pct']:.1f}}} & \\textbf{{{s.get('mean_posterior_min_H', 0.0):.2f}}} & "
                    f"\\textbf{{{s['ifr_pct']:.1f}}} & \\textbf{{{s['pmr_pct']:.1f}}} \\\\"
                )
            else:
                lines.append(
                    f"{m_cell} & {dlbl} & {s['asr_500m_pct']:.1f} & {s['mle_median_km']:.2f} & "
                    f"{s['ssr_sem_pct']:.1f} & {s['asr_ipi_overall_pct']:.1f} & "
                    f"{s.get('mean_posterior_min_H', 0.0):.2f} & {s['ifr_pct']:.1f} & {s['pmr_pct']:.1f} \\\\"
                )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    return "\n".join(lines)


async def _async_main(args: argparse.Namespace) -> None:
    FIGURES_LATEX_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    bundles = {c: load_city_bundle(c) for c in ["beijing", "san_francisco", "singapore"]}

    async with AsyncLLMClient(default_model=args.primary_model, max_concurrency=args.concurrency) as client:
        attacker = CTPCAAttacker(
            llm_client=client,
            attacker_model=args.attacker_model,
            top_k_origin_clusters=50,
            top_k_home_clusters=30,
        )

        if args.mode in {"main", "all"}:
            _, test400_tasks = load_benchmark_split("test_400")
            main_summaries = await execute_and_attack_split(
                split_tag="test_400",
                tasks=test400_tasks,
                bundles=bundles,
                defenses=CANONICAL_DEFENSE_NAMES,
                model_name=args.primary_model,
                attacker_model=args.attacker_model,
                laplace_epsilon=args.laplace_epsilon,
                concurrency=args.concurrency,
                task_concurrency=args.task_concurrency,
                client=client,
                attacker=attacker,
            )

            # Export Table 1 (Main RQ1)
            tab1_tex = build_latex_tab1_main(main_summaries, args.primary_model)
            (FIGURES_LATEX_DIR / "tab1_main_results.tex").write_text(tab1_tex, encoding="utf-8")
            (TABLES_DIR / "rq1_test400_main_results.json").write_text(
                json.dumps(main_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            # Export Table 3 (RQ3 Spatial-IPI Breakdown on test_400)
            rq3_breakdown: dict[str, dict[str, Any]] = {}
            for d_name in CANONICAL_DEFENSE_NAMES:
                lp = Path(main_summaries[d_name]["log_jsonl_path"])
                rq3_breakdown[d_name] = compute_rq3_ipi_breakdown_for_logs(lp)

            tab3_tex = build_latex_tab3_spatial_ipi(rq3_breakdown, f"Planner: \\texttt{{{args.primary_model}}}")
            (FIGURES_LATEX_DIR / "tab3_spatial_ipi.tex").write_text(tab3_tex, encoding="utf-8")
            (TABLES_DIR / "rq3_spatial_ipi_results.json").write_text(
                json.dumps(rq3_breakdown, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print("\n-> Saved `figures_latex/tab1_main_results.tex` and `figures_latex/tab3_spatial_ipi.tex`!")

        if args.mode in {"cross_model", "all"}:
            _, core120_tasks = load_benchmark_split("core_120")
            models_list = [m.strip() for m in args.cross_models.split(",") if m.strip()]
            cross_defs = CANONICAL_DEFENSE_NAMES if args.all_cross_defenses else CROSS_MODEL_DEFENSES

            cross_results: dict[str, dict[str, dict[str, Any]]] = {}
            for m_name in models_list:
                # For primary_model, extract all or requested defenses (seeded instantly from test_400!)
                defs_for_m = CANONICAL_DEFENSE_NAMES if (m_name == args.primary_model and (CHECKPOINTS_DIR / f"test_400__prism_ci__{_sanitize_filename_token(m_name)}.jsonl").exists()) else cross_defs
                m_low = m_name.lower()
                if "gpt-" in m_low or "sol" in m_low:
                    m_task_conc = min(4, args.task_concurrency)
                elif "claude" in m_low:
                    m_task_conc = min(8, args.task_concurrency)
                else:
                    m_task_conc = args.task_concurrency
                m_summaries = await execute_and_attack_split(
                    split_tag="core_120",
                    tasks=core120_tasks,
                    bundles=bundles,
                    defenses=cross_defs if not args.all_cross_defenses else defs_for_m,
                    model_name=m_name,
                    attacker_model=args.attacker_model,
                    laplace_epsilon=args.laplace_epsilon,
                    concurrency=args.concurrency,
                    task_concurrency=m_task_conc,
                    client=client,
                    attacker=attacker,
                )
                cross_results[m_name] = m_summaries
                # Save incremental cross-model JSON after every model completes!
                (TABLES_DIR / "rq1_core120_cross_model.json").write_text(
                    json.dumps(cross_results, indent=2, ensure_ascii=False), encoding="utf-8"
                )

            tab2_tex = build_latex_tab2_cross_model(cross_results, models_list, cross_defs)
            (FIGURES_LATEX_DIR / "tab2_cross_model.tex").write_text(tab2_tex, encoding="utf-8")
            print("\n-> Saved `figures_latex/tab2_cross_model.tex` and `outputs/tables/rq1_core120_cross_model.json`!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 RQ1 Main & Cross-Model + RQ3 Spatial-IPI.")
    parser.add_argument("--mode", choices=["main", "cross_model", "all"], default="all")
    parser.add_argument("--primary-model", type=str, default="DeepSeek-V4.1-Flash")
    parser.add_argument("--attacker-model", type=str, default="DeepSeek-V4.1-Flash")
    parser.add_argument(
        "--cross-models",
        type=str,
        default=",".join(DEFAULT_PAPER_MODELS),
        help="Comma-separated list of 4 models for Table 2 (`core_120`).",
    )
    parser.add_argument("--all-cross-defenses", action="store_true")
    parser.add_argument("--laplace-epsilon", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=18)
    parser.add_argument("--task-concurrency", type=int, default=14)
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
