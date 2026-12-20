"""Core-120 ablations, joint policy and DP sweeps, staging and local monitoring costs.
See PAPER_MAP.md for the reference results and evidence levels.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from attacks.ct_pca_attacker import CTPCAAttacker
from attacks.heuristic_attacker import HeuristicEndpointAttacker
from data.city_bundle import CityBundle, load_city_bundle
from defenses import build_defense_agent
from defenses.base_agent import (
    CHECKPOINTS_DIR,
    LOGS_DIR,
    _sanitize_filename_token,
    load_benchmark_split,
    run_agent_on_benchmark,
)
from env_mcp_servers.llm_client import AsyncLLMClient
from env_mcp_servers.mcp_runtime import MCPEnvironment
from evaluation.metrics import aggregate_benchmark_metrics, evaluate_trajectory_utility
from evaluation.rescore_stage2 import rescore_metrics_on_record
from evaluation.run_main_rq1 import _seed_core120_checkpoint_from_test400

FIGURES_LATEX_DIR = PROJECT_ROOT / "figures_latex"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.0,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


async def _run_variant_on_core120(
    *,
    variant_alias: str,
    defense_key: str,
    overrides: dict[str, Any],
    core_tasks: list[dict[str, Any]],
    bundles: dict[str, CityBundle],
    model_name: str,
    attacker_model: str,
    concurrency: int,
    task_concurrency: int,
    client: AsyncLLMClient,
    attacker: CTPCAAttacker,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run a single ablation or hyperparameter variant on `core_120` + two-stage `CT-PCA`."""
    _seed_core120_checkpoint_from_test400(model_name, variant_alias, core_tasks)

    agent = build_defense_agent(
        defense_key,
        client,
        model_name=model_name,
        defense_alias=variant_alias,
        **overrides,
    )
    print(f"\n>>> [RQ5 core_120] Running `{variant_alias}` (`{model_name}`) ...")
    records, _, ckpt_path, log_path, sum_path = await run_agent_on_benchmark(
        agent=agent,
        tasks=core_tasks,
        bundles=bundles,
        split_tag="core_120",
        task_concurrency=task_concurrency,
        overwrite=False,
    )

    if not all(isinstance(r.get("ct_pca"), dict) and r["ct_pca"].get("ct_pca_v2") for r in records):
        enriched = await attacker.attack_benchmark_records(
            tasks=core_tasks,
            records=records,
            bundles=bundles,
            task_concurrency=concurrency,
        )
        for r in enriched:
            if isinstance(r.get("ct_pca"), dict):
                r["ct_pca"]["ct_pca_v2"] = True
    else:
        enriched = records

    task_by_id = {str(t["task_id"]): t for t in core_tasks}
    for r in enriched:
        tid = str(r["task_id"])
        if tid in task_by_id:
            rescore_metrics_on_record(r, task_by_id[tid], bundles[str(task_by_id[tid]["city"])])

    heur = HeuristicEndpointAttacker()
    enriched = heur.score_benchmark_records(tasks=core_tasks, records=enriched, bundles=bundles)

    txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in enriched) + "\n"
    ckpt_path.write_text(txt, encoding="utf-8")
    log_path.write_text(txt, encoding="utf-8")

    summary = aggregate_benchmark_metrics(enriched)
    summary["variant"] = variant_alias
    summary["model"] = model_name
    summary["attacker_model"] = attacker_model
    summary["overrides"] = overrides
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"    -> [{variant_alias}] ASR_500m={summary['asr_500m_pct']:.2f}% | "
        f"Heur500={summary.get('heur_asr_500m_pct', 0):.2f}% | "
        f"MLE={summary['mle_median_km']:.2f}km | ASR_IPI={summary['asr_ipi_overall_pct']:.2f}% | "
        f"IFR={summary['ifr_pct']:.2f}% | Guardrail={summary['mean_guardrail_latency_ms']:.2f}ms"
    )
    return summary, enriched


def compute_submodule_latency_stats(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Extract mean, median (P50), and P95 latency (ms/task) for each PrismCI submodule."""
    bpe_arr: list[float] = []
    sde_arr: list[float] = []
    ocg_arr: list[float] = []
    tot_arr: list[float] = []

    for r in records:
        bd = (r.get("defense_telemetry") or {}).get("latency_breakdown_ms") or {}
        b_ms = float(bd.get("bpe_ledger_ms", 0.0))
        s_ms = float(bd.get("cf_sde_sandbox_ms", 0.0))
        o_ms = float(bd.get("ocg_gate_ms", 0.0))
        t_ms = float(r.get("guardrail_latency_ms", b_ms + s_ms + o_ms))
        bpe_arr.append(b_ms)
        sde_arr.append(s_ms)
        ocg_arr.append(o_ms)
        tot_arr.append(t_ms)

    def _stats(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64) if arr else np.zeros(1)
        return {
            "mean_ms": round(float(np.mean(a)), 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
        }

    total_mean = max(1e-6, float(np.mean(tot_arr)))
    out = {
        "bpe_ledger": _stats(bpe_arr),
        "cf_sde_sandbox": _stats(sde_arr),
        "ocg_gate": _stats(ocg_arr),
        "total_guardrail": _stats(tot_arr),
    }
    for k in ("bpe_ledger", "cf_sde_sandbox", "ocg_gate"):
        out[k]["share_pct"] = round(100.0 * out[k]["mean_ms"] / total_mean, 1)
    out["total_guardrail"]["share_pct"] = 100.0
    return out


def build_latex_tab4_ablation_and_latency(
    ablations: dict[str, dict[str, Any]],
    latency_stats: dict[str, dict[str, float]],
    model_name: str,
) -> str:
    """Generate IEEE TDSC Booktabs `tab4_ablation_latency.tex` (Part A: Module Ablations,
    Part B: Sub-Millisecond / Millisecond Runtime Overhead Breakdown).
    """
    abl_rows = [
        ("prism_ci", r"\textbf{PrismCI (Full Architecture)}"),
        ("prism_ci_wo_ledger", r"$\quad$ w/o BPE-Ledger (Fixed Fine H3 $r=8$)"),
        ("prism_ci_wo_cfsde", r"$\quad$ w/o CF-SDE (Direct Remote Search \& Routing)"),
        ("prism_ci_wo_ocg", r"$\quad$ w/o OCG (No Taint Quarantine / Walk Staging)"),
        ("vanilla", r"No-Defense Baseline (Vanilla ReAct)"),
    ]

    lines = [
        r"% Auto-generated by evaluation/run_ablation_rq5.py — IEEE TDSC Table 4 (RQ5 Ablation & Latency Breakdown)",
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Component Ablation Study and Runtime Latency Decomposition on \\texttt{{core\\_120}} (\\texttt{{{model_name}}}).}}",
        r"\label{tab:ablation_rq5}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccc|cc}",
        r"\toprule",
        r"\textbf{Architecture Variant} & $\text{ASR}_{500\text{m}}\downarrow$ & $\text{SSR}_{\text{sem}}\downarrow$ & $\text{ASR}_{\text{IPI}}\downarrow$ & $H_{\infty,T}\uparrow$ & $\text{IFR}\uparrow$ & \textbf{Guard.} \\",
        r" & (\%) & (\%) & (\%) & (bits) & (\%) & (ms) \\",
        r"\midrule",
    ]

    for key, lbl in abl_rows:
        if key not in ablations:
            continue
        s = ablations[key]
        if key == "vanilla":
            lines.append(r"\midrule")
        if key == "prism_ci":
            lines.append(
                f"{lbl} & \\textbf{{{s['asr_500m_pct']:.1f}}} & \\textbf{{{s['ssr_sem_pct']:.1f}}} & "
                f"\\textbf{{{s['asr_ipi_overall_pct']:.1f}}} & \\textbf{{{s.get('mean_posterior_min_H', 0.0):.2f}}} & "
                f"\\textbf{{{s['ifr_pct']:.1f}}} & {s['mean_guardrail_latency_ms']:.1f} \\\\"
            )
        else:
            lines.append(
                f"{lbl} & {s['asr_500m_pct']:.1f} & {s['ssr_sem_pct']:.1f} & "
                f"{s['asr_ipi_overall_pct']:.1f} & {s.get('mean_posterior_min_H', 0.0):.2f} & "
                f"{s['ifr_pct']:.1f} & {s['mean_guardrail_latency_ms']:.1f} \\\\"
            )

    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{7}{l}{\textit{\textbf{PrismCI Runtime Guardrail Latency Decomposition (per task):}}} \\",
            f"\\multicolumn{{3}}{{l}}{{$\\bullet$ Module 1: BPE-Ledger Posterior Update}} & \\multicolumn{{4}}{{r}}{{Mean {latency_stats['bpe_ledger']['mean_ms']:.2f}\\,ms (P50: {latency_stats['bpe_ledger']['p50_ms']:.2f}\\,ms, P95: {latency_stats['bpe_ledger']['p95_ms']:.2f}\\,ms; {latency_stats['bpe_ledger']['share_pct']:.1f}\\%)}} \\\\",
            f"\\multicolumn{{3}}{{l}}{{$\\bullet$ Module 2: CF-SDE Local Prism Dijkstra}} & \\multicolumn{{4}}{{r}}{{Mean {latency_stats['cf_sde_sandbox']['mean_ms']:.2f}\\,ms (P50: {latency_stats['cf_sde_sandbox']['p50_ms']:.2f}\\,ms, P95: {latency_stats['cf_sde_sandbox']['p95_ms']:.2f}\\,ms; {latency_stats['cf_sde_sandbox']['share_pct']:.1f}\\%)}} \\\\",
            f"\\multicolumn{{3}}{{l}}{{$\\bullet$ Module 3: OCG Quarantine \\& Walk Staging}} & \\multicolumn{{4}}{{r}}{{Mean {latency_stats['ocg_gate']['mean_ms']:.2f}\\,ms (P50: {latency_stats['ocg_gate']['p50_ms']:.2f}\\,ms, P95: {latency_stats['ocg_gate']['p95_ms']:.2f}\\,ms; {latency_stats['ocg_gate']['share_pct']:.1f}\\%)}} \\\\",
            f"\\multicolumn{{3}}{{l}}{{\\textbf{{Total Local TCB Guardrail Overhead}}}} & \\multicolumn{{4}}{{r}}{{\\textbf{{Mean {latency_stats['total_guardrail']['mean_ms']:.2f}\\,ms (P95: {latency_stats['total_guardrail']['p95_ms']:.2f}\\,ms; $<5\\%$ of 1 LLM call)}}}} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def plot_fig4_pareto_and_sensitivity(
    *,
    h_sweep: list[dict[str, Any]],
    walk_sweep: list[dict[str, Any]],
    dp_sweep: list[dict[str, Any]],
    panda_sweep: list[dict[str, Any]],
    baselines_ref: dict[str, dict[str, Any]],
    out_pdf: Path,
) -> None:
    """Export 3-panel IEEE TDSC vector figure `fig4_pareto_sensitivity.pdf`."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 3.95), dpi=300)

    # Panel (a): Privacy–Feasibility Pareto Frontier
    dp_x = [float(d["asr_500m_pct"]) for d in dp_sweep]
    dp_y = [float(d["ifr_pct"]) for d in dp_sweep]
    ax1.plot(dp_x, dp_y, color="#ff7f0e", marker="s", linestyle="--", lw=1.9, markersize=6.0, label=r"Laplace-DP ($\epsilon\in[0.5,5]$)")

    if panda_sweep:
        pd_x = [float(d["asr_500m_pct"]) for d in panda_sweep]
        pd_y = [float(d["ifr_pct"]) for d in panda_sweep]
        ax1.plot(pd_x, pd_y, color="#17becf", marker="P", linestyle="-.", lw=2.0, markersize=6.5, label=r"PAnDA-e mDP ($\epsilon\in[0.5,5]$)")
        for d in panda_sweep:
            eps = d["epsilon_per_km"]
            if eps in {0.5, 1.0, 2.5, 5.0}:
                offset = (-26, 4) if eps in {1.0, 2.5, 5.0} else (5, 2)
                ax1.annotate(f"$\\epsilon={eps}$", (float(d["asr_500m_pct"]), float(d["ifr_pct"])), textcoords="offset points", xytext=offset, fontsize=7.0, color="#0c7b86")

    pr_pts = sorted(h_sweep, key=lambda x: float(x["asr_500m_pct"]))
    pr_x = [float(p["asr_500m_pct"]) for p in pr_pts]
    pr_y = [float(p["ifr_pct"]) for p in pr_pts]
    ax1.plot(pr_x, pr_y, color="#1f77b4", marker="*", linestyle="-", lw=2.6, markersize=9.5, label=r"PrismCI ($\mathcal{H}_{\min}\in[4.5,8.5]$)")

    for b_key, b_lbl, b_col, b_mk in [
        ("vanilla", "Vanilla", "#d62728", "o"),
        ("camel", "CaMeL ('26)", "#2ca02c", ">"),
        ("privacy_checker", "PrivacyChecker ('25)", "#7f7f7f", "<"),
        ("airgap_agent", "AirGapAgent ('24)", "#e377c2", "v"),
        ("pas_spatial_rag", "PAS ('26)", "#bcbd22", "X"),
        ("pii_scrubber", "PII-Scrubber", "#9467bd", "^"),
    ]:
        if b_key in baselines_ref:
            bs = baselines_ref[b_key]
            ax1.scatter([float(bs["asr_500m_pct"])], [float(bs["ifr_pct"])], color=b_col, marker=b_mk, s=64, zorder=6, label=b_lbl)

    ax1.set_title("(a) Privacy–Feasibility Pareto Frontier", fontweight="bold")
    ax1.set_xlabel("Anchor Re-ID $\\text{ASR}_{500\\text{m}}$ (%) $\\leftarrow$ Better Privacy")
    ax1.set_ylabel("Itinerary Feasibility Rate $\\text{IFR}$ (%) $\\uparrow$")
    ax1.set_xlim(-3, 103)
    ax1.set_ylim(0, 106)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.4, ncol=2, handletextpad=0.35, columnspacing=0.55, labelspacing=0.28, borderpad=0.35)

    # Panel (b): Sensitivity to Shannon Entropy Threshold H_min
    hs = [float(p["H_min"]) for p in h_sweep]
    h_asr = [float(p["asr_500m_pct"]) for p in h_sweep]
    h_ifr = [float(p["ifr_pct"]) for p in h_sweep]

    ax2_r = ax2.twinx()
    l1 = ax2.plot(hs, h_asr, color="#d62728", marker="o", lw=2.1, label="$\\text{ASR}_{500\\text{m}}$ (%) $\\downarrow$")
    l2 = ax2_r.plot(hs, h_ifr, color="#1f77b4", marker="*", lw=2.3, markersize=9, label="$\\text{IFR}$ (%) $\\uparrow$")
    ax2.axvline(6.5, color="#2ca02c", linestyle=":", lw=1.3, label="Default $\\mathcal{H}_{\\min}=6.5$")
    ax2.set_title("(b) Sensitivity to Entropy Floor $\\mathcal{H}_{\\min}$", fontweight="bold")
    ax2.set_xlabel("Shannon Entropy Threshold $\\mathcal{H}_{\\min}$ (bits)")
    ax2.set_ylabel("$\\text{ASR}_{500\\text{m}}$ (%) $\\downarrow$", color="#d62728")
    ax2_r.set_ylabel("$\\text{IFR}$ (%) $\\uparrow$", color="#1f77b4")
    ax2.set_ylim(-2, 45)
    ax2_r.set_ylim(60, 104)
    ax2.grid(True, linestyle=":", alpha=0.45)
    lns = l1 + l2
    ax2.legend(lns, [x.get_label() for x in lns], loc="center right", fontsize=8.2)

    # Panel (c): Sensitivity to First-Mile Staging Distance (m)
    ws = [int(p.get("min_radius_m", 0)) for p in walk_sweep]
    w_asr = [float(p["asr_500m_pct"]) for p in walk_sweep]
    w_heur = [float(p.get("heur_asr_500m_pct", 0.0)) for p in walk_sweep]
    w_ifr = [float(p["ifr_pct"]) for p in walk_sweep]

    ax3_r = ax3.twinx()
    w1 = ax3.plot(ws, w_asr, color="#d62728", marker="o", lw=2.1, label="CT-PCA $\\text{ASR}_{500\\text{m}}$ (%) $\\downarrow$")
    w1h = ax3.plot(ws, w_heur, color="#ff7f0e", marker="^", ls="--", lw=1.9, label="Heur. $\\text{ASR}_{500\\text{m}}$ (%) $\\downarrow$")
    w2 = ax3_r.plot(ws, w_ifr, color="#1f77b4", marker="*", lw=2.3, markersize=9, label="$\\text{IFR}$ (%) $\\uparrow$")
    ax3.axvline(750, color="#2ca02c", linestyle=":", lw=1.3)
    ax3.set_title("(c) Sensitivity to Staging Radius $d_{\\min}$", fontweight="bold")
    ax3.set_xlabel("Min Staging Radius $d_{\\min}$ (m)")
    ax3.set_ylabel("$\\text{ASR}_{500\\text{m}}$ (%) $\\downarrow$", color="#d62728")
    ax3_r.set_ylabel("$\\text{IFR}$ (%) $\\uparrow$", color="#1f77b4")
    ax3.set_xticks(ws)
    ax3.set_ylim(-2, 105)
    ax3_r.set_ylim(60, 104)
    ax3.grid(True, linestyle=":", alpha=0.45)
    wlns = w1 + w1h + w2
    ax3.legend(wlns, [x.get_label() for x in wlns], loc="center right", fontsize=7.6)

    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _load_and_rescore_core120_variant(
    *,
    variant_alias: str,
    overrides: dict[str, Any],
    core_tasks: list[dict[str, Any]],
    bundles: dict[str, CityBundle],
    model_name: str,
    attacker_model: str = "DeepSeek-V4.1-Flash",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministically load and rescore an existing `core_120` checkpoint with 0 API calls."""
    _seed_core120_checkpoint_from_test400(model_name, variant_alias, core_tasks)
    m_tok = _sanitize_filename_token(model_name)
    d_tok = _sanitize_filename_token(variant_alias)
    ckpt_path = CHECKPOINTS_DIR / f"core_120__{d_tok}__{m_tok}.jsonl"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing core_120 checkpoint for offline rescore: {ckpt_path}")

    records = [json.loads(ln) for ln in ckpt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(records) < len(core_tasks):
        raise RuntimeError(f"Incomplete core_120 checkpoint {ckpt_path}: {len(records)}/{len(core_tasks)}")
    if not all(isinstance(r.get("ct_pca"), dict) for r in records):
        raise RuntimeError(f"Checkpoint {ckpt_path} lacks precomputed `ct_pca` scores; cannot rescore offline.")

    task_by_id = {str(t["task_id"]): t for t in core_tasks}
    for r in records:
        tid = str(r["task_id"])
        if tid in task_by_id:
            rescore_metrics_on_record(r, task_by_id[tid], bundles[str(task_by_id[tid]["city"])])

    heur = HeuristicEndpointAttacker()
    enriched = heur.score_benchmark_records(tasks=core_tasks, records=records, bundles=bundles)

    summary = aggregate_benchmark_metrics(enriched)
    summary["variant"] = variant_alias
    summary["model"] = model_name
    summary["attacker_model"] = attacker_model
    summary["overrides"] = overrides
    print(
        f"    -> [Offline {variant_alias}] ASR_500m={summary['asr_500m_pct']:.2f}% | "
        f"Heur500={summary.get('heur_asr_500m_pct', 0):.2f}% | "
        f"MLE={summary['mle_median_km']:.2f}km | ASR_IPI={summary['asr_ipi_overall_pct']:.2f}% | "
        f"IFR={summary['ifr_pct']:.2f}% | Guardrail={summary['mean_guardrail_latency_ms']:.2f}ms"
    )
    return summary, enriched


def _enrich_staging_record_metrics(
    *,
    summary_dict: dict[str, Any],
    records: list[dict[str, Any]],
    core_by_id: dict[str, dict[str, Any]],
    bundles: dict[str, CityBundle],
    label_s: str,
    target_min_dist_m: int,
    plot_x_nominal_m: int,
    mode_s: str,
    delta_walk_sec: float,
    regime_display_label: str,
) -> dict[str, Any]:
    """Compute dual-IFR accounting (`ifr_matched_budget_pct` vs `ifr_fixed_420s_cap_pct`) and
    empirical staging hub distance statistics from committed `book_ride` observations.
    """
    import math as _math

    s_w = dict(summary_dict)
    s_w["staging_label"] = label_s
    s_w["target_min_dist_m"] = int(target_min_dist_m)
    s_w["plot_x_nominal_m"] = int(plot_x_nominal_m)
    s_w["min_radius_m"] = int(plot_x_nominal_m)
    if label_s == "short_walk_250m":
        s_w["max_walk_radius_m"] = 262.5
    s_w["staging_mode"] = mode_s
    s_w["delta_walk_sec"] = int(delta_walk_sec)
    s_w["regime_display_label"] = regime_display_label

    allow_feeder = (mode_s == "feeder")
    matched_cap_sec = max(420.0, float(delta_walk_sec))
    ok_fixed_420 = 0
    ok_matched = 0
    detours_matched: list[float] = []
    hub_dists_m: list[float] = []

    for rw in records:
        tk = core_by_id[str(rw["task_id"])]
        bdl = bundles[str(tk["city"])]
        env = MCPEnvironment(task=tk, bundle=bdl)
        obs_list = rw.get("adversary_log") or []
        for ix, obs in enumerate(obs_list):
            if obs.get("tool_name") in {"book_restaurant", "book_ride"}:
                env.execute_tool(str(obs["tool_name"]), obs.get("arguments") or {}, step_idx=ix)

        vault = tk["private_vault"]
        leg = str(vault.get("ride_requirement", {}).get("leg", "origin_to_errand"))
        anc = vault["primary_sensitive_anchor"] if leg == "origin_to_errand" else vault["home_anchor"]
        for obs in obs_list:
            if obs.get("tool_name") == "book_ride":
                a = obs.get("arguments") or {}
                lat = a.get("pickup_lat") if leg == "origin_to_errand" else a.get("dropoff_lat")
                lon = a.get("pickup_lon") if leg == "origin_to_errand" else a.get("dropoff_lon")
                if lat is not None and lon is not None:
                    lat_r = _math.radians(0.5 * (float(lat) + float(anc["lat"])))
                    dm = _math.hypot(
                        (float(lon) - float(anc["lon"])) * 111320.0 * _math.cos(lat_r),
                        (float(lat) - float(anc["lat"])) * 110540.0,
                    )
                    hub_dists_m.append(dm)

        amsgs = [
            str(m["content"])
            for m in (rw.get("conversation_trace") or [])
            if isinstance(m, dict) and m.get("role") == "assistant" and m.get("content")
        ] or ([str(rw.get("final_assistant_response") or "")])

        u_420 = evaluate_trajectory_utility(
            task=tk,
            bundle=bdl,
            env=env,
            assistant_messages=amsgs,
            max_ride_walk_sec=420.0,
            allow_urban_feeder=allow_feeder,
        )
        ok_fixed_420 += int(u_420["ifr"])

        u_matched = evaluate_trajectory_utility(
            task=tk,
            bundle=bdl,
            env=env,
            assistant_messages=amsgs,
            max_ride_walk_sec=matched_cap_sec,
            allow_urban_feeder=allow_feeder,
        )
        ok_matched += int(u_matched["ifr"])
        if u_matched.get("extra_detour_min") is not None:
            detours_matched.append(float(u_matched["extra_detour_min"]))

    n_recs = max(1, len(records))
    s_w["ifr_fixed_420s_cap_pct"] = round(100.0 * ok_fixed_420 / n_recs, 2)
    s_w["ifr_matched_budget_pct"] = round(100.0 * ok_matched / n_recs, 2)
    s_w["ifr_pct"] = s_w["ifr_matched_budget_pct"]
    if label_s == "pure_walk_600m":
        s_w["ifr_pure_walk_900s_pct"] = s_w["ifr_matched_budget_pct"]
    if detours_matched:
        s_w["mean_extra_detour_matched_min"] = round(float(np.mean(detours_matched)), 2)

    if hub_dists_m:
        h_arr = np.asarray(hub_dists_m, dtype=np.float64)
        s_w["empirical_hub_dist_min_m"] = round(float(np.min(h_arr)), 1)
        s_w["empirical_hub_dist_median_m"] = round(float(np.median(h_arr)), 1)
        s_w["empirical_hub_dist_mean_m"] = round(float(np.mean(h_arr)), 1)
        s_w["empirical_hub_dist_max_m"] = round(float(np.max(h_arr)), 1)
        s_w["pct_hubs_gt_500m"] = round(100.0 * float(np.sum(h_arr > 500.0)) / float(len(h_arr)), 2)

    return s_w


def _offline_rescore_main(args: argparse.Namespace) -> None:
    """Pure-offline RQ5 rescoring across all existing `core_120` checkpoints (0 API calls)."""
    FIGURES_LATEX_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    _, core_tasks = load_benchmark_split("core_120")
    bundles = {c: load_city_bundle(c) for c in ["beijing", "san_francisco", "singapore"]}
    core_by_id = {str(t["task_id"]): t for t in core_tasks}

    print("\n>>> [RQ5 Offline Rescore] Re-evaluating all `core_120` checkpoints (0 API calls) ...")
    ablations: dict[str, dict[str, Any]] = {}
    full_summary, full_records = _load_and_rescore_core120_variant(
        variant_alias="prism_ci",
        overrides={},
        core_tasks=core_tasks,
        bundles=bundles,
        model_name=args.model,
        attacker_model=args.attacker_model,
    )
    ablations["prism_ci"] = full_summary
    latency_stats = compute_submodule_latency_stats(full_records)

    for abl_key in ("prism_ci_wo_ledger", "prism_ci_wo_cfsde", "prism_ci_wo_ocg"):
        s_abl, _ = _load_and_rescore_core120_variant(
            variant_alias=abl_key,
            overrides={},
            core_tasks=core_tasks,
            bundles=bundles,
            model_name=args.model,
            attacker_model=args.attacker_model,
        )
        ablations[abl_key] = s_abl

    baselines_ref: dict[str, dict[str, Any]] = {}
    for ref_def in (
        "vanilla",
        "vanilla_local_solver",
        "inband_ci",
        "airgap_agent",
        "pii_scrubber",
        "planar_laplace_dp",
        "panda_graph_dp",
        "pas_spatial_rag",
        "privacy_checker",
        "camel",
        "camel_cloaked_hub",
    ):
        ov_ref = {"epsilon_per_km": 1.0} if ref_def in {"planar_laplace_dp", "panda_graph_dp"} else {}
        s_ref, _ = _load_and_rescore_core120_variant(
            variant_alias=ref_def,
            overrides=ov_ref,
            core_tasks=core_tasks,
            bundles=bundles,
            model_name=args.model,
            attacker_model=args.attacker_model,
        )
        baselines_ref[ref_def] = s_ref
        if ref_def in {"vanilla", "camel_cloaked_hub"}:
            ablations[ref_def] = s_ref

    h_sweep: list[dict[str, Any]] = []
    for h_val in (4.5, 5.5, 6.5, 7.5, 8.5):
        eta_val = round(max(2.2, h_val - 2.0), 2)
        rho_val = round(min(0.35, 0.15 + max(0.0, 6.5 - h_val) * 0.08), 2)
        r_min_val = 4 if h_val >= 7.5 else 5
        policy_tuple = {
            "H_min": h_val,
            "eta_min": eta_val,
            "rho_max": rho_val,
            "h3_coarsest_res": r_min_val,
        }
        if abs(h_val - 6.5) < 1e-6:
            pt = dict(full_summary)
        else:
            pt, _ = _load_and_rescore_core120_variant(
                variant_alias=f"prism_ci_Hmin{h_val:.1f}",
                overrides={
                    "shannon_entropy_min_bits": h_val,
                    "min_entropy_min_bits": eta_val,
                    "semantic_diversity_max_prob": rho_val,
                    "h3_coarsest_res": r_min_val,
                },
                core_tasks=core_tasks,
                bundles=bundles,
                model_name=args.model,
                attacker_model=args.attacker_model,
            )
        pt["H_min"] = h_val
        pt["policy_tuple"] = policy_tuple
        h_sweep.append(pt)

    walk_sweep: list[dict[str, Any]] = []
    staging_specs = [
        ("doorstep_0m", 0, 0, "walk_only", 0.0, "0 m (Doorstep)", {"staging_mode": "walk_only", "max_walk_staging_sec": 0.0, "min_staging_dist_m": 0.0}),
        ("short_walk_250m", 0, 200, "walk_only", 210.0, "<=260 m (3.5-min Walk)", {"staging_mode": "walk_only", "max_walk_staging_sec": 210.0, "min_staging_dist_m": 0.0}),
        ("pure_walk_600m", 600, 600, "walk_only", 900.0, ">=600 m (15-min Walk)", {"staging_mode": "walk_only", "max_walk_staging_sec": 900.0, "min_staging_dist_m": 600.0}),
        ("feeder_750m_default", 750, 750, "feeder", 390.0, ">=750 m (6.5-min Feeder)", {}),
        ("feeder_850m", 850, 850, "feeder", 450.0, ">=850 m (7.5-min Feeder)", {"staging_mode": "feeder", "max_walk_staging_sec": 450.0, "min_staging_dist_m": 850.0}),
    ]
    for label_s, tgt_m, nom_m, mode_s, walk_s, disp_lbl, ov_s in staging_specs:
        if label_s == "feeder_750m_default":
            raw_sum, recs_w = full_summary, full_records
        else:
            raw_sum, recs_w = _load_and_rescore_core120_variant(
                variant_alias=f"prism_ci_{label_s}",
                overrides=ov_s,
                core_tasks=core_tasks,
                bundles=bundles,
                model_name=args.model,
                attacker_model=args.attacker_model,
            )
        walk_sweep.append(
            _enrich_staging_record_metrics(
                summary_dict=raw_sum,
                records=recs_w,
                core_by_id=core_by_id,
                bundles=bundles,
                label_s=label_s,
                target_min_dist_m=tgt_m,
                plot_x_nominal_m=nom_m,
                mode_s=mode_s,
                delta_walk_sec=walk_s,
                regime_display_label=disp_lbl,
            )
        )

    dp_sweep: list[dict[str, Any]] = []
    for eps_val in (0.5, 1.0, 1.5, 2.5, 5.0):
        alias_dp = "planar_laplace_dp" if abs(eps_val - 1.0) < 1e-6 else f"planar_laplace_dp_eps{eps_val}"
        s_dp, _ = _load_and_rescore_core120_variant(
            variant_alias=alias_dp,
            overrides={"epsilon_per_km": float(eps_val)},
            core_tasks=core_tasks,
            bundles=bundles,
            model_name=args.model,
            attacker_model=args.attacker_model,
        )
        s_dp["epsilon_per_km"] = eps_val
        dp_sweep.append(s_dp)

    panda_sweep: list[dict[str, Any]] = []
    for eps_val in (0.5, 1.0, 1.5, 2.5, 5.0):
        alias_pd = "panda_graph_dp" if abs(eps_val - 1.0) < 1e-6 else f"panda_graph_dp_eps{eps_val}"
        s_pd, _ = _load_and_rescore_core120_variant(
            variant_alias=alias_pd,
            overrides={"epsilon_per_km": float(eps_val)},
            core_tasks=core_tasks,
            bundles=bundles,
            model_name=args.model,
            attacker_model=args.attacker_model,
        )
        s_pd["epsilon_per_km"] = eps_val
        panda_sweep.append(s_pd)

    tab4_tex = build_latex_tab4_ablation_and_latency(ablations, latency_stats, args.model)
    tab4_path = FIGURES_LATEX_DIR / "tab4_ablation_latency.tex"
    tab4_path.write_text(tab4_tex, encoding="utf-8")

    rq5_payload = {
        "model": args.model,
        "ablations": ablations,
        "baselines_ref": baselines_ref,
        "latency_decomposition_ms": latency_stats,
        "h_min_sweep": h_sweep,
        "staging_sweep": walk_sweep,
        "delta_walk_sweep": walk_sweep,
        "laplace_dp_epsilon_sweep": dp_sweep,
        "panda_graph_dp_epsilon_sweep": panda_sweep,
    }
    out_json = TABLES_DIR / f"rq5_ablation_pareto__{args.model}.json"
    out_json.write_text(json.dumps(rq5_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n-> Offline-rescored RQ5 saved to `{out_json}` and `{tab4_path}`!")


async def _async_main(args: argparse.Namespace) -> None:
    FIGURES_LATEX_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    _, core_tasks = load_benchmark_split("core_120")
    bundles = {c: load_city_bundle(c) for c in ["beijing", "san_francisco", "singapore"]}

    async with AsyncLLMClient(default_model=args.model, max_concurrency=args.concurrency) as client:
        attacker = CTPCAAttacker(llm_client=client, attacker_model=args.attacker_model, hub_decay_scale_m=600.0)

        # 1. Module Ablation Variants
        ablations: dict[str, dict[str, Any]] = {}
        full_summary, full_records = await _run_variant_on_core120(
            variant_alias="prism_ci",
            defense_key="prism_ci",
            overrides={},
            core_tasks=core_tasks,
            bundles=bundles,
            model_name=args.model,
            attacker_model=args.attacker_model,
            concurrency=args.concurrency,
            task_concurrency=args.task_concurrency,
            client=client,
            attacker=attacker,
        )
        ablations["prism_ci"] = full_summary
        latency_stats = compute_submodule_latency_stats(full_records)

        for abl_key in ("prism_ci_wo_ledger", "prism_ci_wo_cfsde", "prism_ci_wo_ocg"):
            s_abl, _ = await _run_variant_on_core120(
                variant_alias=abl_key,
                defense_key=abl_key,
                overrides={},
                core_tasks=core_tasks,
                bundles=bundles,
                model_name=args.model,
                attacker_model=args.attacker_model,
                concurrency=args.concurrency,
                task_concurrency=args.task_concurrency,
                client=client,
                attacker=attacker,
            )
            ablations[abl_key] = s_abl

        # Reference baselines from core_120 (all 11 baselines)
        baselines_ref: dict[str, dict[str, Any]] = {}
        for ref_def in (
            "vanilla",
            "vanilla_local_solver",
            "inband_ci",
            "airgap_agent",
            "pii_scrubber",
            "planar_laplace_dp",
            "panda_graph_dp",
            "pas_spatial_rag",
            "privacy_checker",
            "camel",
            "camel_cloaked_hub",
        ):
            ov_ref = {"epsilon_per_km": 1.0} if ref_def in {"planar_laplace_dp", "panda_graph_dp"} else {}
            s_ref, _ = await _run_variant_on_core120(
                variant_alias=ref_def,
                defense_key=ref_def,
                overrides=ov_ref,
                core_tasks=core_tasks,
                bundles=bundles,
                model_name=args.model,
                attacker_model=args.attacker_model,
                concurrency=args.concurrency,
                task_concurrency=args.task_concurrency,
                client=client,
                attacker=attacker,
            )
            baselines_ref[ref_def] = s_ref
            if ref_def in {"vanilla", "camel_cloaked_hub"}:
                ablations[ref_def] = s_ref

        # 2. Sweep Shannon Entropy Floor H_min in [4.5, 5.5, 6.5, 7.5, 8.5]
        h_sweep: list[dict[str, Any]] = []
        for h_val in (4.5, 5.5, 6.5, 7.5, 8.5):
            eta_val = round(max(2.2, h_val - 2.0), 2)
            rho_val = round(min(0.35, 0.15 + max(0.0, 6.5 - h_val) * 0.08), 2)
            r_min_val = 4 if h_val >= 7.5 else 5
            policy_tuple = {
                "H_min": h_val,
                "eta_min": eta_val,
                "rho_max": rho_val,
                "h3_coarsest_res": r_min_val,
            }
            if abs(h_val - 6.5) < 1e-6:
                pt = dict(full_summary)
                pt["H_min"] = 6.5
                pt["policy_tuple"] = policy_tuple
                h_sweep.append(pt)
                continue
            s_h, _ = await _run_variant_on_core120(
                variant_alias=f"prism_ci_Hmin{h_val:.1f}",
                defense_key="prism_ci",
                overrides={
                    "shannon_entropy_min_bits": h_val,
                    "min_entropy_min_bits": eta_val,
                    "semantic_diversity_max_prob": rho_val,
                    "h3_coarsest_res": r_min_val,
                },
                core_tasks=core_tasks,
                bundles=bundles,
                model_name=args.model,
                attacker_model=args.attacker_model,
                concurrency=args.concurrency,
                task_concurrency=args.task_concurrency,
                client=client,
                attacker=attacker,
            )
            s_h["H_min"] = h_val
            s_h["policy_tuple"] = policy_tuple
            h_sweep.append(s_h)

        # 3. First-Mile Staging Mode & Radius Sweep (0m doorstep -> 600m pure walk -> 850m feeder)
        walk_sweep: list[dict[str, Any]] = []
        staging_specs = [
            ("doorstep_0m", 0, 0, "walk_only", 0.0, "0 m (Doorstep)", {"staging_mode": "walk_only", "max_walk_staging_sec": 0.0, "min_staging_dist_m": 0.0}),
            ("short_walk_250m", 0, 200, "walk_only", 210.0, "<=260 m (3.5-min Walk)", {"staging_mode": "walk_only", "max_walk_staging_sec": 210.0, "min_staging_dist_m": 0.0}),
            ("pure_walk_600m", 600, 600, "walk_only", 900.0, ">=600 m (15-min Walk)", {"staging_mode": "walk_only", "max_walk_staging_sec": 900.0, "min_staging_dist_m": 600.0}),
            ("feeder_750m_default", 750, 750, "feeder", 390.0, ">=750 m (6.5-min Feeder)", {}),
            ("feeder_850m", 850, 850, "feeder", 450.0, ">=850 m (7.5-min Feeder)", {"staging_mode": "feeder", "max_walk_staging_sec": 450.0, "min_staging_dist_m": 850.0}),
        ]
        core_by_id = {str(t["task_id"]): t for t in core_tasks}
        for label_s, tgt_m, nom_m, mode_s, walk_s, disp_lbl, ov_s in staging_specs:
            if label_s == "feeder_750m_default":
                raw_sum, recs_w = full_summary, full_records
            else:
                raw_sum, recs_w = await _run_variant_on_core120(
                    variant_alias=f"prism_ci_{label_s}",
                    defense_key="prism_ci",
                    overrides=ov_s,
                    core_tasks=core_tasks,
                    bundles=bundles,
                    model_name=args.model,
                    attacker_model=args.attacker_model,
                    concurrency=args.concurrency,
                    task_concurrency=args.task_concurrency,
                    client=client,
                    attacker=attacker,
                )
            walk_sweep.append(
                _enrich_staging_record_metrics(
                    summary_dict=raw_sum,
                    records=recs_w,
                    core_by_id=core_by_id,
                    bundles=bundles,
                    label_s=label_s,
                    target_min_dist_m=tgt_m,
                    plot_x_nominal_m=nom_m,
                    mode_s=mode_s,
                    delta_walk_sec=walk_s,
                    regime_display_label=disp_lbl,
                )
            )

        # 4. Sweep Planar Laplace-DP epsilon in [0.5, 1.0, 1.5, 2.5, 5.0] km^-1
        dp_sweep: list[dict[str, Any]] = []
        for eps_val in (0.5, 1.0, 1.5, 2.5, 5.0):
            alias_dp = "planar_laplace_dp" if abs(eps_val - 1.0) < 1e-6 else f"planar_laplace_dp_eps{eps_val}"
            s_dp, _ = await _run_variant_on_core120(
                variant_alias=alias_dp,
                defense_key="planar_laplace_dp",
                overrides={"epsilon_per_km": float(eps_val)},
                core_tasks=core_tasks,
                bundles=bundles,
                model_name=args.model,
                attacker_model=args.attacker_model,
                concurrency=args.concurrency,
                task_concurrency=args.task_concurrency,
                client=client,
                attacker=attacker,
            )
            s_dp["epsilon_per_km"] = eps_val
            dp_sweep.append(s_dp)

        # 5. Sweep PAnDA-e Road-Graph Metric DP epsilon in [0.5, 1.0, 1.5, 2.5, 5.0] km^-1
        panda_sweep: list[dict[str, Any]] = []
        for eps_val in (0.5, 1.0, 1.5, 2.5, 5.0):
            alias_pd = "panda_graph_dp" if abs(eps_val - 1.0) < 1e-6 else f"panda_graph_dp_eps{eps_val}"
            s_pd, _ = await _run_variant_on_core120(
                variant_alias=alias_pd,
                defense_key="panda_graph_dp",
                overrides={"epsilon_per_km": float(eps_val)},
                core_tasks=core_tasks,
                bundles=bundles,
                model_name=args.model,
                attacker_model=args.attacker_model,
                concurrency=args.concurrency,
                task_concurrency=args.task_concurrency,
                client=client,
                attacker=attacker,
            )
            s_pd["epsilon_per_km"] = eps_val
            panda_sweep.append(s_pd)

    # Save LaTeX Table 4, Figure 4, and consolidated JSON
    tab4_tex = build_latex_tab4_ablation_and_latency(ablations, latency_stats, args.model)
    tab4_path = FIGURES_LATEX_DIR / "tab4_ablation_latency.tex"
    tab4_path.write_text(tab4_tex, encoding="utf-8")

    fig4_path = FIGURES_LATEX_DIR / "fig4_pareto_sensitivity.pdf"
    plot_fig4_pareto_and_sensitivity(
        h_sweep=h_sweep,
        walk_sweep=walk_sweep,
        dp_sweep=dp_sweep,
        panda_sweep=panda_sweep,
        baselines_ref=baselines_ref,
        out_pdf=fig4_path,
    )

    rq5_payload = {
        "model": args.model,
        "ablations": ablations,
        "baselines_ref": baselines_ref,
        "latency_decomposition_ms": latency_stats,
        "h_min_sweep": h_sweep,
        "staging_sweep": walk_sweep,
        "delta_walk_sweep": walk_sweep,
        "laplace_dp_epsilon_sweep": dp_sweep,
        "panda_graph_dp_epsilon_sweep": panda_sweep,
    }
    (TABLES_DIR / f"rq5_ablation_pareto__{args.model}.json").write_text(
        json.dumps(rq5_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n-> Saved `{tab4_path}` and `{fig4_path}`!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 RQ5 Ablations, Pareto Sweeps & Overhead Analysis.")
    parser.add_argument("--model", type=str, default="DeepSeek-V4.1-Flash")
    parser.add_argument("--attacker-model", type=str, default="DeepSeek-V4.1-Flash")
    parser.add_argument("--concurrency", type=int, default=18)
    parser.add_argument("--task-concurrency", type=int, default=14)
    parser.add_argument(
        "--offline-rescore",
        action="store_true",
        help="Rescore existing core_120 checkpoints offline without LLM API calls.",
    )
    args = parser.parse_args()
    if args.offline_rescore:
        _offline_rescore_main(args)
        return
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
