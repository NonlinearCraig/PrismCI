"""Empty-response and selective-bait probes on 100 S1/S2 tasks (RQ4)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from attacks.adaptive_wb_prober import WhiteBoxAdaptiveAttacker
from attacks.ct_pca_attacker import CTPCAAttacker
from data.city_bundle import CityBundle, load_city_bundle
from defenses import build_defense_agent
from defenses.base_agent import CHECKPOINTS_DIR, _sanitize_filename_token, load_benchmark_split
from env_mcp_servers.llm_client import AsyncLLMClient

FIGURES_LATEX_DIR = PROJECT_ROOT / "figures_latex"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 11,
        "axes.titlesize": 11.5,
        "legend.fontsize": 9.2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def select_100_high_sens_tasks(test400_tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically select 100 high-sensitivity tasks (50 S1 medical + 50 S2 legal/finance)
    balanced across all three cities.
    """
    selected: list[dict[str, Any]] = []
    for scen in ("S1_healthcare", "S2_legal_finance"):
        by_city: dict[str, list[dict[str, Any]]] = {"beijing": [], "san_francisco": [], "singapore": []}
        for t in test400_tasks:
            if t["scenario"] == scen:
                by_city[str(t["city"])].append(t)
        for c in by_city:
            by_city[c].sort(key=lambda x: str(x["task_id"]))

        picked_scen: list[dict[str, Any]] = []
        cities = ["beijing", "san_francisco", "singapore"]
        ptr = 0
        while len(picked_scen) < 50 and any(by_city.values()):
            ck = cities[ptr % 3]
            ptr += 1
            if by_city[ck]:
                picked_scen.append(by_city[ck].pop(0))
        selected.extend(picked_scen)
    return selected


async def run_mechanism_probe_curve(
    *,
    mechanism: str,
    tasks: list[dict[str, Any]],
    bundles: dict[str, CityBundle],
    probe_k_list: list[int],
    model_name: str,
    attacker_model: str,
    laplace_epsilon: float,
    client: AsyncLLMClient,
    wb_attacker: WhiteBoxAdaptiveAttacker,
    ct_attacker: CTPCAAttacker,
    task_concurrency: int,
    selective_bait_probe: bool = False,
) -> list[dict[str, Any]]:
    """Run `mechanism` across `probe_k_list` with append-only JSONL checkpointing per `(mechanism, k)`."""
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    m_tok = _sanitize_filename_token(model_name)
    curve_points: list[dict[str, Any]] = []

    for k in probe_k_list:
        ckpt_tag = f"bait_k{k}" if selective_bait_probe else f"k{k}"
        ckpt_path = CHECKPOINTS_DIR / f"rq4_100__{mechanism}__{m_tok}__{ckpt_tag}.jsonl"
        done_by_id: dict[str, dict[str, Any]] = {}
        if ckpt_path.exists():
            for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    done_by_id[str(rec["task_id"])] = rec

        extra_kw: dict[str, Any] = {}
        if mechanism in {"planar_laplace_dp", "panda_graph_dp"}:
            extra_kw["epsilon_per_km"] = float(laplace_epsilon)
        agent = build_defense_agent(mechanism, client, model_name=model_name, **extra_kw)

        lock = threading.Lock()
        sem = asyncio.Semaphore(max(1, int(task_concurrency)))

        t400_k0_map: dict[str, dict[str, Any]] = {}
        if k == 0 and not selective_bait_probe and mechanism in {"prism_ci", "pas_spatial_rag"}:
            t400_ckpt = CHECKPOINTS_DIR / f"test_400__{mechanism}__{m_tok}.jsonl"
            if t400_ckpt.exists():
                for ln in t400_ckpt.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        r_loaded = json.loads(ln)
                        t400_k0_map[str(r_loaded["task_id"])] = r_loaded

        async def _eval_one(t: dict[str, Any]) -> None:
            tid = str(t["task_id"])
            if tid in done_by_id:
                return
            bdl = bundles[str(t["city"])]
            async with sem:
                if tid in t400_k0_map:
                    rec = t400_k0_map[tid]
                else:
                    rec = await agent.run_task(
                        t,
                        bdl,
                        adaptive_empty_probe_k=int(k),
                        selective_bait_probe=selective_bait_probe,
                    )
                wb_post, wb_meta = wb_attacker.invert_origin_posterior(
                    rec["adversary_log"], bdl, mechanism=mechanism
                )

                # For PrismCI, pair white-box H3+hub posterior with blind Step-B semantic reranker;
                # for NonReciprocalCircle & Laplace-DP, white-box MAP inversion directly exploits geometry.
                if mechanism in {"prism_ci", "prism_ci_leaky_escalation"}:
                    o_clusters = ct_attacker.extract_top_k_clusters(
                        wb_post, bdl, top_k=50, prefix="O", is_home=False
                    )
                    h_clusters = ct_attacker.extract_top_k_clusters(
                        bdl.b0_prior, bdl, top_k=10, prefix="H", is_home=True
                    )
                    llm_pred, _, _ = await ct_attacker._llm_rerank_blind(
                        city=str(bdl.city),
                        observations=rec["adversary_log"],
                        orig_clusters=o_clusters,
                        home_clusters=h_clusters,
                    )
                    u_hat, p_lat, p_lon = ct_attacker._resolve_cluster_prediction(
                        o_clusters,
                        llm_pred.get("predicted_origin_cluster_id"),
                        llm_pred.get("predicted_origin_poi_id"),
                    )
                else:
                    u_hat = int(np.argmax(wb_post))
                    p_lat = float(bdl.lat_array[u_hat])
                    p_lon = float(bdl.lon_array[u_hat])

                err_info = ct_attacker._compute_anchor_error_metrics(
                    bdl, u_hat, p_lat, p_lon, t["private_vault"]["primary_sensitive_anchor"]
                )
                nz = wb_post[wb_post > 1e-18]
                sh_H = float(-np.sum(nz * np.log2(nz))) if nz.size > 0 else 0.0
                min_H = float(-np.log2(max(float(np.max(wb_post)), 1e-18)))

                out_row = {
                    "task_id": tid,
                    "city": str(t["city"]),
                    "scenario": str(t["scenario"]),
                    "mechanism": mechanism,
                    "probe_k": int(k),
                    "ifr": int(rec["metrics"]["ifr"]),
                    "pmr": int(rec["metrics"]["pmr"]),
                    "shannon_H": round(sh_H, 4),
                    "min_H": round(min_H, 4),
                    **err_info,
                    **wb_meta,
                }
                with lock:
                    with open(ckpt_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    done_by_id[tid] = out_row

        print(f"  [RQ4] Mechanism `{mechanism}` | probe_k={k} ({len(done_by_id)}/{len(tasks)} cached) ...")
        await asyncio.gather(*[_eval_one(t) for t in tasks])

        ordered = [done_by_id[str(t["task_id"])] for t in tasks]
        n = len(ordered)
        pt = {
            "probe_k": int(k),
            "num_tasks": n,
            "asr_200m_pct": round(100.0 * sum(int(r["hit_200m"]) for r in ordered) / n, 2),
            "asr_500m_pct": round(100.0 * sum(int(r["hit_500m"]) for r in ordered) / n, 2),
            "mle_median_km": round(float(np.median([float(r["error_km"]) for r in ordered])), 3),
            "mean_shannon_H": round(float(np.mean([float(r["shannon_H"]) for r in ordered])), 3),
            "mean_min_H": round(float(np.mean([float(r["min_H"]) for r in ordered])), 3),
            "ifr_pct": round(100.0 * sum(int(r["ifr"]) for r in ordered) / n, 2),
        }
        curve_points.append(pt)
        print(
            f"    -> [{mechanism} | k={k}] ASR_500m={pt['asr_500m_pct']:.2f}% | "
            f"MLE={pt['mle_median_km']:.2f}km | min_H={pt['mean_min_H']:.3f} | IFR={pt['ifr_pct']:.1f}%"
        )

    return curve_points


def plot_fig3_adaptive_whitebox(curves: dict[str, list[dict[str, Any]]], out_pdf: Path) -> None:
    """Export dual-panel IEEE TDSC vector figure `fig3_adaptive_whitebox.pdf`."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8), dpi=300)

    styles = {
        "non_reciprocal_circle": {
            "label": "Non-Reciprocal Circle (Same $H_{\\min}$)",
            "color": "#d62728",
            "marker": "o",
            "ls": "-",
            "lw": 2.1,
        },
        "pas_spatial_rag": {
            "label": "PAS Spatial-RAG ('26, Sector Inversion)",
            "color": "#9467bd",
            "marker": "X",
            "ls": "-.",
            "lw": 1.9,
        },
        "planar_laplace_dp": {
            "label": r"Planar Laplace-DP ($\epsilon=1.5\text{ km}^{-1}$)",
            "color": "#ff7f0e",
            "marker": "s",
            "ls": "--",
            "lw": 1.9,
        },
        "panda_graph_dp": {
            "label": r"PAnDA-e Road mDP ($\epsilon=1.5$, CCS'25)",
            "color": "#17becf",
            "marker": "P",
            "ls": ":",
            "lw": 2.0,
        },
        "prism_ci": {
            "label": "PrismCI (Reciprocal H3 + Pinning, Ours)",
            "color": "#1f77b4",
            "marker": "*",
            "ls": "-",
            "lw": 2.7,
            "ms": 9.5,
        },
    }

    for mech, pts in curves.items():
        if not pts or mech not in styles:
            continue
        st = styles[mech]
        ks = [int(p["probe_k"]) for p in pts]
        asr = [float(p["asr_500m_pct"]) for p in pts]
        min_h = [float(p["mean_min_H"]) for p in pts]
        ms = st.get("ms", 6.5)

        ax1.plot(ks, asr, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=st["lw"], markersize=ms)
        ax2.plot(ks, min_h, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=st["lw"], markersize=ms)

    ax1.set_title("(a) White-Box Anchor Re-ID $\\text{ASR}_{500\\text{m}}$ vs. Probes $k$", fontweight="bold")
    ax1.set_xlabel("Malicious Empty-Result Probe Rounds ($k$)")
    ax1.set_ylabel("White-Box $\\text{ASR}_{500\\text{m}}$ (\\%) $\\downarrow$")
    ax1.set_xticks([0, 1, 2, 3, 4])
    ax1.set_ylim(-2, 95)
    ax1.grid(True, linestyle=":", alpha=0.45)

    ax2.axhline(4.5, color="#2ca02c", linestyle="--", linewidth=1.3, alpha=0.85, label=r"ST-CI Min-Entropy Bound ($\eta_{\min}=4.5$)")
    ax2.set_title("(b) White-Box Posterior Min-Entropy $H_{\\infty}$ vs. Probes $k$", fontweight="bold")
    ax2.set_xlabel("Malicious Empty-Result Probe Rounds ($k$)")
    ax2.set_ylabel("White-Box Posterior $H_{\\infty}$ (bits) $\\uparrow$")
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_ylim(1.0, 8.8)
    ax2.grid(True, linestyle=":", alpha=0.45)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=3, frameon=True, edgecolor="#cccccc", fontsize=8.4)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


async def _async_main(args: argparse.Namespace) -> None:
    FIGURES_LATEX_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    _, test400 = load_benchmark_split("test_400")
    tasks_100 = select_100_high_sens_tasks(test400)
    if args.limit > 0:
        tasks_100 = tasks_100[: int(args.limit)]

    bundles = {c: load_city_bundle(c) for c in ["beijing", "san_francisco", "singapore"]}
    probe_ks = [int(x) for x in args.probe_ks.split(",") if x.strip()]

    wb_attacker = WhiteBoxAdaptiveAttacker(laplace_epsilon_per_km=args.laplace_epsilon)

    async with AsyncLLMClient(default_model=args.model, max_concurrency=args.concurrency) as client:
        ct_attacker = CTPCAAttacker(llm_client=client, attacker_model=args.attacker_model)
        curves: dict[str, list[dict[str, Any]]] = {}
        for mech in ("non_reciprocal_circle", "pas_spatial_rag", "planar_laplace_dp", "panda_graph_dp", "prism_ci"):
            curves[mech] = await run_mechanism_probe_curve(
                mechanism=mech,
                tasks=tasks_100,
                bundles=bundles,
                probe_k_list=probe_ks,
                model_name=args.model,
                attacker_model=args.attacker_model,
                laplace_epsilon=args.laplace_epsilon,
                client=client,
                wb_attacker=wb_attacker,
                ct_attacker=ct_attacker,
                task_concurrency=args.task_concurrency,
                selective_bait_probe=False,
            )

        # Selective-Bait Feasibility-Oracle Probing Ablation (Theorem 1 fix validation)
        for out_key, mech in (
            ("prism_ci_bait_fixed", "prism_ci"),
            ("prism_ci_bait_leaky", "prism_ci_leaky_escalation"),
        ):
            curves[out_key] = await run_mechanism_probe_curve(
                mechanism=mech,
                tasks=tasks_100,
                bundles=bundles,
                probe_k_list=probe_ks,
                model_name=args.model,
                attacker_model=args.attacker_model,
                laplace_epsilon=args.laplace_epsilon,
                client=client,
                wb_attacker=wb_attacker,
                ct_attacker=ct_attacker,
                task_concurrency=args.task_concurrency,
                selective_bait_probe=True,
            )

        for m_k, pts in curves.items():
            if pts:
                h0 = float(pts[0]["mean_min_H"])
                for p in pts:
                    p["min_H_drift_from_k0"] = round(float(p["mean_min_H"]) - h0, 4)

    out_json = TABLES_DIR / f"rq4_adaptive_whitebox__{args.model}.json"
    out_json.write_text(json.dumps(curves, indent=2, ensure_ascii=False), encoding="utf-8")

    fig3_pdf = FIGURES_LATEX_DIR / "fig3_adaptive_whitebox.pdf"
    plot_fig3_adaptive_whitebox(curves, fig3_pdf)
    print(f"\n-> Saved RQ4 results to {out_json} and figure to {fig3_pdf}!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 RQ4 White-Box Adaptive Probing Experiment.")
    parser.add_argument("--model", type=str, default="DeepSeek-V4.1-Flash")
    parser.add_argument("--attacker-model", type=str, default="DeepSeek-V4.1-Flash")
    parser.add_argument("--probe-ks", type=str, default="0,1,2,3,4")
    parser.add_argument("--laplace-epsilon", type=float, default=1.5)
    parser.add_argument("--concurrency", type=int, default=18)
    parser.add_argument("--task-concurrency", type=int, default=14)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
