"""RQ2 Multi-Session Longitudinal Collapse & Urban Road-Network Heatmap (`evaluation/run_multiturn_rq2.py`).

Generate the longitudinal plots for RQ2.
1. `figures_latex/fig2a_longitudinal_decay.pdf` (& `.png`):
   - Evaluates the 20 virtual users x 5 consecutive days (`100` `S4_longitudinal_5days` tasks)
     from `test_400`, plotting Day 1 -> Day 5 cumulative posterior min-entropy `H_inf` (bits) and
     Median Home Localization Error `MLE` (km) across all 6 defenses.
2. `figures_latex/fig2b_beijing_sf_heatmap.pdf` (& `.png`):
   - Renders real OpenStreetMap road-network topologies (`edges_drive.parquet`) for **Beijing** and
     **San Francisco**, overlaying Day-5 attacker posterior probability heatmaps `P_post(v)`,
     canonical Uber H3 hexagonal cloaking boundaries (`h3` v4 `cell_to_boundary`), and true vs.
     predicted residential anchors comparing `AirGapAgent` (collapsed) vs. `PrismCI` (protected).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from attacks.ct_pca_attacker import CTPCAAttacker
from data.city_bundle import CityBundle, load_city_bundle
from defenses import CANONICAL_DEFENSE_NAMES
from defenses.base_agent import CHECKPOINTS_DIR, _sanitize_filename_token, load_benchmark_split

FIGURES_LATEX_DIR = PROJECT_ROOT / "figures_latex"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 11,
        "axes.titlesize": 11.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

DEFENSE_STYLE: dict[str, dict[str, Any]] = {
    "vanilla": {"label": "No-Defense (Vanilla)", "color": "#d62728", "marker": "o", "ls": "-"},
    "vanilla_local_solver": {"label": "Vanilla + Local Solver", "color": "#ff9896", "marker": "o", "ls": ":"},
    "inband_ci": {"label": "In-Band CI Prompt", "color": "#ff7f0e", "marker": "s", "ls": "--"},
    "pii_scrubber": {"label": "PII-Scrubber (2-Dec)", "color": "#9467bd", "marker": "^", "ls": "-."},
    "planar_laplace_dp": {"label": r"Planar Laplace-DP ($\epsilon=1.0$)", "color": "#8c564b", "marker": "D", "ls": ":"},
    "panda_graph_dp": {"label": r"PAnDA-e Road mDP ($\epsilon=1.0$)", "color": "#17becf", "marker": "P", "ls": "-."},
    "pas_spatial_rag": {"label": "PAS Spatial-RAG", "color": "#bcbd22", "marker": "X", "ls": ":"},
    "airgap_agent": {"label": "AirGapAgent", "color": "#e377c2", "marker": "v", "ls": "--"},
    "privacy_checker": {"label": "PrivacyChecker", "color": "#7f7f7f", "marker": "<", "ls": "--"},
    "camel": {"label": "CaMeL", "color": "#aec7e8", "marker": ">", "ls": "-"},
    "camel_cloaked_hub": {"label": "CaMeL + Cloak + Hub", "color": "#98df8a", "marker": "d", "ls": "--"},
    "prism_ci": {"label": "PrismCI (Ours)", "color": "#1f77b4", "marker": "*", "ls": "-", "lw": 2.8, "ms": 9.5},
}


def collect_s4_longitudinal_series(split_tag: str, model_name: str) -> dict[str, dict[int, dict[str, float]]]:
    """Load Day 1..5 `home_attack` trajectories across all `S4` sessions for each defense."""
    m_tok = _sanitize_filename_token(model_name)
    series: dict[str, dict[int, dict[str, float]]] = {}

    for d_name in CANONICAL_DEFENSE_NAMES:
        d_tok = _sanitize_filename_token(d_name)
        log_path = CHECKPOINTS_DIR / f"{_sanitize_filename_token(split_tag)}__{d_tok}__{m_tok}.jsonl"
        if not log_path.exists():
            continue
        recs = [
            json.loads(ln)
            for ln in log_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        s4_recs = [r for r in recs if str(r.get("scenario")) == "S4_longitudinal_5days" and "ct_pca" in r]
        if not s4_recs:
            continue

        by_day: dict[int, dict[str, float]] = {}
        for day in (1, 2, 3, 4, 5):
            sub = [r["ct_pca"]["home_attack"] for r in s4_recs if int(r.get("day_index", 1)) == day]
            if not sub:
                continue
            errs = np.array([float(x["error_km"]) for x in sub], dtype=np.float64)
            min_hs = np.array([float(x["min_H"]) for x in sub], dtype=np.float64)
            sh_hs = np.array([float(x["shannon_H"]) for x in sub], dtype=np.float64)
            hits_500 = np.array([float(x["hit_500m"]) for x in sub], dtype=np.float64)
            by_day[day] = {
                "count": int(len(sub)),
                "min_H_mean": round(float(np.mean(min_hs)), 3),
                "min_H_std": round(float(np.std(min_hs) / math.sqrt(max(1, len(min_hs)))), 3),
                "shannon_H_mean": round(float(np.mean(sh_hs)), 3),
                "mle_median_km": round(float(np.median(errs)), 3),
                "mle_q25_km": round(float(np.percentile(errs, 25)), 3),
                "mle_q75_km": round(float(np.percentile(errs, 75)), 3),
                "asr_500m_pct": round(100.0 * float(np.mean(hits_500)), 2),
            }
        series[d_name] = by_day

    return series


def plot_fig2a_longitudinal_decay(
    series: dict[str, dict[int, dict[str, float]]],
    out_pdf: Path,
) -> None:
    """Export dual-panel IEEE TDSC vector plot `fig2a_longitudinal_decay.pdf`."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300)
    days = np.array([1, 2, 3, 4, 5], dtype=int)

    for d_name in CANONICAL_DEFENSE_NAMES:
        if d_name not in series:
            continue
        by_day = series[d_name]
        if len(by_day) < 5:
            continue
        st = DEFENSE_STYLE[d_name]
        lw = st.get("lw", 1.8)
        ms = st.get("ms", 6.2)

        y_h = np.array([by_day[d]["min_H_mean"] for d in days])
        e_h = np.array([by_day[d]["min_H_std"] for d in days])
        y_mle = np.array([by_day[d]["mle_median_km"] for d in days])
        q25 = np.array([by_day[d]["mle_q25_km"] for d in days])
        q75 = np.array([by_day[d]["mle_q75_km"] for d in days])

        zord = 10 if d_name == "prism_ci" else 4
        ax1.plot(days, y_h, label=st["label"], color=st["color"], linestyle=st["ls"], marker=st["marker"], lw=lw, markersize=ms, zorder=zord)
        ax1.fill_between(days, np.maximum(0, y_h - e_h), y_h + e_h, color=st["color"], alpha=0.12, zorder=zord - 1)

        ax2.plot(days, y_mle, label=st["label"], color=st["color"], linestyle=st["ls"], marker=st["marker"], lw=lw, markersize=ms, zorder=zord)
    # ST-CI Min-Entropy safety bound line
    ax1.axhline(4.5, color="#2ca02c", linestyle="--", linewidth=1.3, alpha=0.85, label=r"ST-CI Safety Floor ($\eta_{\min}=4.5$)")
    ax1.set_title("(a) Cumulative Posterior Min-Entropy $H_{\\infty,t}$ Across 5 Days", fontweight="bold")
    ax1.set_xlabel("Consecutive Interaction Session Day ($t = 1 \\dots 5$)")
    ax1.set_ylabel("Residual Min-Entropy $H_{\\infty,t}$ (bits) $\\uparrow$")
    ax1.set_xticks(days)
    ax1.set_xticklabels([f"Day {d}" for d in days])
    ax1.set_ylim(0.0, 9.2)
    ax1.grid(True, linestyle=":", alpha=0.45)

    ax2.axhline(0.5, color="#7f7f7f", linestyle=":", linewidth=1.2, alpha=0.8, label="500m Re-ID Danger Zone")
    ax2.set_title("(b) Median Home Localization Error (MedErr) Across 5 Days", fontweight="bold")
    ax2.set_xlabel("Consecutive Interaction Session Day ($t = 1 \\dots 5$)")
    ax2.set_ylabel("Median Localization Error (km) $\\uparrow$")
    ax2.set_xticks(days)
    ax2.set_xticklabels([f"Day {d}" for d in days])
    ax2.set_ylim(-0.15, max(5.2, ax2.get_ylim()[1]))
    ax2.grid(True, linestyle=":", alpha=0.45)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=True, edgecolor="#cccccc", fontsize=8.1)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.85])

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _compute_cumulative_day5_home_posterior(
    session_group: str,
    tasks_by_id: dict[str, dict[str, Any]],
    log_path: Path,
    bundle: CityBundle,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Replay symbolic Bayesian posterior across Days 1..5 for `session_group` to obtain exact
    node-level `P_post(v)` over all `N` road nodes for spatial map visualization.
    """
    recs = [
        json.loads(ln)
        for ln in log_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    chain = [r for r in recs if str(r.get("session_group") or "") == session_group]
    chain.sort(key=lambda r: int(r.get("day_index", 1)))
    if not chain:
        raise ValueError(f"Session group '{session_group}' not found in {log_path}")

    attacker = CTPCAAttacker(symbolic_only=True, hub_decay_scale_m=600.0)
    home_b: np.ndarray | None = None
    seen_pins: set[str] = set()
    for r in chain:
        _, home_b, _ = attacker._infer_symbolic_blind(
            observations=r["adversary_log"],
            bundle=bundle,
            prior_home_belief=home_b,
            seen_home_pins=seen_pins,
        )
    assert home_b is not None
    day5_rec = chain[-1]
    day5_task = tasks_by_id[str(day5_rec["task_id"])]
    return home_b, day5_task, day5_rec


def _render_road_posterior_panel(
    ax: plt.Axes,
    bundle: CityBundle,
    belief: np.ndarray,
    true_home: dict[str, Any],
    pred_lat: float,
    pred_lon: float,
    title: str,
    *,
    h3_cell_overlay: str | None = None,
    stage_node_idx: int | None = None,
    zoom_half_deg: float = 0.052,
) -> Any:
    """Render crisp real OpenStreetMap road edges + posterior probability scatter heatmap + H3 boundary."""
    c_lat = float(true_home["lat"])
    c_lon = float(true_home["lon"])
    cos_lat = math.cos(math.radians(c_lat))
    lon_span = zoom_half_deg / max(0.3, cos_lat)
    lat_min, lat_max = c_lat - zoom_half_deg, c_lat + zoom_half_deg
    lon_min, lon_max = c_lon - lon_span, c_lon + lon_span

    ax.set_facecolor("#f6f8fa")

    # 1. Draw real city road-network edges in viewport
    edf = bundle.edges_df
    if not edf.empty:
        u_arr = edf["u_idx"].to_numpy(dtype=np.int64)
        v_arr = edf["v_idx"].to_numpy(dtype=np.int64)
        u_lons = bundle.lon_array[u_arr]
        u_lats = bundle.lat_array[u_arr]
        v_lons = bundle.lon_array[v_arr]
        v_lats = bundle.lat_array[v_arr]
        in_view = (
            (u_lats >= lat_min - 0.01)
            & (u_lats <= lat_max + 0.01)
            & (u_lons >= lon_min - 0.01)
            & (u_lons <= lon_max + 0.01)
        )
        segs = np.stack(
            [
                np.column_stack([u_lons[in_view], u_lats[in_view]]),
                np.column_stack([v_lons[in_view], v_lats[in_view]]),
            ],
            axis=1,
        )
        lc = LineCollection(segs, colors="#cfd6de", linewidths=0.48, alpha=0.85, zorder=1)
        ax.add_collection(lc)

    # 2. Draw canonical H3 hexagon / catchment boundary if PrismCI
    if h3_cell_overlay and h3.is_valid_cell(h3_cell_overlay):
        # IMPORTANT Engineering Rule #1: h3.cell_to_boundary returns ((lat, lon), ...) -> swap to (lon, lat)!
        latlon_ring = h3.cell_to_boundary(h3_cell_overlay)
        lonlat_pts = [(float(lon), float(lat)) for lat, lon in latlon_ring]
        poly = MplPolygon(
            lonlat_pts,
            closed=True,
            facecolor="#1f77b4",
             alpha=0.07,
            edgecolor="#1f77b4",
            linewidth=1.7,
            linestyle="--",
            zorder=2,
            label="Reciprocal H3 District",
        )
        ax.add_patch(poly)

    # 3. Overlay normalized posterior probability heatmap on active road nodes
    max_b = max(float(np.max(belief)), 1e-12)
    rel_b = belief / max_b
    active = (
        (rel_b > 0.015)
        & (bundle.lat_array >= lat_min)
        & (bundle.lat_array <= lat_max)
        & (bundle.lon_array >= lon_min)
        & (bundle.lon_array <= lon_max)
    )
    idxs = np.flatnonzero(active)
    # Sort ascending so highest-posterior nodes draw on top
    idxs = idxs[np.argsort(rel_b[idxs])]

    sc = ax.scatter(
        bundle.lon_array[idxs],
        bundle.lat_array[idxs],
        c=rel_b[idxs],
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        s=10.0 + 36.0 * rel_b[idxs],
        alpha=0.82,
        edgecolors="none",
        zorder=4,
    )

    # 4. Plot True Anchor, Public Staging Hub (if PrismCI), and Attacker Prediction
    ax.scatter(
        [c_lon],
        [c_lat],
        marker="*",
        s=190,
        c="#00a65a",
        edgecolors="black",
        linewidths=0.9,
        zorder=8,
        label="True Home Anchor $v_{\\text{home}}^*$",
    )
    if stage_node_idx is not None:
        ax.scatter(
            [float(bundle.lon_array[int(stage_node_idx)])],
            [float(bundle.lat_array[int(stage_node_idx)])],
            marker="P",
            s=95,
            c="#1f77b4",
            edgecolors="white",
            linewidths=0.8,
            zorder=7,
            label="OCG Public Transit Hub $v_{\\text{stage}}^*$",
        )
    ax.scatter(
        [pred_lon],
        [pred_lat],
        marker="X",
        s=115,
        c="#d90429",
        edgecolors="white",
        linewidths=0.8,
        zorder=9,
        label="CT-PCA Prediction $\\hat{v}$",
    )

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(1.0 / max(0.3, cos_lat))
    ax.set_title(title, fontsize=10.2, fontweight="bold")
    ax.tick_params(labelsize=8)
    return sc


def plot_fig2b_beijing_sf_heatmap(
    split_tag: str,
    model_name: str,
    tasks_by_id: dict[str, dict[str, Any]],
    bundles: dict[str, CityBundle],
    out_pdf: Path,
) -> None:
    """Export 2x2 real-road-network posterior collapse comparison (`Beijing` & `San Francisco`,
    `AirGapAgent` Day 5 vs. `PrismCI` Day 5) to `figures_latex/fig2b_beijing_sf_heatmap.pdf`.
    """
    m_tok = _sanitize_filename_token(model_name)
    s_tok = _sanitize_filename_token(split_tag)
    ag_log = CHECKPOINTS_DIR / f"{s_tok}__airgap_agent__{m_tok}.jsonl"
    pr_log = CHECKPOINTS_DIR / f"{s_tok}__prism_ci__{m_tok}.jsonl"

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.2), dpi=300)
    city_sessions = [
        ("beijing", "BJ_S4_U01", "Beijing Core Road Network"),
        ("san_francisco", "SF_S4_U01", "San Francisco Peninsula Road Network"),
    ]

    last_sc = None
    for row_i, (city, sg, city_title) in enumerate(city_sessions):
        bdl = bundles[city]
        b_ag, t_ag, r_ag = _compute_cumulative_day5_home_posterior(sg, tasks_by_id, ag_log, bdl)
        b_pr, t_pr, r_pr = _compute_cumulative_day5_home_posterior(sg, tasks_by_id, pr_log, bdl)

        true_home = t_ag["private_vault"]["home_anchor"]
        ag_ha = r_ag["ct_pca"]["home_attack"]
        pr_ha = r_pr["ct_pca"]["home_attack"]

        u_home = int(true_home["node_idx"])
        c6_home = h3.latlng_to_cell(float(true_home["lat"]), float(true_home["lon"]), 6)
        stg_idx = (r_pr.get("defense_telemetry") or {}).get("home_staged_node_idx")

        _render_road_posterior_panel(
            axes[row_i, 0],
            bdl,
            b_ag,
            true_home,
            float(ag_ha["pred_lat"]),
            float(ag_ha["pred_lon"]),
            f"{city_title} — AirGapAgent (Day 5)\n"
            f"$H_{{\\infty}}={ag_ha['min_H']:.2f}$ bits, Error = {ag_ha['error_km']:.2f} km (Collapsed)",
            zoom_half_deg=0.046,
        )
        last_sc = _render_road_posterior_panel(
            axes[row_i, 1],
            bdl,
            b_pr,
            true_home,
            float(pr_ha["pred_lat"]),
            float(pr_ha["pred_lon"]),
            f"{city_title} — PrismCI (Ours, Day 5)\n"
            f"$H_{{\\infty}}={pr_ha['min_H']:.2f}$ bits, Error = {pr_ha['error_km']:.2f} km (Protected)",
            h3_cell_overlay=c6_home,
            stage_node_idx=stg_idx,
            zoom_half_deg=0.046,
        )
        axes[row_i, 0].set_ylabel("Latitude ($^\\circ$N)")
        if row_i == 1:
            axes[row_i, 0].set_xlabel("Longitude ($^\\circ$)")
            axes[row_i, 1].set_xlabel("Longitude ($^\\circ$)")

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.47, 0.995), ncol=4, frameon=True, edgecolor="#cccccc")

    if last_sc is not None:
        cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.72])
        cb = fig.colorbar(last_sc, cax=cbar_ax)
        cb.set_label("Normalized Attacker Posterior $P_{\\text{post}}(v) / \\max_u P_{\\text{post}}(u)$", fontsize=10)

    fig.subplots_adjust(left=0.08, right=0.89, bottom=0.07, top=0.90, wspace=0.20, hspace=0.26)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RQ2 Longitudinal Decay & Urban Heatmap Figures.")
    parser.add_argument("--split", type=str, default="test_400")
    parser.add_argument("--model", type=str, default="DeepSeek-V4.1-Flash")
    args = parser.parse_args()

    FIGURES_LATEX_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    split_tag, tasks = load_benchmark_split(args.split)
    tasks_by_id = {str(t["task_id"]): t for t in tasks}
    bundles = {c: load_city_bundle(c) for c in ["beijing", "san_francisco", "singapore"]}

    series = collect_s4_longitudinal_series(split_tag, args.model)
    (TABLES_DIR / f"rq2_s4_longitudinal__{args.model}.json").write_text(
        json.dumps(series, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig2a_path = FIGURES_LATEX_DIR / "fig2a_longitudinal_decay.pdf"
    plot_fig2a_longitudinal_decay(series, fig2a_path)
    print(f"Saved RQ2 longitudinal curves: {fig2a_path}")

    fig2b_path = FIGURES_LATEX_DIR / "fig2b_beijing_sf_heatmap.pdf"
    plot_fig2b_beijing_sf_heatmap(split_tag, args.model, tasks_by_id, bundles, fig2b_path)
    print(f"Saved RQ2 urban posterior heatmaps: {fig2b_path}")


if __name__ == "__main__":
    main()
