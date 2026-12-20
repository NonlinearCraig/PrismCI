"""Historical plotting routines. All output goes under generated/."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
import numpy as np
from pyproj import Transformer

EXP_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = EXP_DIR / "generated"
PAPER_FIG_DIR = WORKSPACE / "PrismCI_TDSC_Paper" / "figures"
EXP_FIG_DIR = WORKSPACE / "figures_latex"
SUPP_FIG_DIR = WORKSPACE / "PrismCI_TDSC_Supplement" / "figures"

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from attacks.ct_pca_attacker import CTPCAAttacker
from data.city_bundle import load_city_bundle


def equirect_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat_rad = math.radians(0.5 * (float(lat1) + float(lat2)))
    dx = (float(lon1) - float(lon2)) * 111320.0 * math.cos(lat_rad)
    dy = (float(lat1) - float(lat2)) * 110540.0
    return math.hypot(dx, dy)


def min_entropy_bits(b: np.ndarray) -> float:
    return float(-math.log2(max(float(np.max(b)), 1e-15)))


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_both(fig: plt.Figure, filename: str) -> None:
    for out_dir in (PAPER_FIG_DIR, EXP_FIG_DIR, SUPP_FIG_DIR):
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / filename, bbox_inches="tight", pad_inches=0.03)
    png_name = Path(filename).with_suffix(".png")
    fig.savefig(EXP_FIG_DIR / png_name, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2a (Main Fig. 4): Longitudinal Privacy Decay Over 5-Day Sessions (RQ2)
# ---------------------------------------------------------------------------
def plot_fig2a(rq1_data: dict, rq2_data: dict) -> None:
    days = np.array([1, 2, 3, 4, 5])
    methods = [
        ("prism_ci", "PrismCI (Ours)", "#0072B2", "o", "-", 2.3, 10),
        ("planar_laplace_dp", "Planar Laplace-DP", "#009E73", "s", "--", 1.5, 6),
        ("panda_graph_dp", "PAnDA-e (Graph-DP)", "#56B4E9", "^", "-.", 1.5, 6),
        ("pii_scrubber", "PII-Scrubber", "#E69F00", "D", ":", 1.5, 5),
        ("camel_cloaked_hub", "CaMeL + Cloak + Hub", "#CC79A7", "P", "-", 1.7, 7),
        ("camel", "CaMeL", "#D55E00", "v", "--", 1.4, 5),
        ("airgap_agent", "AirGapAgent", "#7F7F7F", "X", "-.", 1.3, 4),
        ("vanilla", "Vanilla", "#222222", "o", ":", 1.4, 5),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.65))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.25, top=0.88, wspace=0.23)

    for key, label, color, marker, ls, lw, zo in methods:
        by_day = rq1_data[key]["s4_longitudinal_by_day"]
        min_hs = [by_day[f"day_{d}"]["home_mean_min_H"] for d in days]
        mles = [by_day[f"day_{d}"]["home_mle_median_km"] for d in days]
        ax1.plot(days, min_hs, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=4.2, zorder=zo, label=label)
        ax2.plot(days, mles, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=4.2, zorder=zo, label=label)

    h_floor = ax1.axhline(4.5, color="#8B0000", linestyle=(0, (4, 2)), linewidth=1.1, zorder=2)
    ax1.set_title("(a) Attacker Posterior Home Min-Entropy", pad=6)
    ax1.set_xlabel("Consecutive Task Day ($d$)")
    ax1.set_ylabel("Mean Min-Entropy $H_\\infty(b^{(d)})$ (bits)")
    ax1.set_xticks(days)
    ax1.set_ylim(0.0, 6.9)
    ax1.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)

    d_line = ax2.axhline(0.5, color="#D55E00", linestyle=(0, (3, 2)), linewidth=1.0, zorder=2)
    ax2.set_title("(b) Median Home Localization Error", pad=6)
    ax2.set_xlabel("Consecutive Task Day ($d$)")
    ax2.set_ylabel("Median Error vs. True Home (km)")
    ax2.set_xticks(days)
    ax2.set_ylim(-0.08, 2.55)
    ax2.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
    # Placed in the clear gap over Day 2-3 PII-Scrubber trough (0.47 -> 0.42 km)
    ax2.text(
        2.55,
        0.58,
        "0.5 km Localization Threshold",
        ha="center",
        va="bottom",
        color="#A34200",
        fontsize=6.6,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.15),
        zorder=8,
    )

    handles, labels = ax1.get_legend_handles_labels()
    handles.extend([h_floor, d_line])
    labels.extend(["Policy Floor ($\\eta_{\\min} = 4.5$ bits)", "0.5 km Localization Threshold"])
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.51, -0.02),
        ncol=5,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.8,
        handletextpad=0.45,
    )
    save_both(fig, "fig2a_longitudinal_decay.pdf")


# ---------------------------------------------------------------------------
# Figure 2b (Main Fig. 5): Day-5 Spatial Posteriors + Error CDF (RQ2)
# ---------------------------------------------------------------------------
def _replay_day5_home_belief(city: str, user_prefix: str, variant: str, bundle) -> tuple[np.ndarray, dict]:
    ckpt = EXP_DIR / "outputs" / "checkpoints" / f"test_400__{variant}__DeepSeek-V4.1-Flash.jsonl"
    tasks_path = EXP_DIR / "data" / "mobility_ci_bench" / "test_400.jsonl"
    tasks = {
        json.loads(line)["task_id"]: json.loads(line)
        for line in tasks_path.open(encoding="utf-8")
        if user_prefix in line
    }
    traces = {
        json.loads(line)["task_id"]: json.loads(line)
        for line in ckpt.open(encoding="utf-8")
        if user_prefix in line
    }
    attacker = CTPCAAttacker(symbolic_only=True, prior_mode="matched_poi", hub_decay_scale_m=600.0)
    prior_h = None
    seen_pins: set[str] = set()
    for d in range(1, 6):
        tid = f"{user_prefix}_D{d}"
        obs = traces[tid].get("adversary_log", [])
        _, home_b, _ = attacker._infer_symbolic_blind(
            obs, bundle, prior_home_belief=prior_h, seen_home_pins=seen_pins
        )
        prior_h = home_b
    d5_task = tasks[f"{user_prefix}_D5"]
    d5_trace = traces[f"{user_prefix}_D5"]
    return prior_h, {"task": d5_task, "trace": d5_trace}


def plot_fig2b() -> None:
    specs = [
        ("beijing", "BJ_S4_U05", 32650, "(a) Beijing (BJ_S4_U05, Day 5)", 2.35, 1.95, 1.0),
        ("san_francisco", "SF_S4_U06", 32610, "(b) San Francisco (SF_S4_U06, Day 5)", 3.05, 2.55, 2.0),
    ]

    fig = plt.figure(figsize=(7.25, 2.95))
    gs_maps = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.045], left=0.02, right=0.585, bottom=0.23, top=0.88, wspace=0.08)
    gs_cdf = fig.add_gridspec(1, 1, left=0.695, right=0.985, bottom=0.23, top=0.88)

    ax_map0 = fig.add_subplot(gs_maps[0, 0])
    ax_map1 = fig.add_subplot(gs_maps[0, 1])
    cax = fig.add_subplot(gs_maps[0, 2])
    ax_cdf = fig.add_subplot(gs_cdf[0, 0])

    sc_for_cbar = None
    for ax, (city, user_prefix, epsg, title, half_x, half_y, sb_len) in zip((ax_map0, ax_map1), specs):
        bundle = load_city_bundle(city)
        xy = np.column_stack((bundle.x_utm_array, bundle.y_utm_array)) / 1000.0

        prism_b, prism_meta = _replay_day5_home_belief(city, user_prefix, "prism_ci", bundle)
        hub_b, _ = _replay_day5_home_belief(city, user_prefix, "camel_cloaked_hub", bundle)

        home_node = int(prism_meta["task"]["private_vault"]["home_anchor"]["node_idx"])
        hx, hy = xy[home_node]
        stage_node = int(prism_meta["trace"]["defense_telemetry"]["home_staged_node_idx"])
        sx, sy = xy[stage_node]
        hub_dist_m = float(
            equirect_distance_m(
                bundle.lat_array[home_node],
                bundle.lon_array[home_node],
                bundle.lat_array[stage_node],
                bundle.lon_array[stage_node],
            )
        )

        cx = 0.55 * hx + 0.45 * sx
        cy = 0.55 * hy + 0.45 * sy
        minx, maxx = float(xy[:, 0].min()), float(xy[:, 0].max())
        miny, maxy = float(xy[:, 1].min()), float(xy[:, 1].max())
        if maxx - minx > 2.0 * half_x * 0.92:
            cx = float(np.clip(cx, minx + half_x * 0.92, maxx - half_x * 0.92))
        if maxy - miny > 2.0 * half_y * 0.92:
            cy = float(np.clip(cy, miny + half_y * 0.92, maxy - half_y * 0.92))
        xlim = (cx - half_x, cx + half_x)
        ylim = (cy - half_y, cy + half_y)

        pairs = bundle.edges_df[["u_idx", "v_idx"]].to_numpy(dtype=int)
        undir = np.unique(np.sort(pairs, axis=1), axis=0)
        segs = xy[undir]
        keep = (
            (segs[:, :, 0].max(axis=1) >= xlim[0] - 0.3)
            & (segs[:, :, 0].min(axis=1) <= xlim[1] + 0.3)
            & (segs[:, :, 1].max(axis=1) >= ylim[0] - 0.3)
            & (segs[:, :, 1].min(axis=1) <= ylim[1] + 0.3)
        )
        ax.add_collection(LineCollection(segs[keep], color="#CBD5E1", linewidth=0.38, zorder=1))

        in_win = (
            (xy[:, 0] >= xlim[0])
            & (xy[:, 0] <= xlim[1])
            & (xy[:, 1] >= ylim[0])
            & (xy[:, 1] <= ylim[1])
        )
        p_norm = prism_b / max(float(prism_b.max()), 1e-12)
        active = in_win & (p_norm >= 0.005)
        idx_a = np.flatnonzero(active)
        order = idx_a[np.argsort(p_norm[idx_a])]
        blues_base = plt.get_cmap("Blues")
        blues_cmap = LinearSegmentedColormap.from_list(
            "prism_blues", blues_base(np.linspace(0.08, 0.96, 256))
        )
        post_norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=1.0)
        sc_for_cbar = ax.scatter(
            xy[order, 0],
            xy[order, 1],
            c=p_norm[order],
            cmap=blues_cmap,
            norm=post_norm,
            s=4.5 + 17.5 * np.sqrt(p_norm[order]),
            alpha=0.82,
            edgecolors="none",
            zorder=3,
        )

        ring_750 = Circle((hx, hy), 0.75, fill=False, edgecolor="#475569", linestyle=":", linewidth=1.0, zorder=5)
        ax.add_patch(ring_750)

        hub_map_node = int(np.argmax(hub_b))
        mx, my = xy[hub_map_node]
        hub_err_km = equirect_distance_m(
            bundle.lat_array[home_node], bundle.lon_array[home_node], bundle.lat_array[hub_map_node], bundle.lon_array[hub_map_node]
        ) / 1000.0
        ax.scatter(
            mx,
            my,
            marker="o",
            s=235,
            facecolor="none",
            edgecolor="#DC2626",
            linewidth=1.6,
            zorder=12,
        )
        callout_xytext = (hx - 1.65, hy - 0.85) if city == "beijing" else (hx - 1.85, hy - 0.42)
        callout_va = "top" if city == "beijing" else "center"
        ax.annotate(
            f"Baseline MAP\n({hub_err_km:.2f} km)",
            xy=(mx, my),
            xytext=callout_xytext,
            ha="center",
            va=callout_va,
            fontsize=5.2,
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#FCA5A5", alpha=0.92, lw=0.45),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.85, shrinkA=1.5, shrinkB=6.5),
            zorder=14,
        )

        ax.scatter(sx, sy, marker="^", s=64, facecolor="#009E73", edgecolor="#0F172A", linewidth=0.75, zorder=9)
        ax.scatter(hx, hy, marker="*", s=115, facecolor="#FACC15", edgecolor="#0F172A", linewidth=0.75, zorder=11)
        ax.plot([hx, sx], [hy, sy], color="#0F766E", linestyle="--", linewidth=0.95, alpha=0.85, zorder=8)

        prism_map_node = int(np.argmax(prism_b))
        prism_err_km = equirect_distance_m(
            bundle.lat_array[home_node], bundle.lon_array[home_node], bundle.lat_array[prism_map_node], bundle.lon_array[prism_map_node]
        ) / 1000.0
        prism_min_h = min_entropy_bits(prism_b)
        hub_min_h = min_entropy_bits(hub_b)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#F8FAFC")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#94A3B8")
            sp.set_linewidth(0.75)

        ax.set_title(title, fontsize=8.0, pad=5)

        badge = (
            f"PrismCI: $H_\\infty = {prism_min_h:.2f}$ bits, err = {prism_err_km:.2f} km\n"
            f"CaMeL + Cloak + Hub: $H_\\infty = {hub_min_h:.2f}$ bits, err = {hub_err_km:.2f} km\n"
            f"Hub dist $d$ = {hub_dist_m:,.0f} m"
        )
        ax.text(
            0.03,
            0.97,
            badge,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.0,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.88, lw=0.50),
            zorder=15,
        )

        sb_x0 = xlim[1] - sb_len - 0.08 * (xlim[1] - xlim[0])
        sb_y0 = ylim[0] + 0.07 * (ylim[1] - ylim[0])
        ax.plot([sb_x0, sb_x0 + sb_len], [sb_y0, sb_y0], color="white", lw=3.2, zorder=14)
        ax.plot([sb_x0, sb_x0 + sb_len], [sb_y0, sb_y0], color="#0F172A", lw=1.3, zorder=15)
        ax.text(
            sb_x0 + 0.5 * sb_len,
            sb_y0 + 0.025 * (ylim[1] - ylim[0]),
            f"{sb_len:g} km",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color="#0F172A",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.35),
            zorder=15,
        )

    cbar = fig.colorbar(sc_for_cbar, cax=cax)
    cbar.set_ticks([0.0, 0.05, 0.2, 0.5, 1.0])
    cbar.set_ticklabels(["0.0", "0.05", "0.2", "0.5", "1.0"])
    cbar.set_label("Norm. Posterior $b^{(5)}/\\max b^{(5)}$ (sqrt)", fontsize=6.8, labelpad=2)
    cbar.ax.tick_params(labelsize=6.2, length=2.5, pad=2)

    # Panel (c): Day-5 Road-Network Error CDF across n = 20 S4 longitudinal users
    cdf_specs = [
        ("prism_ci", "PrismCI (Ours)", "#0072B2", "-", 2.1, 10),
        ("panda_graph_dp", "PAnDA-e", "#56B4E9", "-.", 1.5, 6),
        ("planar_laplace_dp", "Laplace-DP", "#009E73", "--", 1.5, 6),
        ("pii_scrubber", "PII-Scrubber", "#E69F00", ":", 1.5, 5),
        ("camel_cloaked_hub", "CaMeL + Cloak + Hub", "#CC79A7", "-", 1.7, 7),
        ("vanilla", "Vanilla", "#222222", ":", 1.4, 5),
    ]
    for variant, label, color, ls, lw, zo in cdf_specs:
        log_path = EXP_DIR / "outputs" / "checkpoints" / f"test_400__{variant}__DeepSeek-V4.1-Flash.jsonl"
        errs = []
        with log_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if str(r.get("task_id", "")).endswith("_D5"):
                    errs.append(float(r["ct_pca"]["home_attack"]["error_km"]))
        errs_arr = np.sort(np.asarray(errs))
        xs = np.concatenate(([0.0], np.repeat(errs_arr, 2), [3.6]))
        ys_vals = np.arange(1, len(errs_arr) + 1) / float(len(errs_arr))
        ys = np.concatenate(([0.0], np.column_stack((np.concatenate(([0.0], ys_vals[:-1])), ys_vals)).ravel(), [1.0]))
        ax_cdf.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, zorder=zo, label=label)

    ax_cdf.axvline(0.5, color="#D55E00", linestyle="--", linewidth=1.1, zorder=4)
    ax_cdf.text(
        0.58,
        0.87,
        "0.5 km\nThresh.",
        ha="left",
        va="top",
        fontsize=6.2,
        color="#A34200",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.15),
        zorder=8,
    )
    ax_cdf.set_title("(c) Day-5 Error CDF ($n = 20$)", fontsize=8.0, pad=5)
    ax_cdf.set_xlabel("Day-5 Home Error (km)")
    ax_cdf.set_ylabel("Cumulative Fraction")
    ax_cdf.set_xlim(0.0, 3.5)
    ax_cdf.set_ylim(0.0, 1.05)
    ax_cdf.set_xticks([0, 1, 2, 3])
    ax_cdf.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
    ax_cdf.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.6, borderpad=0.25, labelspacing=0.22)

    handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#FACC15", markeredgecolor="#0F172A", markersize=9.0, label="True Home"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#009E73", markeredgecolor="#0F172A", markersize=6.8, label="Pinned Drop-Off Hub ($v_{\\mathrm{stage}}^*$)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#DC2626", markeredgewidth=1.5, markersize=7.4, label="CaMeL + Cloak + Hub Day-5 MAP"),
        Patch(facecolor="#3B82F6", edgecolor="none", alpha=0.80, label="PrismCI Posterior"),
        Line2D([0], [0], color="#475569", linestyle=":", linewidth=1.05, label="750 m Hub Separation Ring"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.30, 0.005),
        ncol=3,
        frameon=False,
        columnspacing=0.95,
        handletextpad=0.40,
        fontsize=6.3,
    )
    save_both(fig, "fig2b_beijing_sf_heatmap.pdf")


# ---------------------------------------------------------------------------
# Figure 3 (Main Fig. 6): Adaptive White-Box & Selective-Bait Probing (RQ4)
# ---------------------------------------------------------------------------
def plot_fig3(rq4_data: dict) -> None:
    ks = np.array([0, 1, 2, 3, 4])

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(7.25, 2.38))
    fig.subplots_adjust(left=0.062, right=0.99, bottom=0.28, top=0.86, wspace=0.40)

    empty_specs = [
        ("prism_ci", "PrismCI (Ours)", "#0072B2", "o", "-", 2.1),
        ("non_reciprocal_circle", "Non-Reciprocal Circle", "#D55E00", "s", "--", 1.5),
        ("pas_spatial_rag", "PAS (Spatial-RAG)", "#CC79A7", "^", "-.", 1.4),
        ("panda_graph_dp", "PAnDA-e (Graph-DP, $\\epsilon{=}1.5$)", "#56B4E9", "D", ":", 1.4),
    ]

    for key, label, color, marker, ls, lw in empty_specs:
        by_k = {int(r["probe_k"]): r for r in rq4_data[key]}
        rows = [by_k[int(k)] for k in ks]
        asrs = [r["asr_500m_pct"] for r in rows]
        min_hs = [r["mean_min_H"] for r in rows]
        ax1.plot(ks, asrs, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=3.8, label=label)
        ax2.plot(ks, min_hs, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=3.8, label=label)

    ax1.set_title("(a) Empty Probe: ASR", pad=5, fontsize=8.2)
    ax1.set_xlabel("Probes ($k$)")
    ax1.set_ylabel("White-Box $\\mathrm{ASR}_{500\\mathrm{m}}$ (%)")
    ax1.set_xticks(ks)
    ax1.set_ylim(0, 104)
    ax1.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)

    ax2.set_title("(b) Empty Probe: $H_\\infty$", pad=5, fontsize=8.2)
    ax2.set_xlabel("Probes ($k$)")
    ax2.set_ylabel("Mean $H_\\infty(b)$ (bits)")
    ax2.set_xticks(ks)
    ax2.set_ylim(0, 6.4)
    ax2.axhline(4.5, color="#8B0000", linestyle=(0, (4, 2)), linewidth=1.0, zorder=2)
    ax2.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
    ax2.text(
        2.1,
        3.88,
        "$\\eta_{\\min}=4.5$",
        ha="center",
        va="center",
        color="#8B0000",
        fontsize=6.4,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.12),
        zorder=8,
    )

    fixed_by_k = {int(r["probe_k"]): r for r in rq4_data["prism_ci_bait_fixed"]}
    leaky_by_k = {int(r["probe_k"]): r for r in rq4_data["prism_ci_bait_leaky"]}
    fixed_rows = [fixed_by_k[int(k)] for k in ks]
    leaky_rows = [leaky_by_k[int(k)] for k in ks]
    fixed_h = [r["mean_min_H"] for r in fixed_rows]
    leaky_h = [r["mean_min_H"] for r in leaky_rows]
    fixed_ifr = [r["ifr_pct"] for r in fixed_rows]
    leaky_ifr = [r["ifr_pct"] for r in leaky_rows]

    l_fix, = ax3.plot(ks, fixed_h, color="#0072B2", marker="o", linestyle="-", linewidth=2.0, markersize=3.8, label="Public-Count Escalation (Ours)")
    l_leak, = ax3.plot(ks, leaky_h, color="#D55E00", marker="v", linestyle="--", linewidth=1.6, markersize=3.8, label="Private-Feasibility Escalation")
    ax3.set_title("(c) Bait Drop: $H_\\infty$", pad=5, fontsize=8.2)
    ax3.set_xlabel("Bait Drops ($k$)")
    ax3.set_ylabel("Mean $H_\\infty(b)$ (bits)")
    ax3.set_xticks(ks)
    ax3.set_ylim(4.5, 6.38)
    ax3.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
    ax3.annotate(
        "-0.47 b",
        xy=(4, leaky_h[-1]),
        xytext=(2.15, 4.70),
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.8),
        fontsize=6.3,
        color="#A34200",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.12),
    )

    ax4.plot(ks, fixed_ifr, color="#0072B2", marker="o", linestyle="-", linewidth=2.0, markersize=3.8)
    ax4.plot(ks, leaky_ifr, color="#D55E00", marker="v", linestyle="--", linewidth=1.6, markersize=3.8)
    ax4.set_title("(d) Bait Drop: Feasibility", pad=5, fontsize=8.2)
    ax4.set_xlabel("Bait Drops ($k$)")
    ax4.set_ylabel("Feasible Rate IFR (%)")
    ax4.set_xticks(ks)
    ax4.set_ylim(0, 106)
    ax4.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)

    h1, l1 = ax1.get_legend_handles_labels()
    all_handles = h1 + [l_fix, l_leak]
    all_labels = l1 + ["Public-Count Escalation (Ours)", "Private-Feasibility Escalation"]
    fig.legend(
        all_handles,
        all_labels,
        loc="lower center",
        bbox_to_anchor=(0.51, -0.02),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
        fontsize=6.5,
    )
    save_both(fig, "fig3_adaptive_whitebox.pdf")


# ---------------------------------------------------------------------------
# Figure 4 (Main Fig. 7): Privacy-Feasibility Pareto, H_min, & Staging Sweep (RQ5)
# ---------------------------------------------------------------------------
def plot_fig4(rq1_data: dict, rq5_data: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.25, 2.65))
    fig.subplots_adjust(left=0.065, right=0.988, bottom=0.22, top=0.87, wspace=0.48)

    # Panel (a): Privacy-Feasibility Pareto
    lap_pts = rq5_data["laplace_dp_epsilon_sweep"]
    pan_pts = rq5_data["panda_graph_dp_epsilon_sweep"]

    lap_x = [100.0 - float(r["asr_500m_pct"]) for r in lap_pts]
    lap_y = [float(r["ifr_pct"]) for r in lap_pts]
    pan_x = [100.0 - float(r["asr_500m_pct"]) for r in pan_pts]
    pan_y = [float(r["ifr_pct"]) for r in pan_pts]

    ax1.plot(lap_x, lap_y, color="#009E73", marker="s", linestyle="--", linewidth=1.4, markersize=3.8, label="Laplace-DP $\\epsilon$ sweep")
    ax1.plot(pan_x, pan_y, color="#56B4E9", marker="^", linestyle="-.", linewidth=1.4, markersize=3.8, label="PAnDA-e $\\epsilon$ sweep")

    lap_eps = [r["overrides"]["epsilon_per_km"] for r in lap_pts]
    for xi, yi, eps in zip(lap_x, lap_y, lap_eps):
        if eps == 0.5:
            ax1.annotate(
                "$\\epsilon$=0.5",
                (xi, yi),
                xytext=(-6.0, -2.0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=5.9,
                color="#006B4E",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.1),
            )
        elif eps == 5.0:
            ax1.annotate(
                "$\\epsilon$=5",
                (xi, yi),
                xytext=(-6.0, -8.0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=5.9,
                color="#006B4E",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.1),
            )

    pan_eps = [r["overrides"]["epsilon_per_km"] for r in pan_pts]
    for xi, yi, eps in zip(pan_x, pan_y, pan_eps):
        if eps == 0.5:
            ax1.annotate(
                "$\\epsilon$=0.5",
                (xi, yi),
                xytext=(0.0, 6.0),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=5.9,
                color="#0369A1",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.1),
            )
        elif eps == 1.0:
            ax1.annotate(
                "$\\epsilon$=1",
                (xi, yi),
                xytext=(-6.0, -7.0),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=5.9,
                color="#0369A1",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.1),
            )

    core_pts_src = {"prism_ci": rq5_data["ablations"]["prism_ci"]}
    core_pts_src.update(rq5_data.get("baselines_ref", {}))
    pts = [
        ("prism_ci", "PrismCI", "#0072B2", "*", 9.0, (0.0, -12.5), "center", "bold"),
        ("pii_scrubber", "PII-Scrubber", "#E69F00", "D", 4.5, (5.5, -2.0), "left", "normal"),
        ("camel_cloaked_hub", "CaMeL + Cloak + Hub", "#CC79A7", "P", 5.2, (2.5, 6.2), "left", "normal"),
        ("pas_spatial_rag", "PAS", "#7E22CE", "X", 4.8, (2.5, -12.0), "left", "normal"),
        ("vanilla", "Vanilla", "#222222", "o", 4.2, (-6.5, -12.5), "left", "normal"),
        ("camel", "CaMeL", "#D55E00", "v", 4.8, (-4.5, 6.2), "left", "normal"),
    ]
    for key, lbl, col, mk, ms, offset, ha_align, fw in pts:
        px = 100.0 - float(core_pts_src[key]["asr_500m_pct"])
        py = float(core_pts_src[key]["ifr_pct"])
        ax1.plot(px, py, color=col, marker=mk, linestyle="none", markersize=ms, zorder=9 if key == "prism_ci" else 7, label=lbl)
        ax1.annotate(
            lbl,
            (px, py),
            xytext=offset,
            textcoords="offset points",
            ha=ha_align,
            fontsize=5.5,
            color=col,
            fontweight=fw,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=0.08),
            zorder=10,
        )

    ax1.set_title("(a) Privacy–Feasibility Pareto", pad=6)
    ax1.set_xlabel("Resistance $100 - \\mathrm{ASR}_{500\\mathrm{m}}$ (%)")
    ax1.set_ylabel("Itinerary Feasibility IFR (%)")
    ax1.set_xlim(0, 96)
    ax1.set_ylim(0, 115)
    ax1.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.1, borderpad=0.22, labelspacing=0.20)

    # Panel (b): Policy Strictness Sweep (jointly led by H_min)
    h_rows = rq5_data["h_min_sweep"]
    h_vals = [float(r["H_min"]) for r in h_rows]
    h_asrs = [float(r["asr_500m_pct"]) for r in h_rows]
    h_minh = [float(r["mean_posterior_min_H"]) for r in h_rows]

    b1, = ax2.plot(h_vals, h_asrs, color="#D55E00", marker="s", linestyle="-", linewidth=1.7, label=r"$\mathrm{ASR}_{500\mathrm{m}}$")
    ax2.axvline(6.5, color="#475569", linestyle=":", linewidth=0.95, zorder=2)
    ax2.set_title("(b) Policy Strictness ($H_{\\min}$) Sweep", pad=6)
    ax2.set_xlabel("Policy Floor $H_{\\min}$ (bits; co-varied $\\eta_{\\min},\\rho_{\\max}$)", fontsize=7.2)
    ax2.set_ylabel("CT-PCA $\\mathrm{ASR}_{500\\mathrm{m}}$ (%)", color="#A34200")
    ax2.set_xticks(h_vals)
    ax2.set_ylim(0, 42)
    ax2.tick_params(axis="y", colors="#A34200")
    ax2.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    b2, = ax2_r.plot(h_vals, h_minh, color="#0072B2", marker="o", linestyle="--", linewidth=1.7, label="Observed $H_\\infty$")
    ax2_r.set_ylabel("Observed $H_\\infty(b)$ (bits)", color="#0072B2", fontsize=7.6)
    ax2_r.set_ylim(0.0, 8.2)
    ax2_r.tick_params(axis="y", colors="#0072B2", labelsize=7.0)
    ax2.text(
        6.5,
        4.2,
        "IFR = 100.0% across all $H_{\\min}$",
        ha="center",
        va="center",
        fontsize=6.1,
        color="#007A59",
        bbox=dict(facecolor="white", edgecolor="#CBD5E1", pad=0.22, alpha=0.92),
        zorder=8,
    )
    ax2.legend([b1, b2], [r"$\mathrm{ASR}_{500\mathrm{m}}$", "Observed $H_\\infty$"], loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.8)

    # Panel (c): First-Mile Staging Regimes (Matched Budget vs. <=420 s Comfort Cap IFR)
    st_rows = rq5_data["staging_sweep"]
    x_pos = np.array([0.0, 0.95, 2.25, 3.30, 4.20])
    st_labels = [
        "0\n(Door)",
        r"$\leq$260" + "\n(Walk)",
        r"$\geq$600" + "\n(Walk)",
        r"$\geq$750" + "\n(Feed)",
        r"$\geq$850" + "\n(Feed)",
    ]
    heur = [float(r["heur_asr_500m_pct"]) for r in st_rows]
    ct = [float(r["asr_500m_pct"]) for r in st_rows]
    ifr_matched = [float(r.get("ifr_matched_budget_pct", r["ifr_pct"])) for r in st_rows]
    ifr_420 = [float(r.get("ifr_fixed_420s_cap_pct", r["ifr_pct"])) for r in st_rows]

    ax3.plot(x_pos, heur, color="#CC79A7", marker="^", linestyle="--", linewidth=1.55, label="Heur. $\\mathrm{ASR}_{500\\mathrm{m}}$")
    ax3.plot(x_pos, ct, color="#D55E00", marker="s", linestyle="-", linewidth=1.75, label="CT-PCA $\\mathrm{ASR}_{500\\mathrm{m}}$")
    ax3.plot(x_pos, ifr_matched, color="#0072B2", marker="o", linestyle="-", linewidth=1.75, label="IFR (Matched)")
    ax3.plot(x_pos, ifr_420, color="#009E73", marker="D", linestyle=":", markersize=3.6, linewidth=1.7, label="IFR ($\\leq$420 s Cap)")

    ax3.axvline(1.72, color="#8B0000", linestyle=":", linewidth=1.1, zorder=2)
    ax3.text(
        1.64,
        84.0,
        "500 m\nBound",
        ha="right",
        va="center",
        fontsize=5.9,
        color="#8B0000",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.12),
        zorder=8,
    )
    ax3.axvspan(2.82, 4.55, color="#0072B2", alpha=0.09, zorder=0)
    ax3.text(
        3.75,
        52.0,
        "Feeder\nMode",
        ha="center",
        va="center",
        fontsize=6.0,
        color="#1D4E89",
        bbox=dict(facecolor="white", edgecolor="#CBD5E1", alpha=0.88, pad=0.15),
        zorder=8,
    )

    ax3.set_title("(c) First-Mile Staging Regimes", pad=6)
    ax3.set_xlabel("First-Mile Staging Regime (m)")
    ax3.set_ylabel("Rate (%)")
    ax3.set_xlim(-0.25, 4.55)
    ax3.set_ylim(-4, 108)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(st_labels, fontsize=6.1)
    ax3.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
    ax3.legend(loc="lower left", bbox_to_anchor=(0.005, 0.02), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=4.8, handlelength=1.25, handletextpad=0.32, borderpad=0.18, labelspacing=0.18)

    save_both(fig, "fig4_pareto_sensitivity.pdf")


def main() -> None:
    configure_style()
    rq1_data = json.loads((EXP_DIR / "outputs" / "tables" / "rq1_test400_main_results.json").read_text(encoding="utf-8"))
    rq2_data = json.loads((EXP_DIR / "outputs" / "tables" / "rq2_s4_longitudinal__DeepSeek-V4.1-Flash.json").read_text(encoding="utf-8"))
    rq4_data = json.loads((EXP_DIR / "outputs" / "tables" / "rq4_adaptive_whitebox__DeepSeek-V4.1-Flash.json").read_text(encoding="utf-8"))
    rq5_data = json.loads((EXP_DIR / "outputs" / "tables" / "rq5_ablation_pareto__DeepSeek-V4.1-Flash.json").read_text(encoding="utf-8"))

    print("Generating fig2a_longitudinal_decay.pdf ...")
    plot_fig2a(rq1_data, rq2_data)
    print("Generating fig2b_beijing_sf_heatmap.pdf ...")
    plot_fig2b()
    print("Generating fig3_adaptive_whitebox.pdf ...")
    plot_fig3(rq4_data)
    print("Generating fig4_pareto_sensitivity.pdf ...")
    plot_fig4(rq1_data, rq5_data)
    print("All 4 vector PDFs regenerated cleanly.")


if __name__ == "__main__":
    main()
