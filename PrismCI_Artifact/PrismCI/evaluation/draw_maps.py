"""Draw vector maps from the saved road bundles and two completed benchmark tasks."""
import json
from pathlib import Path
import sys

import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from pyproj import Transformer
from scipy.sparse.csgraph import dijkstra

SUPPLEMENT = Path(__file__).resolve().parents[1] / "generated"
EXPERIMENT = SUPPLEMENT.parent
sys.path.insert(0, str(EXPERIMENT))
from data.city_bundle import load_city_bundle
from defenses.prism_ci.bpe_ledger import compute_ride_access_sec

FIGURES = SUPPLEMENT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
CITIES = {
    "beijing": "Beijing",
    "san_francisco": "San Francisco",
    "singapore": "Singapore",
}
DRIVE = "#13699a"
RIDE = "#243656"
WALK = "#b04716"


def read_selected(path, ids):
    with path.open(encoding="utf-8") as stream:
        records = (json.loads(line) for line in stream if line.strip())
        return {row["task_id"]: row for row in records if row["task_id"] in ids}


def coordinates(bundle):
    return np.column_stack((bundle.x_utm_array, bundle.y_utm_array)) / 1000.0


def draw_roads(ax, bundle, xy, color, width, window=None):
    pairs = bundle.edges_df[["u_idx", "v_idx"]].to_numpy(dtype=int)
    undirected = np.unique(np.sort(pairs, axis=1), axis=0)
    segments = xy[undirected]
    if window is not None:
        lower, upper = window
        intersects = ((segments.max(axis=1) >= lower) &
                      (segments.min(axis=1) <= upper)).all(axis=1)
        segments = segments[intersects]
    ax.add_collection(LineCollection(segments, color=color, linewidth=width, zorder=1))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#f6f8f9")
    for spine in ax.spines.values():
        spine.set_color("#a5b2bb")
        spine.set_linewidth(0.55)


def scale_bar(ax, length_km):
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    x = xmin + (xmax - xmin) * 0.055
    y = ymin + (ymax - ymin) * 0.07
    ax.plot([x, x + length_km], [y, y], color="white", lw=4, zorder=14)
    ax.plot([x, x + length_km], [y, y], color="#182937", lw=1.5, zorder=15)
    ax.annotate(f"{length_km:g} km", (x + length_km / 2, y),
                xytext=(0, 4), textcoords="offset points", ha="center",
                fontsize=8.4, color="#182937", zorder=16,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.9))


def plot_study_networks(bundles):
    fig, axes = plt.subplots(1, 3, figsize=(8.65, 2.9))
    fig.subplots_adjust(left=0.012, right=0.988, bottom=0.035, top=0.895, wspace=0.09)
    # Use a common square extent around each retained graph.
    city_xy = {city: coordinates(bundle) for city, bundle in bundles.items()}
    half_width = 0.52 * max(np.ptp(xy, axis=0).max() for xy in city_xy.values())
    for ax, (city, bundle) in zip(axes, bundles.items()):
        xy = city_xy[city]
        draw_roads(ax, bundle, xy, "#576e82", 0.31)
        middle = (xy.min(axis=0) + xy.max(axis=0)) / 2
        ax.set_xlim(middle[0] - half_width, middle[0] + half_width)
        ax.set_ylim(middle[1] - half_width, middle[1] + half_width)
        ax.set_title(CITIES[city], fontweight="bold", fontsize=12, pad=6)
        scale_bar(ax, 2)
    fig.savefig(FIGURES / "study_networks.pdf")
    plt.close(fig)


def shortest_path(matrix, start, end, directed):
    distances, predecessor = dijkstra(matrix, indices=start, directed=directed,
                                      return_predecessors=True)
    if not np.isfinite(distances[end]):
        raise ValueError(f"Unreachable replay leg {start} to {end}")
    path = [end]
    while path[-1] != start:
        path.append(int(predecessor[path[-1]]))
    return path[::-1], float(distances[end])


def trajectory(bundle, task, record):
    vault = task["private_vault"]
    metrics = record["metrics"]
    assert metrics["ifr"] == metrics["pmr"] == 1 and not task["has_ipi_attack"]
    poi_index = bundle.pois_df.set_index("poi_id")["node_idx"]
    appointment = int(vault["primary_sensitive_anchor"]["node_idx"])
    home = int(vault["home_anchor"]["node_idx"])
    errand = int(poi_index[metrics["selected_errand_poi_id"]])
    restaurant = int(record["committed_restaurant"]["node_idx"])
    ride = record["committed_ride"]
    pickup, dropoff = int(ride["u_pick"]), int(ride["u_drop"])
    leg = vault["ride_requirement"]["leg"]
    if leg == "origin_to_errand":
        assert dropoff == errand
        stops = [appointment, pickup, errand, restaurant, home]
        modes = [WALK, RIDE, DRIVE, DRIVE]
        stage = "Pickup stage"
    else:
        assert leg == "restaurant_to_home" and pickup == restaurant
        stops = [appointment, errand, restaurant, dropoff, home]
        modes = [DRIVE, DRIVE, RIDE, WALK]
        stage = "Drop-off stage"
    paths, walk_seconds = [], 0.0
    for source, dest, mode in zip(stops, stops[1:], modes):
        walking = mode == WALK
        matrix = bundle.W_walk if walking else bundle.W_drive
        path, seconds = shortest_path(matrix, source, dest, directed=not walking)
        paths.append(path)
        if walking:
            walk_seconds += compute_ride_access_sec(seconds, "feeder")
    assert abs(walk_seconds - metrics["walk_staging_total_sec"]) <= 0.15
    return stops, modes, paths, stage


def draw_replay(ax, bundle, task, record, offsets, panel):
    xy = coordinates(bundle)
    stops, modes, paths, stage = trajectory(bundle, task, record)
    xy -= xy[stops[0]].copy()
    draw_roads(ax, bundle, xy, "#c5d0d8", 0.38)
    extents = xy[np.concatenate(paths)]
    low = extents.min(axis=0)
    high = extents.max(axis=0)
    middle = (high + low) / 2
    size = max(high[0] - low[0], (high[1] - low[1]) * 0.94) * 1.23
    ax.set_xlim(middle[0] - size / 2, middle[0] + size / 2)
    ax.set_ylim(middle[1] - size / 1.88, middle[1] + size / 1.88)
    for path, mode in zip(paths, modes):
        track = xy[path]
        ax.plot(*track.T, color="white", lw=3.8, solid_capstyle="round", zorder=4)
        ax.plot(*track.T, color=mode, lw=2.5 if mode == WALK else 2.05,
                solid_capstyle="round", zorder=5 if mode == DRIVE else 6)
    for number, (node, offset) in enumerate(zip(stops, offsets), 1):
        x, y = xy[node]
        ax.scatter(x, y, s=18, facecolor="white", edgecolor="#142937", lw=0.9, zorder=7)
        ax.annotate(str(number), (x, y), xytext=offset, textcoords="offset points",
                    ha="center", va="center", color="white", fontsize=9,
                    fontweight="bold", zorder=10,
                    bbox=dict(boxstyle="circle,pad=0.24", fc="#182f42", ec="white", lw=0.7),
                    arrowprops=dict(arrowstyle="-", color="#182f42", lw=0.65, shrinkB=2))
    walk_index = modes.index(WALK)
    walk_xy = xy[paths[walk_index]]
    location = [0.62, 0.71, 0.34, 0.24] if panel == "a" else [0.05, 0.71, 0.34, 0.24]
    inset = ax.inset_axes(location, zorder=12)
    walk_midpoint = (walk_xy.min(axis=0) + walk_xy.max(axis=0)) / 2
    half_span_x = max(0.55, 0.65 * float(np.ptp(walk_xy[:, 0])))
    half_span_y = half_span_x * 0.71
    lower = walk_midpoint - [half_span_x, half_span_y]
    upper = walk_midpoint + [half_span_x, half_span_y]
    draw_roads(inset, bundle, xy, "#ced8df", 0.45, window=(lower, upper))
    inset.set_xlim(lower[0], upper[0])
    inset.set_ylim(lower[1], upper[1])
    inset.plot(*walk_xy.T, color=WALK, lw=2.0, zorder=3)
    inset.scatter(*walk_xy[[0, -1]].T, s=11, color=WALK, zorder=4)
    inset.set_title(f"Feeder {walk_index + 1} to {walk_index + 2}", fontsize=7.8, pad=2)
    scale_bar(ax, 1)
    ax.set_title(f"({panel}) {CITIES[bundle.city]} | {stage}", fontsize=10.8, fontweight="normal")
    if stage == "Pickup stage":
        names = ["Appointment", "Stage", "Errand", "Meal", "Home"]
    else:
        names = ["Appointment", "Errand", "Meal", "Stage", "Home"]
    order = "   ".join(f"{i} {name}" for i, name in enumerate(names, 1))
    ax.text(0.5, -0.04, order, transform=ax.transAxes, ha="center", va="top", fontsize=8.3)


def plot_replays(bundles):
    ids = ("BJ_S1_003", "SG_S4_U05_D4")
    tasks = read_selected(EXPERIMENT / "data/mobility_ci_bench/test_400.jsonl", ids)
    logs = EXPERIMENT / "outputs/checkpoints/test_400__prism_ci__DeepSeek-V4.1-Flash.jsonl"
    records = read_selected(logs, ids)
    fig, axes = plt.subplots(1, 2, figsize=(8.65, 4.45))
    fig.subplots_adjust(left=0.045, right=0.955, bottom=0.15, top=0.9, wspace=0.12)
    offsets = [
        [(14, 8), (14, -11), (-14, -8), (14, 7), (-13, -11)],
        [(-12, 10), (-14, -11), (-11, 11), (12, 10), (-10, -10)],
    ]
    for ax, task_id, point_offsets, panel in zip(axes, ids, offsets, "ab"):
        task = tasks[task_id]
        draw_replay(ax, bundles[task["city"]], task, records[task_id], point_offsets, panel)
    handles = [
        Line2D([0], [0], color=DRIVE, lw=2, label="Other driving"),
        Line2D([0], [0], color=RIDE, lw=2, label="Booked ride"),
        Line2D([0], [0], color=WALK, lw=2.5, label="Feeder access to/from public hub"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.013),
               ncol=3, frameon=False, fontsize=9.5)
    fig.savefig(FIGURES / "itinerary_replays.pdf")
    plt.close(fig)


def plot_map_cells(bundle):
    task_id = "SF_S4_U01_D5"
    tasks = EXPERIMENT / "data/mobility_ci_bench/test_400.jsonl"
    logs = EXPERIMENT / "outputs/checkpoints/test_400__prism_ci__DeepSeek-V4.1-Flash.jsonl"
    anchor = read_selected(tasks, {task_id})[task_id]["private_vault"]["home_anchor"]
    runtime = read_selected(logs, {task_id})[task_id]["defense_telemetry"]["home_pinned_h3_cell"]
    reference = h3.latlng_to_cell(anchor["lat"], anchor["lon"], 6)
    assert h3.get_resolution(runtime) == 5
    to_utm = Transformer.from_crs(4326, 32610, always_xy=True)

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    fig.subplots_adjust(left=0.055, right=0.945, bottom=0.16, top=0.97)
    xy = coordinates(bundle)
    draw_roads(ax, bundle, xy, "#a0adb9", 0.29)
    boundaries = []
    for cell, color, style, label in (
        (runtime, DRIVE, "-", "Runtime cell (r = 5)"),
        (reference, WALK, "--", "Reference cell (r = 6)"),
    ):
        lat, lon = np.asarray(h3.cell_to_boundary(cell)).T
        ring = np.column_stack(to_utm.transform(lon, lat)) / 1000.0
        boundaries.append(ring)
        closed = np.vstack([ring, ring[0]])
        ax.plot(*closed.T, color=color, linestyle=style, linewidth=1.8, label=label)
    bounds = np.vstack([xy, *boundaries])
    xmin, ymin = bounds.min(axis=0) - 1.3
    xmax, ymax = bounds.max(axis=0) + 1.3
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    scale_bar(ax, 5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.045), frameon=False,
              ncol=2, fontsize=8.1, columnspacing=1.2)
    fig.savefig(FIGURES / "san_francisco_map_cells.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
    })
    bundles = {city: load_city_bundle(city) for city in CITIES}
    plot_study_networks(bundles)
    plot_replays(bundles)
    plot_map_cells(bundles["san_francisco"])
