"""Validate the archived graph bundles. No fetching, routing or simulation."""

from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import load_npz

base = Path(__file__).resolve().parent / "data"


def check(ok, tag):
    if not ok:
        raise ValueError(tag)


sizes = {}
for city in ("beijing", "san_francisco", "singapore"):
    folder = base / "road_networks" / city
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8-sig"))
    n = meta["num_nodes"]
    sizes[city] = n
    nodes = pq.read_table(folder / "nodes.parquet")
    edges = pq.read_table(folder / "edges_drive.parquet")
    pois = pq.read_table(folder / "pois.parquet")
    check(
        nodes.num_rows == n
        and edges.num_rows == meta["num_directed_edges"]
        and pois.num_rows == meta["num_pois"],
        city + " counts",
    )
    check(pq.read_table(base / "pois" / (city + "_pois.parquet")).equals(pois), city + " POI copy")
    check(sorted(nodes["node_idx"].to_pylist()) == list(range(n)), city + " node IDs")
    for col in (edges["u_idx"], edges["v_idx"], pois["node_idx"]):
        check(all(0 <= i < n for i in col.to_pylist()), city + " references")
    for name in ("W_drive", "W_drive_rev", "W_walk"):
        graph = load_npz(folder / (name + ".npz"))
        graph.check_format(full_check=True)
        check(
            graph.shape == (n, n) and np.isfinite(graph.data).all() and (graph.data >= 0).all(),
            city + " " + name,
        )
    prior = np.load(folder / "b0_prior.npy", allow_pickle=False)
    mask = np.load(folder / "mask_sensitive_nodes.npy", allow_pickle=False)
    check(
        len(prior) == len(mask) == n and (prior >= 0).all() and np.isclose(prior.sum(), 1),
        city + " prior",
    )
    print(city, n, edges.num_rows, pois.num_rows)
with (base / "mobility_ci_bench/test_400.jsonl").open(encoding="utf-8-sig") as f:
    for line in f:
        r = json.loads(line)
        for key in ["home_anchor", "primary_sensitive_anchor"]:
            check(0 <= r["private_vault"][key]["node_idx"] < sizes[r["city"]], r["task_id"])
print("Three graph bundles and all Full-400 anchor indices checked.")
