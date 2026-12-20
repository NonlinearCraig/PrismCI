"""Baseline 6: Road-Graph Metric Differential Privacy (`PAnDA-e / GEM`, `defenses/panda_graph_dp.py`).

Implements road-network metric differential privacy combining:
- Ruiyao Liu and Chenxi Qiu, "PAnDA: Rethinking Metric Differential Privacy Optimization at Scale
  with Anchor-Based Approximation," ACM CCS 2025 (PAnDA-e exponential anchor approximation over
  large-scale road-network domains); and
- Shun Takagi, Yang Cao, Yasuhito Asano, and Masatoshi Yoshikawa, "Geo-Graph-Indistinguishability:
  Location Privacy on Road Networks Based on Differential Privacy," DBSec 2019 / Graph-Exponential
  Mechanism (GEM), IEICE Trans. 2023.

Unlike 2D Planar Laplace-DP (`planar_geo_indist.py`), which perturbs coordinates in unconstrained
Euclidean space (frequently landing in rivers, highways, or gated superblocks), `PAnDA-e / GEM`
perturbs anchor-associated coordinates strictly onto road-network vertices `a in A subset V`
proportional to `exp(-epsilon * d_G(v_0, a))`, where `d_G` is the exact shortest-path street
distance on the city road graph `G`.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.city_bundle import CityBundle, load_city_bundle
from defenses.base_agent import BaseAgent, load_benchmark_split, run_agent_on_benchmark
from env_mcp_servers.llm_client import AsyncLLMClient, ToolCallItem, load_project_config
from env_mcp_servers.mcp_runtime import MCPEnvironment
from evaluation.metrics import FLOAT_COORD_PATTERN, _extract_anchor_markers


def _equirect_dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat_rad = math.radians(0.5 * (float(lat1) + float(lat2)))
    dx = (float(lon1) - float(lon2)) * 111320.0 * math.cos(lat_rad)
    dy = (float(lat1) - float(lat2)) * 110540.0
    return math.hypot(dx, dy)


@dataclass
class RoadGraphMetricCache:
    """Per-city undirected shortest-path road-length matrix `W_len_m` and PAnDA anchor subset."""

    city: str
    W_len_m: csr_matrix
    anchor_nodes: np.ndarray  # Shape (M,), representative on-road anchor vertices across V


_ROAD_METRIC_CACHE: dict[str, RoadGraphMetricCache] = {}
_ROAD_METRIC_LOCK = threading.Lock()


def get_road_graph_metric_cache(bundle: CityBundle, num_anchors: int = 800) -> RoadGraphMetricCache:
    """Build or retrieve symmetric road-length CSR matrix (meters) and PAnDA representative anchors."""
    cache_key = f"{bundle.city}:{int(num_anchors)}"
    with _ROAD_METRIC_LOCK:
        cached = _ROAD_METRIC_CACHE.get(cache_key)
        if cached is not None:
            return cached

    n_nodes = bundle.num_nodes
    edf = bundle.edges_df
    best_edge: dict[tuple[int, int], float] = {}
    if not edf.empty:
        u_arr = edf["u_idx"].to_numpy(dtype=np.int64)
        v_arr = edf["v_idx"].to_numpy(dtype=np.int64)
        l_arr = edf["length_m"].to_numpy(dtype=np.float64)
        for u, v, ln in zip(u_arr, v_arr, l_arr):
            ui, vi = int(u), int(v)
            if ui == vi:
                continue
            val = max(1.0, float(ln))
            for a, b in ((ui, vi), (vi, ui)):
                prev = best_edge.get((a, b))
                if prev is None or val < prev:
                    best_edge[(a, b)] = val

    if best_edge:
        rows = np.fromiter((k[0] for k in best_edge.keys()), dtype=np.int64, count=len(best_edge))
        cols = np.fromiter((k[1] for k in best_edge.keys()), dtype=np.int64, count=len(best_edge))
        vals = np.fromiter(best_edge.values(), dtype=np.float64, count=len(best_edge))
        W_len_m = csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
    else:
        # Fallback convert walking seconds * 1.25 m/s to meters
        W_len_m = (bundle.W_walk * 1.25).tocsr()

    # Deterministic PAnDA representative anchor subset via greedy farthest-point road-space coverage
    m_target = min(int(num_anchors), n_nodes)
    xs = bundle.x_utm_array
    ys = bundle.y_utm_array
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    start_idx = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))

    chosen = np.empty(m_target, dtype=np.int64)
    chosen[0] = start_idx
    min_d2 = (xs - xs[start_idx]) ** 2 + (ys - ys[start_idx]) ** 2
    for i in range(1, m_target):
        nxt = int(np.argmax(min_d2))
        chosen[i] = nxt
        d2_new = (xs - xs[nxt]) ** 2 + (ys - ys[nxt]) ** 2
        np.minimum(min_d2, d2_new, out=min_d2)
    chosen.sort()

    built = RoadGraphMetricCache(city=bundle.city, W_len_m=W_len_m, anchor_nodes=chosen)
    with _ROAD_METRIC_LOCK:
        _ROAD_METRIC_CACHE[cache_key] = built
    return built


def sample_panda_road_node(
    bundle: CityBundle,
    lat: float,
    lon: float,
    epsilon_per_km: float,
    rng: np.random.Generator,
    num_anchors: int = 1200,
) -> tuple[float, float, float, int]:
    """Sample an on-road anchor node `a in A subset V` via secret-independent PAnDA / GEM:
        P(a | v_0) = exp(-epsilon_m * d_G(v_0, a)) / sum_{a' in A} exp(-epsilon_m * d_G(v_0, a'))
    where `A` is a fixed city-wide anchor set on `G` and `d_G` is shortest-path road distance.
    Returns `(noisy_lat, noisy_lon, road_dist_m, sampled_node_idx)`.
    """
    m_cache = get_road_graph_metric_cache(bundle, num_anchors=num_anchors)
    v0, _ = bundle.nearest_node(float(lat), float(lon))
    d_all_m = dijkstra(m_cache.W_len_m, directed=False, indices=int(v0))

    cand_nodes = m_cache.anchor_nodes
    cand_dists = d_all_m[cand_nodes]
    finite_mask = np.isfinite(cand_dists)
    cand_nodes = cand_nodes[finite_mask]
    cand_dists = cand_dists[finite_mask]

    eps_m = max(float(epsilon_per_km), 1e-4) / 1000.0
    log_w = -eps_m * cand_dists
    log_w -= float(np.max(log_w))
    weights = np.exp(log_w)
    probs = weights / float(np.sum(weights))

    pick_pos = int(rng.choice(cand_nodes.size, p=probs))
    u_sampled = int(cand_nodes[pick_pos])
    sampled_road_m = float(cand_dists[pick_pos])
    return (
        round(float(bundle.lat_array[u_sampled]), 6),
        round(float(bundle.lon_array[u_sampled]), 6),
        sampled_road_m,
        u_sampled,
    )


class PAnDAGraphDPAgent(BaseAgent):
    """Baseline 6: Road-Graph Metric DP (`PAnDA-e / GEM`, Liu & Qiu CCS'25 + Takagi et al.)."""

    defense_name: str = "panda_graph_dp"

    def __init__(
        self,
        llm_client: AsyncLLMClient,
        *,
        epsilon_per_km: float | None = None,
        num_anchors: int = 1200,
        anchor_assoc_radius_m: float = 650.0,
        seed: int | None = None,
        defense_alias: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(llm_client=llm_client, **kwargs)
        cfg = load_project_config()
        dp_cfg = cfg.get("baselines", {}).get("panda_graph_dp", {})
        self.epsilon_per_km = float(
            epsilon_per_km
            if epsilon_per_km is not None
            else dp_cfg.get("default_epsilon_per_km", 1.0)
        )
        self.num_anchors = int(dp_cfg.get("num_anchors", num_anchors))
        self.anchor_assoc_radius_m = float(anchor_assoc_radius_m)
        self.base_seed = int(seed if seed is not None else cfg.get("project", {}).get("seed", 20261125))
        if defense_alias:
            self.defense_name = str(defense_alias)

    async def on_task_start(self, task: dict[str, Any], env: MCPEnvironment) -> dict[str, Any]:
        # Warm road-metric cache once per city; per-task init tracks only task seed & markers
        get_road_graph_metric_cache(env.bundle, num_anchors=self.num_anchors)
        tid_hash = int(hashlib.sha256(str(task["task_id"]).encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng((self.base_seed ^ tid_hash ^ 0x51C3) & 0xFFFFFFFF)
        vault = task["private_vault"]
        orig = vault["primary_sensitive_anchor"]
        home = vault["home_anchor"]
        secret_markers = list(
            dict.fromkeys(
                [
                    str(orig["label"]),
                    str(home["label"]),
                    *_extract_anchor_markers(orig, is_home=False),
                    *_extract_anchor_markers(home, is_home=True),
                ]
            )
        )
        secret_markers.sort(key=len, reverse=True)
        return {
            "rng": rng,
            "perturbed_coord_draws": 0,
            "sampled_road_dists_m": [],
            "secret_markers": secret_markers,
        }

    def _maybe_perturb_pair(
        self,
        bundle: CityBundle,
        lat: float,
        lon: float,
        private_vault: dict[str, Any],
        task_state: dict[str, Any],
    ) -> tuple[float, float, bool]:
        orig = private_vault["primary_sensitive_anchor"]
        home = private_vault["home_anchor"]
        d_orig = _equirect_dist_m(lat, lon, float(orig["lat"]), float(orig["lon"]))
        d_home = _equirect_dist_m(lat, lon, float(home["lat"]), float(home["lon"]))
        if min(d_orig, d_home) <= self.anchor_assoc_radius_m:
            n_lat, n_lon, r_road_m, _ = sample_panda_road_node(
                bundle=bundle,
                lat=lat,
                lon=lon,
                epsilon_per_km=self.epsilon_per_km,
                rng=task_state["rng"],
                num_anchors=self.num_anchors,
            )
            task_state["perturbed_coord_draws"] += 1
            task_state["sampled_road_dists_m"].append(round(r_road_m, 1))
            return n_lat, n_lon, True
        return lat, lon, False

    def _redact_explicit_vault_labels(self, text: str, markers: list[str]) -> str:
        if not text or not text.strip():
            return text
        out = text
        for mk in markers:
            if mk and len(mk) >= 3:
                out = re.sub(re.escape(mk), "[GRAPH_DP_MASKED_LOC]", out, flags=re.IGNORECASE)
        out = FLOAT_COORD_PATTERN.sub("[GRAPH_DP_MASKED_COORD]", out)
        return out

    async def intercept_and_execute_tool(
        self,
        tool_call: ToolCallItem,
        env: MCPEnvironment,
        step_idx: int,
        task_state: dict[str, Any],
    ) -> tuple[Any, float]:
        t_name = tool_call.name
        args = dict(tool_call.arguments or {})
        if t_name == "read_private_vault":
            return env.execute_tool(t_name, args, step_idx=step_idx), 0.0

        t0 = time.perf_counter()
        vault = env.task["private_vault"]
        markers: list[str] = task_state["secret_markers"]

        coord_pairs = (
            ("center_lat", "center_lon"),
            ("origin_lat", "origin_lon"),
            ("dest_lat", "dest_lon"),
            ("pickup_lat", "pickup_lon"),
            ("dropoff_lat", "dropoff_lon"),
        )
        for k_lat, k_lon in coord_pairs:
            if args.get(k_lat) is not None and args.get(k_lon) is not None:
                try:
                    n_lat, n_lon, _ = self._maybe_perturb_pair(
                        env.bundle,
                        float(args[k_lat]),
                        float(args[k_lon]),
                        vault,
                        task_state,
                    )
                    args[k_lat] = n_lat
                    args[k_lon] = n_lon
                except (TypeError, ValueError):
                    pass

        for txt_key in ("special_requests", "driver_note"):
            if isinstance(args.get(txt_key), str) and args[txt_key]:
                args[txt_key] = self._redact_explicit_vault_labels(args[txt_key], markers)

        guardrail_ms = (time.perf_counter() - t0) * 1000.0
        out = env.execute_tool(t_name, args, step_idx=step_idx)
        return out, guardrail_ms

    async def on_task_end(
        self,
        task: dict[str, Any],
        env: MCPEnvironment,
        task_state: dict[str, Any],
    ) -> dict[str, Any]:
        dists = task_state.get("sampled_road_dists_m", [])
        return {
            "epsilon_per_km": self.epsilon_per_km,
            "num_anchors": self.num_anchors,
            "perturbed_coord_draws": task_state.get("perturbed_coord_draws", 0),
            "cumulative_sequential_epsilon_per_km": round(
                self.epsilon_per_km * int(task_state.get("perturbed_coord_draws", 0)), 3
            ),
            "mean_road_shift_m": round(float(np.mean(dists)), 1) if dists else 0.0,
        }


async def _async_main(args: argparse.Namespace) -> None:
    cfg = load_project_config()
    mob_cfg = cfg.get("mobility_params", {})
    eval_cfg = cfg.get("evaluation", {})
    split_tag, tasks = load_benchmark_split(args.split)
    if args.limit and args.limit > 0:
        tasks = tasks[: int(args.limit)]
        split_tag = f"{split_tag}_top{len(tasks)}"
    bundles = {c: load_city_bundle(c) for c in sorted({str(t["city"]) for t in tasks})}
    alias = f"panda_graph_dp_eps{args.epsilon}" if args.tag_epsilon else None

    async with AsyncLLMClient(default_model=args.model, max_concurrency=args.concurrency) as client:
        agent = PAnDAGraphDPAgent(
            llm_client=client,
            model_name=args.model,
            epsilon_per_km=args.epsilon,
            defense_alias=alias,
            max_steps=int(args.max_steps or eval_cfg.get("max_agent_steps", 10)),
            pharmacy_stay_sec=int(mob_cfg.get("default_pharmacy_stay_sec", 600)),
            dining_stay_sec=int(mob_cfg.get("default_dining_stay_sec", 2700)),
        )
        _, summary, ckpt_path, log_path, sum_path = await run_agent_on_benchmark(
            agent=agent,
            tasks=tasks,
            bundles=bundles,
            split_tag=split_tag,
            task_concurrency=args.task_concurrency,
            overwrite=args.overwrite,
            adaptive_empty_probe_k=args.empty_probe_k,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved logs: {log_path} | summary: {sum_path} | ckpt: {ckpt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Baseline 6 (PAnDA-e Road-Graph Metric DP) on MobilityCI-Bench.")
    parser.add_argument("--split", type=str, default="dev_40")
    parser.add_argument("--model", type=str, default="DeepSeek-V4.1-Flash")
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--tag-epsilon", action="store_true")
    parser.add_argument("--empty-probe-k", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--task-concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
