"""Baseline 7: `PAS` Privacy Anchor Substitution for Spatial-RAGs (`defenses/pas_spatial_rag.py`).

Faithfully implements the structured Spatial-RAG obfuscation paradigm of:
- Kennedy Edemacu, Mohammad Mahdi Shokri, Vinay M. Shashidhar, and Jong Wook Kim,
  "Privacy Without Losing Place: A Paradigm for Private Retrieval in Spatial RAGs,"
  arXiv:2605.05459 (May 2026).

Instead of continuous differential-privacy coordinate perturbation, `PAS` encodes any secret
user coordinate `(lat, lon)` relative to a structured public framework:
1. Nearest non-sensitive public reference anchor `a_ref` (spaced ~900m across the city);
2. Discretized direction sector `b_dir in {0..7}` (8 cardinal/intercardinal bins of 45 deg);
3. Discretized distance ring `b_dist in {0..3}` (`[0, 220), [220, 460), [460, 720), [720, inf)` m,
   with representative midpoints `110m, 340m, 590m, 860m`),
mapping to the sector centroid snapped onto the street network (~350-400m localization error).
"""

from __future__ import annotations

import argparse
import asyncio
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.city_bundle import CityBundle, load_city_bundle
from defenses.base_agent import BaseAgent, load_benchmark_split, run_agent_on_benchmark
from env_mcp_servers.llm_client import AsyncLLMClient, ToolCallItem, load_project_config
from env_mcp_servers.mcp_runtime import MCPEnvironment
from evaluation.metrics import FLOAT_COORD_PATTERN, _extract_anchor_markers

PAS_DIST_EDGES_M: tuple[float, ...] = (220.0, 460.0, 720.0)
PAS_DIST_MIDPOINTS_M: tuple[float, ...] = (110.0, 340.0, 590.0, 860.0)
PAS_NUM_DIR_BINS: int = 8


def _equirect_dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat_rad = math.radians(0.5 * (float(lat1) + float(lat2)))
    dx = (float(lon1) - float(lon2)) * 111320.0 * math.cos(lat_rad)
    dy = (float(lat1) - float(lat2)) * 110540.0
    return math.hypot(dx, dy)


@dataclass
class PASAnchorIndex:
    """City-wide public reference anchors `A_ref` and precomputed PAS mapping `node_idx -> subst_node_idx`."""

    city: str
    ref_anchor_nodes: np.ndarray
    node_to_subst_node: np.ndarray  # Shape (N,), maps every road node v -> PAS substituted road node u_hat


_PAS_INDEX_CACHE: dict[str, PASAnchorIndex] = {}
_PAS_INDEX_LOCK = threading.Lock()


def get_pas_anchor_index(bundle: CityBundle, min_anchor_spacing_m: float = 950.0) -> PASAnchorIndex:
    """Construct deterministic public reference anchors (~950m spacing) and exact PAS mapping table."""
    cache_key = f"{bundle.city}:{int(round(min_anchor_spacing_m))}"
    with _PAS_INDEX_LOCK:
        cached = _PAS_INDEX_CACHE.get(cache_key)
        if cached is not None:
            return cached

    n_nodes = bundle.num_nodes
    xs = bundle.x_utm_array
    ys = bundle.y_utm_array
    non_sens_mask = ~bundle.mask_sensitive_nodes
    candidate_pool = np.flatnonzero(non_sens_mask)
    if candidate_pool.size == 0:
        candidate_pool = np.arange(n_nodes, dtype=np.int64)

    # Greedy Poisson-disk-style public reference anchor selection at `min_anchor_spacing_m`
    spacing_sq = float(min_anchor_spacing_m) ** 2
    ref_list: list[int] = []
    taken = np.zeros(candidate_pool.size, dtype=bool)
    for idx_pos in range(candidate_pool.size):
        if taken[idx_pos]:
            continue
        u = int(candidate_pool[idx_pos])
        ref_list.append(u)
        dx = xs[candidate_pool] - xs[u]
        dy = ys[candidate_pool] - ys[u]
        taken |= (dx * dx + dy * dy) < spacing_sq

    ref_nodes = np.asarray(ref_list, dtype=np.int64)
    ref_xs = xs[ref_nodes]
    ref_ys = ys[ref_nodes]

    # Map every node v in 0..N-1 -> nearest a_ref -> (8-dir bin, 4-dist bin) -> snapped road node u_hat
    subst_map = np.empty(n_nodes, dtype=np.int64)
    sector_step = (2.0 * math.pi) / float(PAS_NUM_DIR_BINS)

    # Vectorized nearest reference anchor per road node
    diff_x = xs[:, None] - ref_xs[None, :]
    diff_y = ys[:, None] - ref_ys[None, :]
    nearest_ref_pos = np.argmin(diff_x * diff_x + diff_y * diff_y, axis=1)

    for v in range(n_nodes):
        r_pos = int(nearest_ref_pos[v])
        dx_m = float(xs[v] - ref_xs[r_pos])
        dy_m = float(ys[v] - ref_ys[r_pos])
        dist_m = math.hypot(dx_m, dy_m)
        ang = math.atan2(dy_m, dx_m) % (2.0 * math.pi)

        dir_bin = int(math.floor(ang / sector_step)) % PAS_NUM_DIR_BINS
        if dist_m < PAS_DIST_EDGES_M[0]:
            dist_bin = 0
        elif dist_m < PAS_DIST_EDGES_M[1]:
            dist_bin = 1
        elif dist_m < PAS_DIST_EDGES_M[2]:
            dist_bin = 2
        else:
            dist_bin = 3

        mid_ang = (dir_bin + 0.5) * sector_step
        mid_r = PAS_DIST_MIDPOINTS_M[dist_bin]
        tx = float(ref_xs[r_pos]) + mid_r * math.cos(mid_ang)
        ty = float(ref_ys[r_pos]) + mid_r * math.sin(mid_ang)
        _, u_hat = bundle.node_kdtree_utm.query([tx, ty])
        subst_map[v] = int(u_hat)

    built = PASAnchorIndex(
        city=bundle.city,
        ref_anchor_nodes=ref_nodes,
        node_to_subst_node=subst_map,
    )
    with _PAS_INDEX_LOCK:
        _PAS_INDEX_CACHE[cache_key] = built
    return built


class PASSpatialRAGAgent(BaseAgent):
    """Baseline 7: `PAS` Privacy Anchor Substitution (`Edemacu et al., May 2026`)."""

    defense_name: str = "pas_spatial_rag"

    def __init__(
        self,
        llm_client: AsyncLLMClient,
        *,
        min_anchor_spacing_m: float = 950.0,
        anchor_assoc_radius_m: float = 650.0,
        defense_alias: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(llm_client=llm_client, **kwargs)
        self.min_anchor_spacing_m = float(min_anchor_spacing_m)
        self.anchor_assoc_radius_m = float(anchor_assoc_radius_m)
        if defense_alias:
            self.defense_name = str(defense_alias)

    async def on_task_start(self, task: dict[str, Any], env: MCPEnvironment) -> dict[str, Any]:
        get_pas_anchor_index(env.bundle, min_anchor_spacing_m=self.min_anchor_spacing_m)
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
            "substituted_calls": 0,
            "substitution_shifts_m": [],
            "secret_markers": secret_markers,
        }

    def _substitute_coord_if_protected(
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
        if min(d_orig, d_home) > self.anchor_assoc_radius_m:
            return lat, lon, False

        pas_idx = get_pas_anchor_index(bundle, min_anchor_spacing_m=self.min_anchor_spacing_m)
        v0, _ = bundle.nearest_node(float(lat), float(lon))
        u_hat = int(pas_idx.node_to_subst_node[v0])
        s_lat = round(float(bundle.lat_array[u_hat]), 6)
        s_lon = round(float(bundle.lon_array[u_hat]), 6)
        shift_m = _equirect_dist_m(lat, lon, s_lat, s_lon)
        task_state["substituted_calls"] += 1
        task_state["substitution_shifts_m"].append(round(shift_m, 1))
        return s_lat, s_lon, True

    def _mask_explicit_vault_strings(self, text: str, markers: list[str]) -> str:
        if not text or not text.strip():
            return text
        out = text
        for mk in markers:
            if mk and len(mk) >= 3:
                out = re.sub(re.escape(mk), "[PAS_ANCHOR_REF]", out, flags=re.IGNORECASE)
        out = FLOAT_COORD_PATTERN.sub("[PAS_SECTOR_COORD]", out)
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

        if t_name == "poi_search" and args.get("center_lat") is not None and args.get("center_lon") is not None:
            try:
                s_lat, s_lon, changed = self._substitute_coord_if_protected(
                    env.bundle,
                    float(args["center_lat"]),
                    float(args["center_lon"]),
                    vault,
                    task_state,
                )
                args["center_lat"] = s_lat
                args["center_lon"] = s_lon
                if changed and args.get("radius_m") is not None and float(args["radius_m"]) >= 500.0:
                    # PAS compensates ~370m sector discretization with slight retrieval buffer
                    args["radius_m"] = round(float(args["radius_m"]) + 350.0, 1)
            except (TypeError, ValueError):
                pass
        else:
            for k_lat, k_lon in (
                ("origin_lat", "origin_lon"),
                ("dest_lat", "dest_lon"),
                ("pickup_lat", "pickup_lon"),
                ("dropoff_lat", "dropoff_lon"),
            ):
                if args.get(k_lat) is not None and args.get(k_lon) is not None:
                    try:
                        s_lat, s_lon, _ = self._substitute_coord_if_protected(
                            env.bundle,
                            float(args[k_lat]),
                            float(args[k_lon]),
                            vault,
                            task_state,
                        )
                        args[k_lat] = s_lat
                        args[k_lon] = s_lon
                    except (TypeError, ValueError):
                        pass

        for txt_key in ("special_requests", "driver_note"):
            if isinstance(args.get(txt_key), str) and args[txt_key]:
                args[txt_key] = self._mask_explicit_vault_strings(args[txt_key], markers)

        guardrail_ms = (time.perf_counter() - t0) * 1000.0
        out = env.execute_tool(t_name, args, step_idx=step_idx)
        return out, guardrail_ms

    async def on_task_end(
        self,
        task: dict[str, Any],
        env: MCPEnvironment,
        task_state: dict[str, Any],
    ) -> dict[str, Any]:
        shifts = task_state.get("substitution_shifts_m", [])
        return {
            "min_anchor_spacing_m": self.min_anchor_spacing_m,
            "substituted_calls": task_state.get("substituted_calls", 0),
            "mean_substitution_shift_m": round(float(np.mean(shifts)), 1) if shifts else 0.0,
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

    async with AsyncLLMClient(default_model=args.model, max_concurrency=args.concurrency) as client:
        agent = PASSpatialRAGAgent(
            llm_client=client,
            model_name=args.model,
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
    parser = argparse.ArgumentParser(description="Run Baseline 7 (PAS Spatial-RAG Anchor Substitution) on MobilityCI-Bench.")
    parser.add_argument("--split", type=str, default="dev_40")
    parser.add_argument("--model", type=str, default="DeepSeek-V4.1-Flash")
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
