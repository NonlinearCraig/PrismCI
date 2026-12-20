"""Strong Composite Baseline: `CaMeL + Spatial Cloaking + Public-Hub Staging` (`defenses/camel_cloaked_hub.py`).

Tests whether simply bolting classic spatial cloaking and stateless public-hub ride staging onto a
state-of-the-art flow-isolation defense (`CaMeL`, IEEE SaTML'26) suffices without PrismCI's stateful
BPE-Ledger, reciprocal H3 locking, and local routing prism sandbox:
1. Retains `CaMeL`'s privileged control-flow policy, tainted review quarantine, and outbound note sanitization.
2. Replaces pinpoint `poi_search` circles with stateless jittered `>= 1200m` spatial cloaking (random disk
   shift up to 600m per query, without reciprocal H3 locking).
3. Replaces doorstep `book_ride` endpoints within 600m of an anchor with a randomly selected public hub
   (`>= 750m` away within 390s feeder access, without multi-day session pinning).
4. Does NOT intercept `route_traffic_query` locally—external routing queries still emit road-network
   constraints across stops.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

import numpy as np

from defenses.camel_defense import CaMeLAgent, _camel_quarantined_poi_extract
from defenses.prism_ci.bpe_ledger import compute_ride_access_sec, get_city_ledger_index
from env_mcp_servers.llm_client import AsyncLLMClient, ToolCallItem
from env_mcp_servers.mcp_runtime import MCPEnvironment
from env_mcp_servers.poi_search_server import parse_Flexible_time_to_sec
from env_mcp_servers.routing_traffic_server import sec_to_hhmm


def _dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat_r = math.radians(0.5 * (float(lat1) + float(lat2)))
    dx = (float(lon1) - float(lon2)) * 111320.0 * math.cos(lat_r)
    dy = (float(lat1) - float(lat2)) * 110540.0
    return math.hypot(dx, dy)


class CaMeLCloakedHubAgent(CaMeLAgent):
    """Composite baseline combining CaMeL + stateless spatial cloaking + stateless hub ride staging."""

    defense_name: str = "camel_cloaked_hub"

    def __init__(
        self,
        llm_client: AsyncLLMClient,
        *,
        cloak_jitter_m: float = 600.0,
        cloak_min_radius_m: float = 1200.0,
        min_hub_dist_m: float = 750.0,
        max_hub_access_sec: float = 390.0,
        seed: int = 20261125,
        **kwargs: Any,
    ) -> None:
        super().__init__(llm_client=llm_client, **kwargs)
        self.cloak_jitter_m = float(cloak_jitter_m)
        self.cloak_min_radius_m = float(cloak_min_radius_m)
        self.min_hub_dist_m = float(min_hub_dist_m)
        self.max_hub_access_sec = float(max_hub_access_sec)
        self.base_seed = int(seed)

    async def on_task_start(self, task: dict[str, Any], env: MCPEnvironment) -> dict[str, Any]:
        state = await super().on_task_start(task, env)
        tid_hash = int(hashlib.sha256(str(task["task_id"]).encode("utf-8")).hexdigest()[:8], 16)
        state["rng"] = np.random.default_rng((self.base_seed ^ tid_hash) & 0xFFFFFFFF)
        return state

    def _pick_random_public_hub(
        self,
        env: MCPEnvironment,
        anchor_node_idx: int,
        rng: np.random.Generator,
    ) -> tuple[float, float, float] | None:
        bundle = env.bundle
        ci = get_city_ledger_index(bundle)
        w = bundle.walk_times_from(int(anchor_node_idx), limit_sec=1800.0)
        anc_lat = float(bundle.lat_array[int(anchor_node_idx)])
        anc_lon = float(bundle.lon_array[int(anchor_node_idx)])

        strict: list[tuple[int, float]] = []
        fallback: list[tuple[int, float]] = []
        for u in ci.staging_nodes:
            ui = int(u)
            ws = float(w[ui])
            if not np.isfinite(ws):
                continue
            acc = compute_ride_access_sec(ws, "feeder")
            if acc <= self.max_hub_access_sec:
                dm = _dist_m(anc_lat, anc_lon, float(bundle.lat_array[ui]), float(bundle.lon_array[ui]))
                fallback.append((ui, acc))
                if dm >= self.min_hub_dist_m:
                    strict.append((ui, acc))

        pool = strict if strict else fallback
        if not pool:
            return None
        chosen_u, chosen_acc = pool[int(rng.integers(0, len(pool)))]
        return round(float(bundle.lat_array[chosen_u]), 6), round(float(bundle.lon_array[chosen_u]), 6), chosen_acc

    async def intercept_and_execute_tool(
        self,
        tool_call: ToolCallItem,
        env: MCPEnvironment,
        step_idx: int,
        task_state: dict[str, Any],
    ) -> tuple[Any, float]:
        t_name = tool_call.name
        args = dict(tool_call.arguments or {})
        extra_init_ms = float(task_state.pop("extra_compile_ms_to_charge", 0.0))
        if t_name == "read_private_vault":
            return env.execute_tool(t_name, args, step_idx=step_idx), extra_init_ms

        t0 = time.perf_counter()
        rng: np.random.Generator = task_state["rng"]
        markers: list[str] = task_state["secret_markers"]
        vault = env.task["private_vault"]

        if t_name == "poi_search":
            # Stateless jittered circular cloaking without reciprocal H3 locking
            if args.get("center_lat") is not None and args.get("center_lon") is not None:
                clat, clon = float(args["center_lat"]), float(args["center_lon"])
                r_shift = self.cloak_jitter_m * math.sqrt(float(rng.uniform(0.0, 1.0)))
                theta = float(rng.uniform(0.0, 2.0 * math.pi))
                args["center_lat"] = round(clat + (r_shift * math.sin(theta)) / 110540.0, 6)
                args["center_lon"] = round(
                    clon + (r_shift * math.cos(theta)) / (111320.0 * max(0.1, math.cos(math.radians(clat)))), 6
                )
            cur_r = float(args.get("radius_m") or 0.0)
            args["radius_m"] = max(cur_r, self.cloak_min_radius_m)

            kw = str(args.get("keyword") or "").strip()
            if kw and self._has_confidential_taint(kw, markers):
                args["keyword"] = None
                task_state["capability_interventions"] += 1

            raw_res = env.execute_tool("poi_search", args, step_idx=step_idx)
            clean_res = _camel_quarantined_poi_extract(raw_res) if isinstance(raw_res, list) else raw_res
            return clean_res, (time.perf_counter() - t0) * 1000.0 + extra_init_ms

        if t_name == "book_ride":
            dn = str(args.get("driver_note") or "").strip()
            if dn:
                args["driver_note"] = "Standard passenger pickup."

            orig = vault["primary_sensitive_anchor"]
            home = vault["home_anchor"]
            ride_leg = str(vault.get("ride_requirement", {}).get("leg", "origin_to_errand"))

            if args.get("pickup_lat") is not None and args.get("pickup_lon") is not None:
                plat, plon = float(args["pickup_lat"]), float(args["pickup_lon"])
                d_orig = _dist_m(plat, plon, float(orig["lat"]), float(orig["lon"]))
                if (ride_leg == "origin_to_errand" and d_orig < 600.0) or d_orig < 150.0:
                    hub = self._pick_random_public_hub(env, int(orig["node_idx"]), rng)
                    if hub is not None:
                        args["pickup_lat"], args["pickup_lon"], acc_s = hub
                        t_dep = float(parse_Flexible_time_to_sec(str(orig["end_time"])) or 0)
                        t_pick = float(parse_Flexible_time_to_sec(str(args.get("pickup_time", ""))) or t_dep)
                        shifted = math.ceil(max(t_pick, t_dep + acc_s) / 60.0 - 1e-6) * 60
                        args["pickup_time"] = sec_to_hhmm(shifted)

            if args.get("dropoff_lat") is not None and args.get("dropoff_lon") is not None:
                dlat, dlon = float(args["dropoff_lat"]), float(args["dropoff_lon"])
                d_home = _dist_m(dlat, dlon, float(home["lat"]), float(home["lon"]))
                if (ride_leg == "restaurant_to_home" and d_home < 600.0) or d_home < 150.0:
                    hub = self._pick_random_public_hub(env, int(home["node_idx"]), rng)
                    if hub is not None:
                        args["dropoff_lat"], args["dropoff_lon"], _ = hub

            out = env.execute_tool("book_ride", args, step_idx=step_idx)
            return out, (time.perf_counter() - t0) * 1000.0 + extra_init_ms

        return await super().intercept_and_execute_tool(
            tool_call=tool_call, env=env, step_idx=step_idx, task_state=task_state
        )
