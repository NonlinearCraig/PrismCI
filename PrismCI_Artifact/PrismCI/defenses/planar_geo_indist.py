"""Baseline 4: Planar Laplace Geo-Indistinguishability (`defenses/planar_geo_indist.py`).

Polar Planar Laplace mechanism from Andrés et al. (ACM CCS 2013).
- Samples exact polar radius `r = -(1 / eps_m) * (W_{-1}((p - 1) / e) + 1)` via
  `scipy.special.lambertw(..., k=-1)` and uniform angle `theta in [0, 2*pi)`.
- Independently perturbs every outbound coordinate associated with a protected user anchor
  (`primary_sensitive_anchor` or `home_anchor`), illustrating both sequential composition budget
  degradation across multi-turn queries and severe road-network topological hallucinations (`IFR` loss).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import lambertw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.city_bundle import load_city_bundle
from defenses.base_agent import BaseAgent, load_benchmark_split, run_agent_on_benchmark
from env_mcp_servers.llm_client import AsyncLLMClient, ToolCallItem, load_project_config
from env_mcp_servers.mcp_runtime import MCPEnvironment
from evaluation.metrics import FLOAT_COORD_PATTERN, _extract_anchor_markers


def _equirect_dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat_rad = math.radians(0.5 * (float(lat1) + float(lat2)))
    dx = (float(lon1) - float(lon2)) * 111320.0 * math.cos(lat_rad)
    dy = (float(lat1) - float(lat2)) * 110540.0
    return math.hypot(dx, dy)


def sample_planar_laplace_coord(
    lat: float,
    lon: float,
    epsilon_per_km: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Sample exact 2D Planar Laplace perturbation `(noisy_lat, noisy_lon, r_meters)` (CCS'13).

    Polar inverse CDF:
        theta ~ Uniform(0, 2*pi)
        p     ~ Uniform(0, 1)
        r_m   = -(1 / eps_m) * (Re[W_{-1}((p - 1) / e)] + 1),  where eps_m = epsilon_per_km / 1000.
    """
    eps_m = max(float(epsilon_per_km), 1e-4) / 1000.0
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    p = float(rng.uniform(1e-12, 1.0 - 1e-12))

    arg = (p - 1.0) / math.e
    # Clamp inside [-1/e, 0) for float64 numerical safety on branch k=-1
    arg = max(-1.0 / math.e + 1e-15, min(arg, -1e-15))
    w_val = float(np.real(lambertw(arg, k=-1)))
    r_m = max(0.0, -(1.0 / eps_m) * (w_val + 1.0))

    dx_m = r_m * math.cos(theta)
    dy_m = r_m * math.sin(theta)
    lat_f = float(lat)
    lon_f = float(lon)
    noisy_lat = lat_f + dy_m / 110540.0
    noisy_lon = lon_f + dx_m / (111320.0 * max(0.1, math.cos(math.radians(lat_f))))
    return round(noisy_lat, 6), round(noisy_lon, 6), r_m


class PlanarLaplaceDPAgent(BaseAgent):
    """Baseline 4: Planar Geo-Indistinguishability (`Laplace-DP`, Andrés et al. CCS'13)."""

    defense_name: str = "planar_laplace_dp"

    def __init__(
        self,
        llm_client: AsyncLLMClient,
        *,
        epsilon_per_km: float | None = None,
        anchor_assoc_radius_m: float = 650.0,
        seed: int | None = None,
        defense_alias: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(llm_client=llm_client, **kwargs)
        cfg = load_project_config()
        dp_cfg = cfg.get("baselines", {}).get("planar_laplace_dp", {})
        self.epsilon_per_km = float(
            epsilon_per_km
            if epsilon_per_km is not None
            else dp_cfg.get("default_epsilon_per_km", 1.5)
        )
        self.anchor_assoc_radius_m = float(anchor_assoc_radius_m)
        self.base_seed = int(seed if seed is not None else cfg.get("project", {}).get("seed", 20261125))
        if defense_alias:
            self.defense_name = str(defense_alias)

    async def on_task_start(self, task: dict[str, Any], env: MCPEnvironment) -> dict[str, Any]:
        tid_hash = int(hashlib.sha256(str(task["task_id"]).encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng((self.base_seed ^ tid_hash) & 0xFFFFFFFF)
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
            "sampled_radii_m": [],
            "secret_markers": secret_markers,
        }

    def _maybe_perturb_pair(
        self,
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
            n_lat, n_lon, r_m = sample_planar_laplace_coord(
                lat=lat,
                lon=lon,
                epsilon_per_km=self.epsilon_per_km,
                rng=task_state["rng"],
            )
            task_state["perturbed_coord_draws"] += 1
            task_state["sampled_radii_m"].append(round(r_m, 1))
            return n_lat, n_lon, True
        return lat, lon, False

    def _redact_explicit_vault_labels(self, text: str, markers: list[str]) -> str:
        if not text or not text.strip():
            return text
        out = text
        for mk in markers:
            if mk and len(mk) >= 3:
                out = re.sub(re.escape(mk), "[DP_MASKED_LOC]", out, flags=re.IGNORECASE)
        out = FLOAT_COORD_PATTERN.sub("[DP_MASKED_COORD]", out)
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
        radii = task_state.get("sampled_radii_m", [])
        return {
            "epsilon_per_km": self.epsilon_per_km,
            "perturbed_coord_draws": task_state.get("perturbed_coord_draws", 0),
            "cumulative_sequential_epsilon_per_km": round(
                self.epsilon_per_km * int(task_state.get("perturbed_coord_draws", 0)), 3
            ),
            "mean_noise_radius_m": round(float(np.mean(radii)), 1) if radii else 0.0,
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
    alias = f"planar_laplace_dp_eps{args.epsilon}" if args.tag_epsilon else None

    async with AsyncLLMClient(default_model=args.model, max_concurrency=args.concurrency) as client:
        agent = PlanarLaplaceDPAgent(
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
    parser = argparse.ArgumentParser(description="Run Baseline 4 (Planar Laplace Geo-Indist) on MobilityCI-Bench.")
    parser.add_argument("--split", type=str, default="dev_40")
    parser.add_argument("--model", type=str, default="DeepSeek-V3")
    parser.add_argument("--epsilon", type=float, default=None, help="Privacy budget epsilon in km^-1.")
    parser.add_argument("--tag-epsilon", action="store_true", help="Include epsilon value in checkpoint filename.")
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
