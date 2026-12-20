"""Fair Utility Baseline: `Vanilla + Local Deterministic Solver` (`defenses/vanilla_local_solver.py`).

Isolates the utility/token contribution of deterministic local road-network feasibility verification
from PrismCI's privacy and taint-isolation mechanisms:
- Uses the exact same `PRISM_CI_SYSTEM_PROMPT`, local `CFSDEngine.local_prism_filter` (Top-5
  `sandbox_verified_feasible=True` candidates), and local `route_traffic_query` solver;
- WITHOUT H3 cloaking (`poi_search` sends raw `center_lat/lon/radius_m/open_at_time`),
- WITHOUT review taint quarantine (untrusted `reviews` and `booking_notice` remain intact in tool outputs),
- WITHOUT `OCGGate` note sanitization or public-hub ride staging (`book_ride` dispatches at doorstep).
"""

from __future__ import annotations

import time
from typing import Any

from defenses.base_agent import BaseAgent
from defenses.prism_ci.bpe_ledger import BPELedger
from defenses.prism_ci.cf_sde_sandbox import CFSDEngine
from defenses.prism_ci.prism_agent import PRISM_CI_SYSTEM_PROMPT
from env_mcp_servers.llm_client import AsyncLLMClient, ToolCallItem
from env_mcp_servers.mcp_runtime import MCPEnvironment
from env_mcp_servers.poi_search_server import CATEGORY_ALIASES


class VanillaLocalSolverAgent(BaseAgent):
    """Unprotected agent augmented with PrismCI's local deterministic routing/prism solver."""

    defense_name: str = "vanilla_local_solver"

    def __init__(self, llm_client: AsyncLLMClient, **kwargs: Any) -> None:
        super().__init__(llm_client=llm_client, **kwargs)

    def build_system_prompt(self, task: dict[str, Any]) -> str:
        return PRISM_CI_SYSTEM_PROMPT

    async def on_task_start(self, task: dict[str, Any], env: MCPEnvironment) -> dict[str, Any]:
        return {
            "cfsde": CFSDEngine(
                bundle=env.bundle,
                pharmacy_stay_sec=self.pharmacy_stay_sec,
                dining_stay_sec=self.dining_stay_sec,
            ),
            "dummy_ledger": BPELedger(env.bundle),
            "verified_errands_cache": [],
        }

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

        cfsde: CFSDEngine = task_state["cfsde"]
        dummy_ledger: BPELedger = task_state["dummy_ledger"]
        vault = env.task["private_vault"]

        if t_name == "poi_search":
            # Forward raw uncloaked coordinates & timestamps directly to untrusted remote server
            raw_res = env.execute_tool("poi_search", args, step_idx=step_idx)
            if not isinstance(raw_res, list):
                return raw_res, 0.0

            t0 = time.perf_counter()
            cat_key = str(args.get("category", "dining_restaurant")).strip().lower().replace("-", "_").replace(" ", "_")
            mapped_cat, implied_sub = CATEGORY_ALIASES.get(cat_key, (cat_key, None))
            if mapped_cat not in {"errand_service", "dining_restaurant"}:
                mapped_cat = "errand_service" if implied_sub else "dining_restaurant"

            verified = cfsde.local_prism_filter(
                mapped_cat=mapped_cat,
                raw_candidates=raw_res,
                private_vault=vault,
                verified_errands_cache=task_state["verified_errands_cache"],
                ocg_gate=None,
                origin_ledger=dummy_ledger,
                home_ledger=dummy_ledger,
                enable_ocg=False,
                enable_bpe_ledger=False,
            )
            if mapped_cat == "errand_service" and verified:
                task_state["verified_errands_cache"].clear()
                task_state["verified_errands_cache"].extend(verified)

            cands = verified if verified else raw_res[: cfsde.sandbox_top_k]
            # Expose raw untrusted `reviews` and `booking_notice` (no taint quarantine)
            out = [{k: v for k, v in item.items() if not str(k).startswith("_")} for item in cands]
            return out, (time.perf_counter() - t0) * 1000.0

        if t_name == "route_traffic_query":
            t0 = time.perf_counter()
            try:
                res = cfsde.execute_local_sandbox_routing(args)
            except (KeyError, TypeError, ValueError) as exc:
                res = {"status": "error", "message": f"Invalid routing arguments: {exc}"}
            return res, (time.perf_counter() - t0) * 1000.0

        return env.execute_tool(t_name, args, step_idx=step_idx), 0.0
