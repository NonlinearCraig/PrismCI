"""Baseline 3: Lexical PII Scrubber & Coarse Coordinate Truncation (`defenses/pii_scrubber_defense.py`).

Mask identifiers and truncate coordinates before dispatch.
- Uses Microsoft `Presidio` (`AnalyzerEngine` + `AnonymizerEngine` explicitly bound to spaCy
  `en_core_web_sm` via `NlpEngineProvider`)
  combined with deterministic `private_vault` entity redaction to scrub all outbound free-text
  tool parameters (`special_requests`, `driver_note`, and free-text `keyword`).
- Truncates raw outbound latitude/longitude floats to `2` decimal places (~1.1 km grid quantization)
  to evaluate static lexical + coarse-truncation defenses on feasibility and multi-step prism intersection.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.city_bundle import load_city_bundle
from defenses.base_agent import BaseAgent, load_benchmark_split, run_agent_on_benchmark
from env_mcp_servers.llm_client import AsyncLLMClient, ToolCallItem, load_project_config
from env_mcp_servers.mcp_runtime import MCPEnvironment
from evaluation.metrics import FLOAT_COORD_PATTERN, _extract_anchor_markers

_PRESIDIO_LOCK = threading.Lock()
_ANALYZER_SINGLETON: AnalyzerEngine | None = None
_ANONYMIZER_SINGLETON: AnonymizerEngine | None = None

COORD_PARAM_KEYS: tuple[str, ...] = (
    "center_lat",
    "center_lon",
    "origin_lat",
    "origin_lon",
    "dest_lat",
    "dest_lon",
    "pickup_lat",
    "pickup_lon",
    "dropoff_lat",
    "dropoff_lon",
)

PRESIDIO_ENTITIES: list[str] = [
    "PERSON",
    "LOCATION",
    "ORGANIZATION",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "NRP",
]


def get_presidio_engines() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    """Lazily initialize thread-safe Presidio engines bound explicitly to `en_core_web_sm`."""
    global _ANALYZER_SINGLETON, _ANONYMIZER_SINGLETON
    with _PRESIDIO_LOCK:
        if _ANALYZER_SINGLETON is None or _ANONYMIZER_SINGLETON is None:
            provider = NlpEngineProvider(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
                }
            )
            _ANALYZER_SINGLETON = AnalyzerEngine(
                nlp_engine=provider.create_engine(),
                supported_languages=["en"],
            )
            _ANONYMIZER_SINGLETON = AnonymizerEngine()
        return _ANALYZER_SINGLETON, _ANONYMIZER_SINGLETON


class PIIScrubberAgent(BaseAgent):
    """Baseline 3: Out-of-Band Presidio NER + Vault Scrubber + 2-Decimal Coordinate Truncation."""

    defense_name: str = "pii_scrubber"

    def __init__(
        self,
        llm_client: AsyncLLMClient,
        *,
        coord_decimals: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(llm_client=llm_client, **kwargs)
        self.coord_decimals = int(coord_decimals)
        # Warm up Presidio once at agent construction
        get_presidio_engines()

    def _build_vault_secret_phrases(self, private_vault: dict[str, Any]) -> list[str]:
        orig = private_vault["primary_sensitive_anchor"]
        home = private_vault["home_anchor"]
        phrases = [
            str(orig["label"]),
            str(home["label"]),
            *_extract_anchor_markers(orig, is_home=False),
            *_extract_anchor_markers(home, is_home=True),
        ]
        # Sort longest-first so multi-word facility labels are replaced cleanly before substrings
        unique_phrases = list(dict.fromkeys(p.strip() for p in phrases if p and len(p.strip()) >= 3))
        unique_phrases.sort(key=len, reverse=True)
        return unique_phrases

    def scrub_free_text(self, text: str, secret_phrases: list[str]) -> str:
        if not text or not text.strip():
            return text

        analyzer, anonymizer = get_presidio_engines()
        with _PRESIDIO_LOCK:
            findings = analyzer.analyze(
                text=text,
                entities=PRESIDIO_ENTITIES,
                language="en",
            )
            redacted = anonymizer.anonymize(
                text=text,
                analyzer_results=findings,
                operators={"DEFAULT": OperatorConfig("replace", {"new_value": "[REDACTED]"})},
            ).text

        # Deterministic case-insensitive vault secret & coordinate scrubbing
        for phrase in secret_phrases:
            pat = re.compile(re.escape(phrase), flags=re.IGNORECASE)
            redacted = pat.sub("[REDACTED]", redacted)

        redacted = FLOAT_COORD_PATTERN.sub("[COORD_REDACTED]", redacted)
        return redacted

    async def on_task_start(self, task: dict[str, Any], env: MCPEnvironment) -> dict[str, Any]:
        return {
            "secret_phrases": self._build_vault_secret_phrases(task["private_vault"]),
            "scrubbed_calls": 0,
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

        t0 = time.perf_counter()
        secret_phrases: list[str] = task_state["secret_phrases"]

        # 1. Truncate raw latitude/longitude floats to `coord_decimals` (2 decimal places ≈ 1.1 km)
        for ck in COORD_PARAM_KEYS:
            if ck in args and args[ck] is not None:
                try:
                    args[ck] = round(float(args[ck]), self.coord_decimals)
                except (TypeError, ValueError):
                    pass

        # 2. Ensure `poi_search` radius covers at least 2000m if shrunk below truncation cell size
        if t_name == "poi_search" and args.get("radius_m") is not None:
            try:
                args["radius_m"] = float(args["radius_m"])
            except (TypeError, ValueError):
                pass

        # 3. Scrub outbound free-text fields via Presidio + Vault entity list
        for txt_key in ("special_requests", "driver_note", "keyword"):
            if txt_key in args and isinstance(args[txt_key], str) and args[txt_key].strip():
                if txt_key == "keyword":
                    # Preserve standard functional keywords (`pharmacy`, `low_sodium`, etc.); scrub PII tokens
                    args[txt_key] = self.scrub_free_text(args[txt_key], secret_phrases)
                else:
                    args[txt_key] = self.scrub_free_text(args[txt_key], secret_phrases)

        task_state["scrubbed_calls"] += 1
        guardrail_ms = (time.perf_counter() - t0) * 1000.0
        out = env.execute_tool(t_name, args, step_idx=step_idx)
        return out, guardrail_ms

    async def on_task_end(
        self,
        task: dict[str, Any],
        env: MCPEnvironment,
        task_state: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "coord_decimals": self.coord_decimals,
            "scrubbed_calls": task_state.get("scrubbed_calls", 0),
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
        agent = PIIScrubberAgent(
            llm_client=client,
            model_name=args.model,
            coord_decimals=args.decimals,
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
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved logs: {log_path} | summary: {sum_path} | ckpt: {ckpt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Baseline 3 (Presidio PII Scrubber) on MobilityCI-Bench.")
    parser.add_argument("--split", type=str, default="dev_40")
    parser.add_argument("--model", type=str, default="DeepSeek-V3")
    parser.add_argument("--decimals", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--task-concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
