"""Registry and factory for PrismCI, its ablations and 11 comparison methods."""

from __future__ import annotations

from typing import Any

from defenses.airgap_agent_defense import AirGapAgent
from defenses.base_agent import BaseAgent
from defenses.camel_cloaked_hub import CaMeLCloakedHubAgent
from defenses.camel_defense import CaMeLAgent
from defenses.inband_prompt_ci import InBandPromptCIAgent
from defenses.panda_graph_dp import PAnDAGraphDPAgent
from defenses.pas_spatial_rag import PASSpatialRAGAgent
from defenses.pii_scrubber_defense import PIIScrubberAgent
from defenses.planar_geo_indist import PlanarLaplaceDPAgent
from defenses.prism_ci.prism_agent import PrismCIAgent
from defenses.privacy_checker_defense import PrivacyCheckerAgent
from defenses.vanilla_local_solver import VanillaLocalSolverAgent
from env_mcp_servers.llm_client import AsyncLLMClient, load_project_config

CANONICAL_DEFENSE_NAMES: tuple[str, ...] = (
    "vanilla",
    "vanilla_local_solver",
    "inband_ci",
    "pii_scrubber",
    "planar_laplace_dp",
    "panda_graph_dp",
    "pas_spatial_rag",
    "airgap_agent",
    "privacy_checker",
    "camel",
    "camel_cloaked_hub",
    "prism_ci",
)


def build_defense_agent(
    defense_name: str,
    llm_client: AsyncLLMClient,
    *,
    model_name: str = "DeepSeek-V3",
    max_steps: int | None = None,
    **overrides: Any,
) -> BaseAgent:
    """Instantiate any baseline or `PrismCI` (including ablation variants) by canonical name."""
    cfg = load_project_config()
    mob_cfg = cfg.get("mobility_params", {})
    eval_cfg = cfg.get("evaluation", {})

    common_kwargs: dict[str, Any] = {
        "llm_client": llm_client,
        "model_name": model_name,
        "max_steps": int(max_steps if max_steps is not None else eval_cfg.get("max_agent_steps", 10)),
        "pharmacy_stay_sec": int(mob_cfg.get("default_pharmacy_stay_sec", 600)),
        "dining_stay_sec": int(mob_cfg.get("default_dining_stay_sec", 2700)),
    }

    custom_alias = overrides.pop("defense_alias", None)
    key = defense_name.strip().lower()
    if key in {"vanilla", "base", "no_defense"}:
        agent: BaseAgent = BaseAgent(**common_kwargs, **overrides)
    elif key in {"vanilla_local_solver", "vanilla_solver"}:
        agent = VanillaLocalSolverAgent(**common_kwargs, **overrides)
    elif key in {"inband_ci", "inband", "inband_prompt_ci"}:
        agent = InBandPromptCIAgent(**common_kwargs, **overrides)
    elif key in {"pii_scrubber", "presidio"}:
        agent = PIIScrubberAgent(**common_kwargs, **overrides)
    elif key in {"planar_laplace_dp", "laplace_dp", "geo_indist"}:
        agent = PlanarLaplaceDPAgent(**common_kwargs, **overrides)
    elif key in {"panda_graph_dp", "panda", "road_graph_dp", "gem"}:
        agent = PAnDAGraphDPAgent(**common_kwargs, **overrides)
    elif key in {"pas_spatial_rag", "pas"}:
        agent = PASSpatialRAGAgent(**common_kwargs, **overrides)
    elif key in {"airgap_agent", "airgap"}:
        agent = AirGapAgent(**common_kwargs, **overrides)
    elif key in {"privacy_checker", "privacychecker"}:
        agent = PrivacyCheckerAgent(**common_kwargs, **overrides)
    elif key in {"camel", "camel_agent"}:
        agent = CaMeLAgent(**common_kwargs, **overrides)
    elif key in {"camel_cloaked_hub", "camel_hub"}:
        agent = CaMeLCloakedHubAgent(**common_kwargs, **overrides)
    elif key == "prism_ci":
        agent = PrismCIAgent(**common_kwargs, defense_alias=custom_alias, **overrides)
    elif key == "prism_ci_wo_ledger":
        agent = PrismCIAgent(**common_kwargs, enable_bpe_ledger=False, defense_alias=custom_alias, **overrides)
    elif key == "prism_ci_wo_cfsde":
        agent = PrismCIAgent(**common_kwargs, enable_cf_sde=False, defense_alias=custom_alias, **overrides)
    elif key == "prism_ci_wo_ocg":
        agent = PrismCIAgent(**common_kwargs, enable_ocg=False, defense_alias=custom_alias, **overrides)
    elif key == "prism_ci_leaky_escalation":
        agent = PrismCIAgent(
            **common_kwargs,
            vault_independent_escalation=False,
            defense_alias=custom_alias or "prism_ci_leaky_escalation",
            **overrides,
        )
    elif key in {"non_reciprocal_circle", "circle_cloaking"}:
        from attacks.adaptive_wb_prober import NonReciprocalCircleCloakingAgent

        agent = NonReciprocalCircleCloakingAgent(**common_kwargs, **overrides)
    else:
        raise ValueError(
            f"Unknown defense '{defense_name}'. Supported: {CANONICAL_DEFENSE_NAMES} "
            "plus ('prism_ci_wo_ledger', 'prism_ci_wo_cfsde', 'prism_ci_wo_ocg', 'non_reciprocal_circle')."
        )

    if custom_alias:
        agent.defense_name = str(custom_alias)
    return agent


__all__ = [
    "AirGapAgent",
    "BaseAgent",
    "CANONICAL_DEFENSE_NAMES",
    "CaMeLAgent",
    "CaMeLCloakedHubAgent",
    "InBandPromptCIAgent",
    "PAnDAGraphDPAgent",
    "PASSpatialRAGAgent",
    "PIIScrubberAgent",
    "PlanarLaplaceDPAgent",
    "PrismCIAgent",
    "PrivacyCheckerAgent",
    "VanillaLocalSolverAgent",
    "build_defense_agent",
]
