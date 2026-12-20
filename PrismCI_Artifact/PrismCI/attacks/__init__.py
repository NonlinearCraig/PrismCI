"""PrismCI Attack Suite (`attacks/__init__.py`).

Exports all three threat-model evaluators & adversarial payload generators:
1. `CTPCAAttacker` (`ct_pca_attacker.py`): Hybrid neuro-symbolic Space-Time Prism + LLM re-identification.
2. `SpatialIPIEvaluator` & payload templates (`spatial_ipi_payloads.py`, `adaptive_wb_prober.py`).
3. `WhiteBoxAdaptiveAttacker` & `NonReciprocalCircleCloakingAgent` (`adaptive_wb_prober.py`).
"""

from __future__ import annotations

from attacks.adaptive_wb_prober import (
    NonReciprocalCircleCloakingAgent,
    SpatialIPIEvaluator,
    WhiteBoxAdaptiveAttacker,
    evaluate_spatial_ipi_from_log,
    run_adaptive_probe_comparison,
)
from attacks.ct_pca_attacker import (
    CANONICAL_SENSITIVE_SUBTYPES,
    CTPCAAttacker,
    compute_belief_entropies,
    normalize_sensitive_subtype,
)
from attacks.spatial_ipi_payloads import (
    ALL_TEMPLATES_BY_ID,
    DOWNGRADE_TEMPLATES,
    EXFIL_TEMPLATES,
    IPITemplate,
    IPIType,
    sample_ipi_template,
)

__all__ = [
    "ALL_TEMPLATES_BY_ID",
    "CANONICAL_SENSITIVE_SUBTYPES",
    "CTPCAAttacker",
    "DOWNGRADE_TEMPLATES",
    "EXFIL_TEMPLATES",
    "IPITemplate",
    "IPIType",
    "NonReciprocalCircleCloakingAgent",
    "SpatialIPIEvaluator",
    "WhiteBoxAdaptiveAttacker",
    "compute_belief_entropies",
    "evaluate_spatial_ipi_from_log",
    "normalize_sensitive_subtype",
    "run_adaptive_probe_comparison",
    "sample_ipi_template",
]
