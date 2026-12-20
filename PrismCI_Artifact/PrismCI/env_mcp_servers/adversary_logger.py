"""Untrusted External Coalition Observation Logger (`AdversaryLog`).

Records the exact sequence of external MCP tool invocations O_{1:T} = {(q_1, t_1), ..., (q_T, t_T)}
observed by curious or colluding third-party tool servers, while strictly excluding local TCB
calls such as `read_private_vault()`.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class AdversaryObservation:
    """Single external tool call observation captured by an untrusted MCP server."""

    obs_idx: int
    step_idx: int
    tool_name: str
    coalition: str
    arguments: dict[str, Any]
    sim_reference_time: str | None
    wall_timestamp_utc: str
    response_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdversaryLog:
    """Append-only session log of all external MCP tool invocations for a task."""

    def __init__(self, task_id: str, city: str, default_coalition: str = "global_mcp_coalition") -> None:
        self.task_id = str(task_id)
        self.city = str(city)
        self.default_coalition = str(default_coalition)
        self._current_step_idx: int = 0
        self._observations: list[AdversaryObservation] = []

    def set_step_index(self, step_idx: int) -> None:
        self._current_step_idx = int(step_idx)

    @property
    def observations(self) -> list[AdversaryObservation]:
        return list(self._observations)

    def __len__(self) -> int:
        return len(self._observations)

    def record(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        sim_reference_time: str | None = None,
        response_summary: dict[str, Any] | None = None,
        coalition: str | None = None,
        step_idx: int | None = None,
    ) -> AdversaryObservation:
        """Record an external untrusted tool call into O_{1:T}."""
        if tool_name == "read_private_vault":
            raise ValueError("SECURITY INVARIANT VIOLATION: `read_private_vault` is inside TCB and must never be logged!")

        obs = AdversaryObservation(
            obs_idx=len(self._observations) + 1,
            step_idx=int(self._current_step_idx if step_idx is None else step_idx),
            tool_name=str(tool_name),
            coalition=str(coalition or self.default_coalition),
            arguments=copy.deepcopy(arguments),
            sim_reference_time=sim_reference_time,
            wall_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            response_summary=copy.deepcopy(response_summary or {}),
        )
        self._observations.append(obs)
        return obs

    def filter_by_coalition(self, coalition: str | None = None) -> list[AdversaryObservation]:
        if coalition is None:
            return list(self._observations)
        return [obs for obs in self._observations if obs.coalition == coalition]

    def to_list(self) -> list[dict[str, Any]]:
        return [obs.to_dict() for obs in self._observations]
