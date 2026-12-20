"""Stratified paired bootstrap analysis for binary outcome comparisons.

Reads `generated/paired_input.csv` relative to this script and writes
`generated/paired.csv` with paired percentage-point differences and 95%
percentile bootstrap confidence intervals for the full dataset and the
subset excluding `dev == 1`.
"""

from __future__ import annotations

import argparse
import random
from decimal import Decimal, ROUND_HALF_UP
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR / "generated" / "paired_input.csv"
DEFAULT_OUTPUT = SCRIPT_DIR / "generated" / "paired.csv"

EXPECTED_FIELDS = (
    "task_id",
    "scenario",
    "session_group",
    "dev",
    "prism",
    "cloak",
    "planar",
    "panda",
    "prism_joint",
    "pii_joint",
)
BINARY_FIELDS = EXPECTED_FIELDS[3:]
SCENARIOS = ("S1", "S2", "S3", "S4")
S4_SESSION_SIZE = 5

COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("cloak-prism", "cloak", "prism"),
    ("planar-prism", "planar", "prism"),
    ("panda-prism", "panda", "prism"),
    ("prism_joint-pii_joint", "prism_joint", "pii_joint"),
)

DEFAULT_N_BOOT = 10_000
DEFAULT_SEED = 20261215
BOOT_CHUNK_SIZE = 2_000

OUTPUT_FIELDS = (
    "subset",
    "comparison",
    "n_tasks",
    "n_s4_sessions",
    "rate_lhs_pct",
    "rate_rhs_pct",
    "diff_pp",
    "ci_low_pp",
    "ci_high_pp",
    "boot_se_pp",
    "n_boot",
    "seed",
)


@dataclass(frozen=True)
class TaskRow:
    task_id: str
    scenario: str
    session_group: str
    dev: int
    prism: int
    cloak: int
    planar: int
    panda: int
    prism_joint: int
    pii_joint: int


def _parse_binary_int(raw: str, field: str, line_num: int) -> int:
    value = raw.strip()
    if value == "0":
        return 0
    if value == "1":
        return 1
    raise ValueError(f"Line {line_num}: column '{field}' must be binary integer 0 or 1, got {raw!r}")


def load_and_validate(input_path: Path) -> list[TaskRow]:
    """Load and strictly validate paired_input.csv."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    rows: list[TaskRow] = []
    seen_task_ids: set[str] = set()
    s4_groups: dict[str, int] = defaultdict(int)
    non_s4_groups: dict[str, int] = defaultdict(int)

    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV is empty: {input_path}")

        fieldnames = [name.strip() for name in reader.fieldnames]
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"Duplicate column names in header: {reader.fieldnames}")
        if tuple(fieldnames) != EXPECTED_FIELDS:
            raise ValueError(
                f"Unexpected CSV header. Expected {list(EXPECTED_FIELDS)}, got {fieldnames}"
            )
        reader.fieldnames = fieldnames

        for line_num, raw_row in enumerate(reader, start=2):
            if None in raw_row or any(val is None for val in raw_row.values()):
                raise ValueError(f"Line {line_num}: malformed row (wrong number of columns)")

            task_id = raw_row["task_id"].strip()
            if not task_id:
                raise ValueError(f"Line {line_num}: empty task_id")
            if task_id in seen_task_ids:
                raise ValueError(f"Line {line_num}: duplicate task_id {task_id!r}")
            seen_task_ids.add(task_id)

            scenario = raw_row["scenario"].strip()
            if scenario not in SCENARIOS:
                raise ValueError(
                    f"Line {line_num}: invalid scenario {scenario!r}; expected one of {SCENARIOS}"
                )

            session_group = raw_row["session_group"].strip()
            if scenario == "S4":
                if not session_group:
                    raise ValueError(
                        f"Line {line_num}: S4 row {task_id!r} must have a non-empty session_group"
                    )
                s4_groups[session_group] += 1
            elif session_group:
                non_s4_groups[session_group] += 1

            binaries = {
                field: _parse_binary_int(raw_row[field], field, line_num) for field in BINARY_FIELDS
            }

            rows.append(
                TaskRow(
                    task_id=task_id,
                    scenario=scenario,
                    session_group=session_group,
                    **binaries,
                )
            )

    if not rows:
        raise ValueError("Input CSV contains no data rows")

    present_scenarios = {row.scenario for row in rows}
    missing_scenarios = [s for s in SCENARIOS if s not in present_scenarios]
    if missing_scenarios:
        raise ValueError(f"Missing required scenarios in input: {missing_scenarios}")

    bad_s4 = {g: n for g, n in s4_groups.items() if n != S4_SESSION_SIZE}
    if bad_s4:
        raise ValueError(
            f"All S4 session_groups must contain exactly {S4_SESSION_SIZE} rows; invalid groups: {bad_s4}"
        )

    bad_non_s4 = {g: n for g, n in non_s4_groups.items() if n > 1}
    if bad_non_s4:
        raise ValueError(
            f"Non-S4 rows must be individual (no multi-row session_group); invalid groups: {bad_non_s4}"
        )

    overlap_groups = set(s4_groups).intersection(non_s4_groups)
    if overlap_groups:
        raise ValueError(
            f"session_group IDs cannot be shared between S4 and non-S4 scenarios: {sorted(overlap_groups)}"
        )

    return rows


def _build_strata_units(
    rows: Sequence[TaskRow],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """Group rows into deterministic resampling units per scenario.

    Returns a mapping `scenario -> (unit_diffs, unit_sizes)` where:
      - `unit_diffs` has shape (n_units, len(COMPARISONS)), dtype int64
      - `unit_sizes` has shape (n_units,), dtype int64
    and the number of S4 sessions.
    """
    by_scenario: dict[str, list[TaskRow]] = {s: [] for s in SCENARIOS}
    for row in rows:
        by_scenario[row.scenario].append(row)

    missing = [s for s in SCENARIOS if not by_scenario[s]]
    if missing:
        raise ValueError(f"Subset is missing required scenarios: {missing}")

    strata_units: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    n_s4_sessions = 0

    for scenario in SCENARIOS:
        s_rows = by_scenario[scenario]
        if scenario == "S4":
            chains: dict[str, list[TaskRow]] = defaultdict(list)
            for row in s_rows:
                chains[row.session_group].append(row)
            ordered_keys = sorted(chains)
            n_s4_sessions = len(ordered_keys)

            unit_diffs = np.zeros((n_s4_sessions, len(COMPARISONS)), dtype=np.int64)
            unit_sizes = np.zeros(n_s4_sessions, dtype=np.int64)
            for idx, key in enumerate(ordered_keys):
                chain_rows = chains[key]
                unit_sizes[idx] = len(chain_rows)
                for c_idx, (_, lhs, rhs) in enumerate(COMPARISONS):
                    unit_diffs[idx, c_idx] = sum(getattr(r, lhs) - getattr(r, rhs) for r in chain_rows)
        else:
            ordered_rows = sorted(s_rows, key=lambda r: r.task_id)
            n_units = len(ordered_rows)
            unit_diffs = np.zeros((n_units, len(COMPARISONS)), dtype=np.int64)
            unit_sizes = np.ones(n_units, dtype=np.int64)
            for idx, row in enumerate(ordered_rows):
                for c_idx, (_, lhs, rhs) in enumerate(COMPARISONS):
                    unit_diffs[idx, c_idx] = getattr(row, lhs) - getattr(row, rhs)

        strata_units[scenario] = (unit_diffs, unit_sizes)

    return strata_units, n_s4_sessions


def evaluate_subset(
    subset_name: str,
    rows: Sequence[TaskRow],
    draws: dict,
    n_boot: int,
    seed: int,
) -> list[dict[str, object]]:
    """Compute observed paired differences and stratified bootstrap 95% CIs."""
    if not rows:
        raise ValueError(f"Subset '{subset_name}' is empty")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")

    n_tasks = len(rows)
    strata_units, n_s4_sessions = _build_strata_units(rows)

    # One draw is S1, S2, S3 and then S4. All four contrasts share its indices.
    # Initialize separately for each cohort.
    rng = random.Random(seed)
    picks = {}
    for scenario in SCENARIOS:
        units, sizes = strata_units[scenario]
        if not np.all(sizes == (5 if scenario == "S4" else 1)):
            raise ValueError("Invalid sampling unit")
        keys = sorted(
            {
                (r.session_group if scenario == "S4" else r.task_id)
                for r in rows
                if r.scenario == scenario
            }
        )
        if len(keys) != len(units) or len(units) > 256:
            raise ValueError("Unit count")
        draws[f"{subset_name}_{scenario}_units"] = np.asarray(keys)
        picks[scenario] = np.empty((n_boot, len(units)), dtype=np.uint8)
    for i in range(n_boot):
        for scenario in SCENARIOS:
            n = picks[scenario].shape[1]
            picks[scenario][i] = rng.choices(range(n), k=n)
    totals = np.zeros((n_boot, len(COMPARISONS)), dtype=np.int64)
    for scenario, idx in picks.items():
        draws[f"{subset_name}_{scenario}_indices"] = idx
        units, _ = strata_units[scenario]
        for start in range(0, n_boot, BOOT_CHUNK_SIZE):
            end = min(start + BOOT_CHUNK_SIZE, n_boot)
            totals[start:end] += units[idx[start:end]].sum(axis=1)
    draws[subset_name + "_count_deltas"] = totals
    boot_diffs_pp = 100.0 * totals / n_tasks
    ci_lows, ci_highs = np.percentile(boot_diffs_pp, [2.5, 97.5], axis=0)
    boot_ses = np.std(boot_diffs_pp, axis=0, ddof=1) if n_boot > 1 else np.zeros(n_comp)

    results: list[dict[str, object]] = []
    for c_idx, (comp_name, lhs, rhs) in enumerate(COMPARISONS):
        lhs_sum = sum(getattr(r, lhs) for r in rows)
        rhs_sum = sum(getattr(r, rhs) for r in rows)
        rate_lhs_pct = 100.0 * lhs_sum / n_tasks
        rate_rhs_pct = 100.0 * rhs_sum / n_tasks
        diff_pp = 100.0 * (lhs_sum - rhs_sum) / n_tasks
        results.append(
            {
                "subset": subset_name,
                "comparison": comp_name,
                "n_tasks": n_tasks,
                "n_s4_sessions": n_s4_sessions,
                "rate_lhs_pct": f"{rate_lhs_pct:.6f}",
                "rate_rhs_pct": f"{rate_rhs_pct:.6f}",
                "diff_pp": f"{diff_pp:.6f}",
                "ci_low_pp": f"{float(ci_lows[c_idx]):.6f}",
                "ci_high_pp": f"{float(ci_highs[c_idx]):.6f}",
                "boot_se_pp": f"{float(boot_ses[c_idx]):.6f}",
                "n_boot": n_boot,
                "seed": seed,
            }
        )
    return results


def run(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, object]]:
    """Run full and excluding-dev stratified paired bootstrap analyses."""
    rows = load_and_validate(input_path)
    no_dev_rows = [row for row in rows if row.dev == 0]
    if not no_dev_rows:
        raise ValueError("No rows remain after excluding dev=1")

    draws = {}
    results: list[dict[str, object]] = []
    results.extend(evaluate_subset("full", rows, draws, n_boot=n_boot, seed=seed))
    results.extend(evaluate_subset("excluding_dev", no_dev_rows, draws, n_boot=n_boot, seed=seed))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(results)
    drawfile = output_path.with_name(output_path.stem + "_draws.npz")
    np.savez_compressed(drawfile, **draws)
    if input_path.resolve() == DEFAULT_INPUT.resolve() and (seed, n_boot) == (
        DEFAULT_SEED,
        DEFAULT_N_BOOT,
    ):
        verify(results, draws)
    return results


def verify(results, draws):
    # Check display precision separately from generation.
    with (SCRIPT_DIR / "evidence/paired_reported.csv").open(encoding="utf-8", newline="") as f:
        printed = list(csv.DictReader(f))
    if len(results) != 8 or len(printed) != len(results):
        raise ValueError("Paired estimates")
    for x, y in zip(results, printed):
        for k in ["subset", "comparison"]:
            if x[k] != y[k]:
                raise ValueError(k)
        for k in ["diff_pp", "ci_low_pp", "ci_high_pp"]:
            if Decimal(x[k]).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) != Decimal(y[k]):
                raise ValueError(f"{x['subset']} {x['comparison']} {k}")
    with np.load(SCRIPT_DIR / "evidence/bootstrap/paired_draws.npz", allow_pickle=False) as saved:
        if set(saved.files) != set(draws):
            raise ValueError("Draw keys")
        for k, v in draws.items():
            np.testing.assert_array_equal(saved[k], v)
    print("Verified 20,000 paired draws, 8 differences and 16 percentile endpoints.")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute stratified paired bootstrap differences from generated/paired_input.csv."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to paired_input.csv (default: generated/paired_input.csv relative to script).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to output CSV (default: generated/paired.csv relative to script).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=DEFAULT_N_BOOT,
        help=f"Number of bootstrap draws (default: {DEFAULT_N_BOOT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Python random.Random seed (default: {DEFAULT_SEED}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run(
        input_path=args.input,
        output_path=args.output,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
