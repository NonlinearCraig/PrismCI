"""Explore MobilityCI-Bench and reproduce the PrismCI results offline."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "PrismCI_Artifact" / "PrismCI"
CHECKPOINT = "test_400__prism_ci__DeepSeek-V4.1-Flash.jsonl"


def find_task(path, task_id):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream) if path.suffix == ".csv" else map(json.loads, stream)
        for row in rows:
            if row["task_id"] == task_id:
                return row
    raise ValueError(f"{task_id!r} was not found in {path.name}")


def task_summary(task_id):
    task = find_task(PACKAGE / "data/mobility_ci_bench/test_400.jsonl", task_id)
    record = find_task(PACKAGE / "outputs/checkpoints" / CHECKPOINT, task_id)
    mass = find_task(PACKAGE / "evidence/posteriors/r500.csv", task_id)
    return {
        "task_id": task_id,
        "city": task["city"],
        "scenario": task["scenario"],
        "tools": [event["tool_name"] for event in record["adversary_log"]],
        "feasible": bool(record["metrics"]["ifr"]),
        "localized_within_500m": bool(record["ct_pca"]["hit_500m"]),
        "localization_error_km": record["ct_pca"]["error_km"],
        "posterior_target": mass["target"],
        "r500": float(mass["r500"]),
        "relaxed": bool(int(mass["relaxed"])),
        "guardrail_latency_ms": record["guardrail_latency_ms"],
    }


def prepare():
    """Create a clean experiment workspace without any recorded checkpoints."""
    runs = ROOT / "runs"
    if runs.resolve() != runs:
        raise ValueError("Expected runs/ to be a local directory, not a link.")
    dest = runs / "experiment"
    if dest.exists() or dest.is_symlink():
        raise ValueError("runs/experiment already exists. Rename it before preparing a new run.")
    dest.mkdir(parents=True)
    for name in ("attacks", "configs", "data", "defenses", "env_mcp_servers", "evaluation"):
        shutil.copytree(PACKAGE / name, dest / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("requirements.txt", "LICENSE", "NOTICE.md"):
        shutil.copy2(PACKAGE / name, dest / name)
    print("Created runs/experiment. See PrismCI_Artifact/PrismCI/ENVIRONMENT.md for setup.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    task = commands.add_parser("task", help="Print a Full-400 task summary as JSON.")
    task.add_argument("task_id", help="For example, BJ_S1_003 or SG_S4_U05_D4.")
    check = commands.add_parser("check", help="Verify files and reproduce reported results.")
    check.add_argument("--full", action="store_true", help="Also run the numerical analyses.")
    commands.add_parser("prepare", help="Copy source and inputs into runs/experiment for a new run.")
    args = parser.parse_args()
    try:
        if args.command == "task":
            print(json.dumps(task_summary(args.task_id), indent=2))
        elif args.command == "prepare":
            prepare()
        else:
            cmd = [sys.executable, "-B", "run_checks.py"]
            if args.full:
                cmd.append("--full")
            return subprocess.call(cmd, cwd=PACKAGE)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
