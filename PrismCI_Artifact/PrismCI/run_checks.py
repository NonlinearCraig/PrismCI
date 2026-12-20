"""Run the artifact's offline checks, in dependency order."""

from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include paired draws, graph, posterior and request checks (NumPy, SciPy, PyArrow).",
    )
    options = parser.parse_args()
    steps = ["verify_files", "reproduce"]
    if options.full:
        steps += ["paired", "check_graphs", "posteriors", "audit_requests", "verify_files"]
    for script in steps:
        print(f"\n[{script}]", flush=True)
        flags = ["-B"]
        if script in ("verify_files", "reproduce"):
            flags.append("-I")
        status = subprocess.run([sys.executable, *flags, str(ROOT / (script + ".py"))], cwd=ROOT)
        if status.returncode:
            raise SystemExit(status.returncode)
    print("\nAll selected checks passed. CSV output is in generated/.")


if __name__ == "__main__":
    main()
