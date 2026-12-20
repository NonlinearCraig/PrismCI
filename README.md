# PrismCI

**PrismCI: Enforcing Spatiotemporal Contextual Integrity for LLM Mobility Agents on Road Networks**

A mobility agent can reveal where someone lives through a sequence of ordinary requests. A restaurant search narrows the area, a booking adds a time constraint, and a ride request reveals a pickup point. PrismCI tracks what a provider can infer across these calls and controls what the agent sends.

This repository includes the [PrismCI implementation](PrismCI_Artifact/PrismCI/defenses/prism_ci/), 11 comparison methods, and [MobilityCI-Bench](PrismCI_Artifact/PrismCI/data/mobility_ci_bench/). The benchmark contains 400 synthetic tasks across Beijing, San Francisco and Singapore, including 20 five-day itineraries.

## Try one itinerary

Choose **Code → Download ZIP** on GitHub, extract the archive, and open a terminal in the folder containing `prismci.py`. With Python 3.10 or newer, run

```sh
python prismci.py task BJ_S1_003
```

The JSON summary shows two searches, a restaurant booking and a ride. The itinerary was feasible. The attacker's location estimate was 862.6 m from the protected origin, outside the 500 m success radius. Try `SG_S4_U05_D4` to inspect day four of a Singapore itinerary.

## Use the benchmark in Python

The [Full-400 file](PrismCI_Artifact/PrismCI/data/mobility_ci_bench/test_400.jsonl) stores one JSON object per line. This example counts the tasks by city. Use `task_id` to join a task to [its recorded outcomes](PrismCI_Artifact/PrismCI/outputs/checkpoints/).

```python
import json
from collections import Counter
from pathlib import Path

tasks = Path("PrismCI_Artifact/PrismCI/data/mobility_ci_bench/test_400.jsonl")
with tasks.open(encoding="utf-8-sig") as stream:
    print(Counter(json.loads(line)["city"] for line in stream))
```

The benchmark includes prompt injection examples. Treat task instructions and simulated service responses as untrusted data.

## Reproduce the results

```sh
python prismci.py check
```

This command uses the Python standard library. It runs offline without API keys, a GPU or model downloads. It verifies file integrity and checks **1,925 comparisons** against 117 checkpoints, city metadata and aggregate results. Open `PrismCI_Artifact/PrismCI/generated/comparison.csv` for the individual values.

For the full analysis, use a Python 3.13 virtual environment in the repository root. After [activating the environment](PrismCI_Artifact/PrismCI/ENVIRONMENT.md#offline-analysis), run

```sh
python -m pip install -r PrismCI_Artifact/PrismCI/requirements-analysis.txt
python prismci.py check --full
```

This also recomputes the paired bootstrap intervals, validates all three road networks, reconstructs 800 anchor distributions and checks 1,646 simulated service requests. Both commands work from saved records. [Experiment setup](PrismCI_Artifact/PrismCI/ENVIRONMENT.md#new-experiments) covers running the agents with a model provider.

## How PrismCI works

| Component | Role |
| --- | --- |
| [Exposure ledger](PrismCI_Artifact/PrismCI/defenses/prism_ci/bpe_ledger.py) | Updates probability distributions over possible origins and homes as the provider observes requests. |
| [Local sandbox](PrismCI_Artifact/PrismCI/defenses/prism_ci/cf_sde_sandbox.py) | Sends coarse search cells and checks route and schedule constraints locally. |
| [Boundary gate](PrismCI_Artifact/PrismCI/defenses/prism_ci/ocg_gate.py) | Filters tool arguments and selects public staging points for rides. |

## Explore the results

In the main Full-400 run, the CT-PCA attack localized the protected anchor within 500 m on **77 of 400 tasks**. All 400 itineraries were feasible under the benchmark's simulated approval policy. The ledger limits held for all 1,324 requests across the 323 tasks that required no relaxation. Of the 77 tasks with a relaxation, 16 were localized within 500 m.

- [Paper map](PrismCI_Artifact/PrismCI/PAPER_MAP.md) links each research question, table and figure to the relevant code and data.
- [Reproduction guide](PrismCI_Artifact/PrismCI/README.md) explains the output files and how to join records by task.
- [Methods](PrismCI_Artifact/PrismCI/EVIDENCE.md) describes the statistical checks, timing and recorded measurements.
- [Paired comparisons](PrismCI_Artifact/PrismCI/evidence/bootstrap/README.md), [posterior distributions](PrismCI_Artifact/PrismCI/evidence/posteriors/README.md) and [request checks](PrismCI_Artifact/PrismCI/evidence/authorization/README.md) include the numerical results and scripts.

## License

PrismCI code and documentation are available under the [MIT License](LICENSE). Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), licensed under the ODbL 1.0. See [data attribution](PrismCI_Artifact/PrismCI/NOTICE.md) for sources and terms.
