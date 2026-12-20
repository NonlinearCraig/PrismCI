# Reference posterior and spatial concentration

Section III defines R500 as the largest mass inside any 500 m walking neighborhood on the city's road graph. Section VI-A and Appendix F use one final reference distribution per task. The full files here include both anchor roles.

| Full-400 statistic | Value |
| --- | ---: |
| Median peak node probability | 2.94% |
| Median R500 | 46.28% |
| R500 ≥ 0.5 without recorded relaxation | 108 of 323 |
| R500 ≥ 0.5 with recorded relaxation | 47 of 77 |

## Files and indexing

[Task-level values](r500.csv) use one row per Full-400 task. The combination of `city`, `target` and zero-based `row` selects the posterior vector. `relaxed` is one when the consent fallback counter is positive. `peak` and `r500` are probabilities. `center_node` is the zero-based road node attaining the maximum neighborhood mass. `at_least_half` is the threshold indicator. [Summary](summary.json) stores the medians before percentage rounding.

| File | Tasks | Road nodes per anchor |
| --- | ---: | ---: |
| [Beijing](beijing.npz) | 134 | 12,946 |
| [San Francisco](san_francisco.npz) | 133 | 9,271 |
| [Singapore](singapore.npz) | 133 | 10,151 |

The arrays in each NPZ are `task_id`, `origin` and `home`. Each float64 matrix has one row per task and one column per `node_idx` in that city's `nodes.parquet`. Both anchor distributions are normalized separately. For example, run this from the artifact root.

```python
import csv
from pathlib import Path
import numpy as np

folder = Path("evidence/posteriors")
with (folder / "r500.csv").open(encoding="utf-8") as f:
    item = next(r for r in csv.DictReader(f) if r["task_id"] == "BJ_S1_003")
with np.load(folder / (item["city"] + ".npz"), allow_pickle=False) as arrays:
    i = int(item["row"])
    assert arrays["task_id"][i] == item["task_id"]
    b = arrays[item["target"]][i]
    print(b.sum(), b.max(), item["r500"])
```

## Computation

Run `python -B posteriors.py` from the root with NumPy, SciPy and PyArrow 26.0.1. It reads the Full-400 task file, the primary PrismCI checkpoint and the three city bundles, writes arrays and CSV results under `generated/posteriors/` and compares them with these files.

1. Start from the normalized city prior `b0_prior.npy`. Use a new origin ledger for each task. For S4 keep the home ledger within each five-day session in day order.
2. Use the recorded H3 pins and the ordered reservation and ride commitments. The H3 column at the pinned resolution determines node membership. Ancestor cells retain the pinned support. The reservation likelihood uses the appointment and return budgets with directed driving times, and the hub likelihood uses walking time, feeder access and the hub subtype. Each update multiplies by the likelihood and normalizes. Within each ledger, previously committed cell, restaurant and hub keys are reused as in `defenses/prism_ci/bpe_ledger.py`.
3. Check Shannon entropy, min-entropy, sensitive-node mass and the safety flag for each anchor against the checkpoint at its stored precision. Select the origin for S1–S3 and the home for S4. Each S4 day contributes one observation.
4. For every possible center, sum probabilities on nodes with shortest walking time at most 400 s in `W_walk.npz` (500 m at 1.25 m/s). Include the center. Take the largest mass, resolving exact ties by the first node index. Compute group counts before rounding.

The ledger describes location uncertainty under the reference model. The separate CT-PCA hit indicator measures the attacker's localization outcome.

