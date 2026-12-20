# Environment and experiments

## Offline analysis

The basic check uses Python 3.10+ and the standard library. For the full analysis, use Python 3.13 and create the virtual environment at the GitHub repository root, alongside `prismci.py`. The tested versions are Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3 and PyArrow 26.0.1. The PyArrow version matters for the bundled Parquet files.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```sh
python3.13 -m venv .venv
source .venv/bin/activate
```

**All platforms**

```sh
python -m pip install -r PrismCI_Artifact/PrismCI/requirements-analysis.txt
python prismci.py check --full
```

On Windows you can also use `.\.venv\Scripts\python.exe` in place of `python` without activation. For a standalone copy, use the [local commands](README.md#run-the-checks).

## New experiments

From the GitHub repository root, create a workspace containing source code, input data and configuration. This step works offline and leaves the recorded results in place.

```sh
python prismci.py prepare
cd runs/experiment
```

The command excludes checkpoints so the drivers start fresh. It stops if `runs/experiment` already exists. For the standalone package, copy `attacks/`, `configs/`, `data/`, `defenses/`, `env_mcp_servers/`, `evaluation/`, `LICENSE`, `NOTICE.md` and `requirements.txt` into a new directory.

In this workspace, switch to a separate Python 3.11 environment. Install the experiment packages and the English model used for lexical masking.

```sh
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The bundled networks and tasks are ready to use. Rebuilding from current OpenStreetMap may change the networks. Optional Overpass downloads use a space-separated list in `PRISMCI_OVERPASS_MIRRORS`.

### Model access

Live inference is disabled by default. To enable it, set `PRISMCI_ENABLE_LIVE=1` and supply the variables for the selected providers in the process environment. Use OpenAI-compatible endpoints and deployment IDs from your provider. Keep credentials out of tracked files. Live runs can incur charges.

| Provider prefix | Process variables for the endpoint | Deployment variables |
| --- | --- | --- |
| DeepSeek | PRISMCI_DEEPSEEK_BASE_URL, PRISMCI_DEEPSEEK_API_KEY | PRISMCI_MODEL_ID_DEEPSEEK_FLASH, PRISMCI_MODEL_ID_DEEPSEEK_PRO |
| GPT | PRISMCI_GPT_BASE_URL, PRISMCI_GPT_API_KEY | PRISMCI_MODEL_ID_GPT_6_2_SOL |
| Claude | PRISMCI_CLAUDE_BASE_URL, PRISMCI_CLAUDE_API_KEY | PRISMCI_MODEL_ID_CLAUDE_SONNET_5_5 |

### Drivers

Run the following commands from the experiment workspace. RQ1 generates trajectories for subsequent analyses. RQ3 uses the main and robustness drivers. Cross-model runs require access to each selected planner.

```sh
python -m evaluation.run_main_rq1 --mode all --laplace-epsilon 1.0
python -m evaluation.run_multiturn_rq2
python -m evaluation.run_adaptive_rq4 --probe-ks 0,1,2,3,4 --laplace-epsilon 1.5
python -m evaluation.run_ablation_rq5
python -m evaluation.run_robustness_suite
```

### Figures and rescoring

For figures, work in a separate copy containing both the inputs and `outputs/`. The scripts [generate_publication_figures.py](evaluation/generate_publication_figures.py) and [draw_maps.py](evaluation/draw_maps.py) can recompute graph paths and symbolic posteriors. Use [rescore_stage2.py](evaluation/rescore_stage2.py) only with complete fresh traces. Text-based metrics require the full planner dialogue.

## Reported experiment environment

The supplement reports Python 3.11.18, OSMnx 2.1.2, SciPy 1.17.1, H3 4.5.1, PyArrow 26.0.1, Presidio Analyzer 2.2.366 and spaCy en_core_web_sm 3.8.0 on an Intel Core i9 workstation with 32 GB of memory. The global synthesis seed is 20261125. The traffic driver uses ten stochastic seeds from 101 to 1010 in increments of 101 and a single deterministic baseline. The [experiment requirements](requirements.txt) specify package constraints for new runs.
