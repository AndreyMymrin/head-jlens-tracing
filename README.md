# Head-JLens Tracing

*Tracing the Transfer and Recovery of Intermediate Concepts Across Attention Heads with the Jacobian Lens*

This project studies how a model transfers and recovers the intermediate box identity when answering questions that require two steps, person → box → color. The planned pilot interpolates an early head's output between two names, measures the change in the box's J-score in later heads, and uses activation patching to test their causal role. The current CLI supports the `preflight` environment check.

## Generate the boxes-v1 dataset

After installing the project in editable mode, run this command from the repository root:

```bash
python scripts/datasets/generate_boxes.py
```

Git tracks the generator and its [configuration](configs/datasets/boxes-v1.json). The command writes a local snapshot to `data/processed/boxes-v1/`. Running it again with the same configuration verifies the existing files and reuses them. For another version, pass `--config PATH --output DIR`. To reproduce a run, record the Git commit and save `manifest.json` alongside the results. The manifest contains the seed, split sizes, and SHA-256 checksums.

Each line of `train.jsonl`, `validation.jsonl`, or `test.jsonl` describes one scene. It contains two one-to-one mappings, the context, family and scene IDs, and swap flags. The `questions(scene)` function in `head_jlens_tracing.datasets.boxes` yields four questions for each task: person → box, box → color, and person → color. Each two-hop example includes the intermediate box (`bridge`) and final color (`answer`).

A family contains all four combinations of two swaps: exchanging Alice's and Bob's boxes and exchanging the colors of those two boxes. Fact order stays fixed within the family, and all four scenes belong to the same split. The default train, validation, and test splits contain 80, 10, and 10 families respectively (320, 40, and 40 scenes). Four fixed names, boxes, and colors allow 144 distinct families. The splits test generalization to new mappings with a shared template and vocabulary.

Use the [dataset notebook](notebooks/datasets/check_boxes.ipynb) to inspect generated scenes, verify checksums, check for overlap between splits, and compare counterfactual answers. The task format follows [Cross-Loop Query Handoff](https://arxiv.org/abs/2610.34639). This project generates its own scenes and splits.

## Repository layout

| Path | Purpose |
|---|---|
| `src/head_jlens_tracing/{datasets,jlens,experiments}/` | Python modules for scene generation, lens readouts, and experimental interventions |
| `scripts/{datasets,jlens,experiments,runpod}/` | Entry points and GPU pod setup scripts |
| `notebooks/{datasets,jlens,experiments}/` | Jupyter notebooks for checking scenes, exploring readouts, and analyzing experiments |
| `configs/{datasets,jlens,experiments}/` | Configuration files, including the [pilot configuration](configs/experiments/boxes/pilot.json) |
| `tests/{datasets,jlens,experiments}/` | Tests for the corresponding modules |
| `data/{raw,processed}/` | Raw and processed data |
| `results/` | Local results and logs. Use a separate subdirectory for each run. |

## RunPod

On a GPU pod with Python 3.11 and a CUDA 12.8-compatible driver, open a terminal at the repository root and run:

```bash
bash scripts/runpod/setup.sh
```

The script creates `.venv`, installs PyTorch from the cu128 index, installs the project in editable mode with its test dependencies, checks those dependencies, and runs a small matrix multiplication on the GPU. In subsequent terminal sessions, run:

```bash
source .venv/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m head_jlens_tracing.cli preflight --config configs/experiments/boxes/pilot.json --device cuda
python -m pytest -q
```

To save the environment report, redirect the standard output of `preflight` to a JSON file in the run directory. On RunPod, keep the repository and results on a volume that will persist for as long as you need them.

## Local setup and verification

On Linux, create the environment with `python3.11 -m venv .venv` and activate it with `source .venv/bin/activate`. In Windows PowerShell, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. Then run:

```bash
python -m pip install -e ".[dev]"
python -m head_jlens_tracing.cli preflight --config configs/experiments/boxes/pilot.json --device cpu
python -m pytest -q
```

For notebooks, also run `python -m pip install -e ".[notebooks]"` and select a kernel from that environment. The pilot configuration defines the seed and interpolation grid for the planned experiment. The current preflight reads the experiment ID and checks the selected environment.
