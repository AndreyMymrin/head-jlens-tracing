# Head-JLens Tracing

[Research findings](research_findings.md) collects validated methods and setting-specific results. The [experiment history](experiments_history.md) records individual runs. Update the findings only when a claim meets its evidence criteria or later evidence changes it.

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

## GPU inference

The runner reads next-token logits at the last prompt position in one forward pass. It never advances the model with generated reasoning or answer tokens. The JSON report includes the exact rendered prompt, the resolved model revision, GPU, precision, and top token IDs with raw logits. This measures the first answer position; a high score alone does not establish a reasoning circuit.

| Profile | Intended use | Prompt |
|---|---|---|
| [pythia-160m](https://huggingface.co/EleutherAI/pythia-160m) | GTX 1050 smoke test | Plain completion |
| [qwen3-8b](https://huggingface.co/Qwen/Qwen3-8B) | A100, Qwen family | Native template with `enable_thinking=False` |
| [gemma2-9b-it](https://huggingface.co/google/gemma-2-9b-it) | A100, Gemma family | Native chat template |
| [llama3.1-8b-instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | A100, Llama family | Native chat template |

On the GTX 1050, use the Pascal-compatible CUDA 11.8 wheel in a Python 3.11 environment:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e ".[gpu,dev]"
python -m head_jlens_tracing.inference --model pythia-160m
```

For a larger model on a 2 GB GTX 1050, install the optional 4-bit dependencies into the same environment and try NF4:
 
```bash
python -m pip install -e ".[gpu,quantization]"
python -m head_jlens_tracing.inference --model qwen3-1.7b --load-in-4bit
python -m head_jlens_tracing.inference --model pythia-1b --load-in-4bit
```

The 4-bit mode places the entire model on GPU. Available VRAM, prompt length, and quantization overhead determine whether it fits. Qwen3 uses its non-thinking template and each invocation scores one answer position. For reproducible interpretability comparisons, record the quantization setting in the report and compare with unquantized runs.

On RunPod, use the setup above, activate the environment and run:

```bash
python -m head_jlens_tracing.inference --model qwen3-8b
python -m head_jlens_tracing.inference --model gemma2-9b-it
python -m head_jlens_tracing.inference --model llama3.1-8b-instruct
```

The default prompt is a two-hop box question. Supply `--prompt` or `--prompt-file` for another input, `--offline` to use the local cache, or `--revision COMMIT` to reproduce a checkpoint. Preserve trailing spaces and newlines deliberately because they affect the next-token distribution. Gemma and Llama require Hub access to their gated repositories; accept their terms and authenticate before the first download. Qwen's template may insert an empty thinking block in the input; the runner records that prefix verbatim. Compare models on one-hop controls before interpreting two-hop differences, since the profiles differ in size, instruction tuning, template and tokenizer.

## Local setup and verification

On Linux, create the environment with `python3.11 -m venv .venv` and activate it with `source .venv/bin/activate`. In Windows PowerShell, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. Then run:

```bash
python -m pip install -e ".[dev]"
python -m head_jlens_tracing.cli preflight --config configs/experiments/boxes/pilot.json --device cpu
python -m pytest -q
```

For notebooks, also run `python -m pip install -e ".[notebooks]"` and select a kernel from that environment. The pilot configuration defines the seed and interpolation grid for the planned experiment. The current preflight reads the experiment ID and checks the selected environment.


## Head-level Jacobian lens

Use Pythia-160M for local inference smoke tests. The reference head lens uses model-specific attention hooks and fitted weights. Pythia inference does not validate those hooks.

The [reference implementation](https://github.com/filippo-merlo/head_level_jlens/tree/a2c06cc95de8eb9cd5032695648972f343d5d0f8) is included under [jlens/merlo](src/head_jlens_tracing/jlens/merlo) with its Apache-2.0 license. Imports and the checkout root were adapted for this package. The modules cover fitting, per-head residual writes, vocabulary readout, validation, site selection and activation swaps.

For lens work in a separate RunPod environment, install a compatible GPU build of torch (upstream uses 2.9 or later), then run:

    python -m pip install -e "." "transformers>=5.8,<6" "datasets>=3" "jlens @ git+https://github.com/anthropics/jacobian-lens.git"

    from head_jlens_tracing.jlens.merlo import model, readout

Use the model specifications in config.py and the checked lens loader in model.py. The [published lenses](https://huggingface.co/fmerlo/head-level-jlens) target specific Llama 3.1, Gemma 3 and Qwen3.5 checkpoints. Match the exact checkpoint and lens anchor before interpreting head scores. Gemma 2, Qwen3 and Pythia require their own fits and compatible hooks.

## Gated two-hop tracing

From the repository root on RunPod, use an environment with the GPU and head-lens dependencies described above and Hugging Face access to Llama-3.1-8B-Instruct. Use a new run directory for each invocation.

    python -m head_jlens_tracing.experiments.pipeline run --model llama3.1-8b-instruct --run-dir results/transfer-01

Follow the log from a second terminal and collect the artifacts after completion:

    tail -f results/transfer-01/progress.log
    python -m head_jlens_tracing.experiments.pipeline archive --run-dir results/transfer-01

For a local GPU check, use a single family per split:

    python -m head_jlens_tracing.experiments.pipeline run --model pythia-160m --offline --smoke --run-dir results/pythia-smoke

The gate counts a changed-answer validation pair only when both generated colors parse correctly. Read gate.json and status.json even when the run stops early. A qualifying full Llama run selects one source head and position on training families and applies a five-point interpolation on test families in the unswapped-to-swapped direction. Inspect selection.json, transfer.jsonl, downstream.jsonl and summary.csv. Each downstream vector is indexed by head number and measures the donor-minus-recipient locker score at the answer boundary. Subtract the matching alpha-zero row to obtain the intervention effect. The output margin uses the lowercase, unprefixed color tokens. The confidence interval resamples whole test families. Preserve raw generations when auditing parser misses.

## Fixed-head Qwen replication

Start in the existing RunPod environment at the repository root:

    run_dir="/workspace/results/qwen-replication-$(date -u +%Y%m%dT%H%M%SZ)"
    echo "$run_dir/progress.log"
    python -m head_jlens_tracing.experiments.replication --run-dir "$run_dir"

Follow progress with tail -f in another terminal. Archive the finished run with:

    python -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"

The checkpoint revision and source and receiver positions match the pilot. The bundled exclusion list contains all 100 pilot families. The replication draws 10 validation and 20 test families from the remaining 44. Each test family contributes two people, three swap types and two directions. Source L27H11 is patched at the question subject. Receiver L31H8 is measured at the answer boundary. The signed contrasts compare the alternate ownership assignment with the recipient assignment even when the double swap preserves the answer.

Read summary.csv for family-bootstrap intervals. The both_minus_contents row compares the candidate-minus-control locker response between double and contents-only swaps. Restoration contrasts compare the free source intervention with the same intervention while restoring one receiver head. Interpret restoration alongside the prespecified receiver replication. interventions.jsonl includes raw generations, clean reference margins, accepted first-token IDs and all patched measurements. positive_controls.jsonl records full-residual reconstruction errors. whole_attention rows patch all source attention heads together.

Generate the original pilot figure and CSV locally (requires matplotlib):

    python -m head_jlens_tracing.experiments.pilot_curves results/qwen35-4b-20261209T145925Z-results


### Qwen3.5-9B head J-lens fitting

[RunPod.md, section 11](RunPod.md#11-fit-and-audit-head-j-lens-for-qwen35-9b) covers a pinned, resumable local fit and its numerical and held-out transport audits. Start with the two-text smoke run before the 1,000-text fit. The resulting matrices cover all 16 heads in each of the eight full-attention layers. The frozen model is not fine-tuned; this estimates the original position-pooled head J-lens, not a head-to-head lens. GPU feasibility and lens quality must be established from the saved smoke and validation results.
