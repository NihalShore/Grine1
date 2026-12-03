# Grine1 — Virtual Embryo Challenge,

Grine1 is a CPU-first Task 2 model for joint prediction of MERFISH expression and 3D cell positions. It registers snapshots with a right-handed PCA initialization, projects both input stages into one shared expression basis, builds a joint expression/geometry cost, solves an entropic optimal-transport coupling, and refines the rigid transform with weighted Kabsch updates. By default, it uses deterministic soft-coupling barycenters for interpolation or extrapolation; this preserves coupling uncertainty and does not claim that OT edges are biological lineages. A hard one-to-one assignment remains available as an explicit ablation with `SolverConfig(pairing_method="assignment")`.

Grine1 also includes a conservative, cell-preserving global-residual candidate. It starts from the official `copy_last` stage and applies a single gate to a frame-invariant log-radius trend and per-gene mean-expression trend. This avoids inferring cross-embryo cell identities and preserves the later-stage cell count and neighborhood arrangement. The validation search compares this candidate with the joint OT model and the official floor, then selects `copy_last` unless a candidate improves the paired score without a material regression in any metric group.

The challenge website reports that the 2026 submission deadline has passed. This repository is for reproducible research and local evaluation; it cannot be submitted to the closed 2026 competition. It contains no challenge dataset or hidden target. Use only data you are authorized to access, keep it outside this repository, and follow the challenge's data terms.

## Install

Use Python 3.11 or 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[score]"
```

The required stack is NumPy, SciPy, pandas, and AnnData. The Sinkhorn updates run in stable log space with SciPy. `veckit` is optional and is only needed for local scoring.

## Tests

Install the test extra and run the contract and solver tests:

```powershell
pip install -e ".[test]"
pytest -q
```

The writer applies deterministic uniform subsampling without replacement when a prediction exceeds `--max-cells`. This applies to joint OT, global-residual, and `copy_last` search artifacts; expression rows and spatial coordinates stay aligned, and the selection metadata is recorded in `.uns`.

## Data-free synthetic run

```powershell
grine1-synthetic --output-dir demo-output
```

This creates three `.h5ad` files: a prediction, a synthetic target, and an earlier reference. It does not access or download challenge data.

## Compare with copy-last on synthetic scenes

```powershell
grine1-synthetic-benchmark --seeds 12 --output synthetic-benchmark.json
```

The report compares Grine1 with the earlier-input `copy_last` baseline on stationary and smooth synthetic scenes. It reports raw metric losses, per-group loss ratios when the baseline loss is nonzero, and a paired scene bootstrap interval when all groups are comparable. Ratios against a near-zero baseline are marked undefined rather than inflated. These are transparent synthetic proxies, not `veckit` metrics or official Task 2 benchmark scores. Do not describe a synthetic win as a validation-board or leaderboard win.

## Predict from authorized local data

Download the exact ordered gene panel for the board from the official data page, then provide two released `.h5ad` stages in chronological order. Each source must contain all genes in the selected board panel and `obsm["spatial_3D"]`.

Embryo interpolation example (E7.25 and E8.0 bracket E7.75):

```powershell
grine1-predict `
  --setting embryo_interp `
  --earlier data/E7.25.h5ad --earlier-time 7.25 `
  --later data/E8.0.h5ad --later-time 8.0 `
  --target-time 7.75 `
  --genes panels/T2__embryo__test_interp.genes.txt `
  --max-cells 1500 --output predictions/Grine1_E7.75.h5ad
```

Heart extrapolation example (E8.75 and E9.5 project to E12.5):

```powershell
grine1-predict `
  --setting heart_extrap --extrapolate `
  --earlier data/E8.75.h5ad --earlier-time 8.75 `
  --later data/E9.5.h5ad --later-time 9.5 `
  --target-time 12.5 `
  --genes panels/T2__heart__test_extrap.genes.txt `
  --max-cells 1500 --output predictions/Grine1_E12.5.h5ad
```

For interpolation use `embryo_interp` or `heart_interp` and omit `--extrapolate`. Use the exact panel for the intended board; the official embryo validation and test panels differ. `--z-spacing 0` disables section-spacing normalization. Extrapolation applies a damped per-interval velocity; adjust `--extrapolation-damping` when calibrating against an authorized local validation target. Tune `--geometry-weight`, `--entropy`, and `--seed` only using data that is valid for your evaluation phase.

## Local scoring

The offline scorer compares your prediction with a local target that you provide. A score against a training or synthetic target is a pipeline check, not an estimate of hidden-test performance.

```powershell
grine1-score --setting embryo `
  --prediction demo-output/grine1_prediction.h5ad `
  --target demo-output/synthetic_target.h5ad `
  --reference demo-output/synthetic_reference.h5ad
```

For heart use `--setting heart`. `veckit` calls are made one at a time; each run records the selected seed in its output when `--output result.json` is provided.

## Sequential local parameter search

`grine1-search` scores the official `copy_last` floor, three joint-OT settings, and four strengths of the cell-preserving global residual across paired scorer seeds `0, 1, 2`. Runs are sequential with `veckit`. A Grine1 candidate is selected only if every paired seed improves, its mean gain exceeds its seed-to-seed standard deviation by at least 0.5 points, and no metric group loses more than one point on average; otherwise it writes the exact `copy_last` floor. For embryo interpolation, that floor copies E8.0. The report includes raw metrics, all four group scores, per-seed gains, the Pareto frontier, and SHA-256 hashes. This requires an authorized local validation target. Validation-anchor scoring is local model-selection evidence, not a hidden-test or leaderboard result.

```powershell
grine1-search --board embryo_val_interp --setting embryo `
  --earlier data/E7.25.h5ad --earlier-time 7.25 `
  --later data/E8.0.h5ad --later-time 8.0 `
  --target-time 7.5 --genes panels/T2__embryo__val_interp.genes.txt `
  --target data/E7.5_local_validation.h5ad --reference data/E7.25.h5ad `
  --output-dir search-output
```

The output directory contains the selected `best_prediction.h5ad`, per-run `.h5ad` files, a JSONL `trajectory.jsonl`, and a `manifest.json` with the run configuration and SHA-256 hashes. The tool does not upload data or predictions.

## Colab validation notebook

`Grine1_Task2_Official_Validation.ipynb` provides a Colab workflow for the unlocked E7.5 embryo validation answer. Open the notebook in Colab, run the setup cell, then upload the released `E7.25.h5ad`, `E8.0.h5ad`, `E7.5.h5ad`, and exact `T2__embryo__val_interp.genes.txt` panel when prompted. The notebook verifies the training-file checksums and panel length, scores the official E8.0 `copy_last` floor and both model families with `veckit`, and applies the same paired-seed and metric-group selection guard. Its report is written in the temporary runtime under `/content/grine1_results`; download any artifacts you need before the Colab runtime ends.

This is an evaluation workflow, not evidence that Grine1 already beats `copy_last`. Treat it as a win only if the final reported E7.5 validation score is higher, and keep that result separate from the hidden E7.75 test and the closed 2026 competition leaderboard.

## Model and output contract

- Model name stored in `.uns["model"]`: `Grine1`.
- `.X`: non-negative log-normalized expression, stored as CSR float32.
- `.var_names`: exact ordered panel supplied by `--genes`.
- `.obsm["spatial_3D"]`: finite float32 `[n_cells, 3]` coordinates.
- `.uns` records the setting and target time.
- The cell count defaults to 1,500 and can be changed with `--max-cells` to match a board's published bounds.

The solver uses balanced OT on subsampled cells to control CPU memory. Balanced OT still assumes equal mass and cannot represent division/death explicitly; barycentric summaries may also smooth cell-state variation. The pairing choice is therefore a model hypothesis to compare on authorized validation, not a validated biological correspondence. Its output is a research baseline, not a validated biological prediction. Validate format and metrics against the appropriate local references before drawing conclusions.

## Scope and evidence

This codebase does not include an autonomous agent runtime, a completed agent trajectory, or a competition submission. For Agent Team claims, preserve the actual prompts, tool trace, harness, and generated artifact hashes from the run; do not reconstruct evidence after the fact. The challenge rules require that any agent-run evidence correspond to the real prediction run.

## References

- [Challenge Task 2 and splits](https://virtualembryo.ai/challenge/tasks)
- [Dataset and ordered gene panels](https://virtualembryo.ai/challenge/data)
- [Challenge rules](https://virtualembryo.ai/challenge/rules)
- [Official local scorer (`veckit`)](https://github.com/aristoteleo/veckit)


