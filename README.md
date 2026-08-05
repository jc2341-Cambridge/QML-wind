# CNN--FC-QNN reproducibility package

This directory contains the source-only companion code for `../paper.tex`. It
implements data preparation, model training, classical baselines, temporal
evaluation, finite-shot QPU inference, and Rigetti readout-error mitigation
(REM).

The repository intentionally excludes ERA5 records, trained checkpoints,
predictions, hardware counts, calibration outputs, cloud task identifiers,
credentials, and private storage names. Generated files belong under
`artifacts/`, which is ignored by Git.

## Scope and scientific contract

The package fixes the manuscript configuration:

- ERA5 anchor: `51.75 N, 3.25 W` in South Wales.
- Input window: 24 hourly observations.
- Input channels: nine ERA5 predictors plus contemporaneous 10 m wind speed.
- Primary and secondary horizons: 1 h and 3 h.
- Proposed model: 681 trainable parameters.
- Deployed initialization: seed 40, selected from `{10, 20, 40, 80, 160}`.
- Hardware circuit: four qubits, two variational layers, nearest-neighbour
  CNOT chain, and Pauli-\(Z\) expectation measurements.
- Manuscript hardware budget: 1000 shots per forecast circuit.

The architecture search over qubit width, circuit depth, embedding, and
entanglement is documented in the manuscript but is not rerun by this package.
`src/config.py` and `assert_manuscript_architecture()` enforce the locked
four-qubit/two-layer, 681-parameter architecture.

## Protocol overview

```mermaid
flowchart LR
    A[External ERA5 CSVs<br/>2022–2024] --> B[Anchor filtering<br/>hourly continuity checks]
    B --> C[24 h windows<br/>purged seasonal blocks]
    C --> D[Locked CNN–FC-QNN<br/>681 parameters]
    D --> E[Seed screen<br/>2024 blocked-holdout RMSE]
    E --> F[Frozen validation-best<br/>seed-40 checkpoint]
    T[Untouched external<br/>2025 CSV] --> G[2025 windows]
    F --> H[Noiseless simulator]
    F --> I[IonQ raw counts]
    F --> J[Rigetti raw counts]
    K[Rigetti per-wire<br/>readout calibration] --> L[Tensor-product REM]
    J --> L
    G --> H
    G --> I
    G --> J
    H --> M[Metrics and analyses]
    I --> M
    L --> M
```

The proposed-model deployment screen fits each coarse seed on 2022–2023 plus
the non-validation remainder of 2024. The four fixed 2024 seasonal blocks and
every overlapping input/target window are excluded from fitting and provide
the RMSE used for seed selection, scheduling, early stopping, and
validation-best checkpoint retention. The program stops before loading 2025
if the selected seed is not the expected seed 40.

Classical neural baselines use the same coarse seed budget. Their scripts first
rank seeds with purged rolling-origin folds, then refit the selected seed using
the final seasonal holdout. SVR-RBF is deterministic.

## Directory layout

```text
code/
├── src/
│   ├── config.py       # locked manuscript constants
│   ├── data.py         # CSV loading, windows, purging, folds, scaling
│   ├── models.py       # 681-parameter CNN--FC-QNN
│   ├── baselines.py    # MLP, LSTM, PatchTST, matched-CNN heads, SVR
│   ├── training.py     # AdamW, scheduler, early stopping, metrics
│   ├── analysis.py     # temporal metrics and quantile sampling
│   ├── hardware.py     # sanitized Braket devices and sample circuits
│   └── rem.py          # tensor-product readout mitigation
├── scripts/
│   ├── train_proposed.py
│   ├── train_baselines.py
│   ├── train_svr.py
│   ├── select_hardware_indices.py
│   ├── evaluate_predictions.py
│   ├── calibrate_rigetti_rem.py
│   ├── run_hardware.py
│   └── audit_source_tree.py
├── tests/test_protocol.py
├── requirements.txt
└── .gitignore
```

## Environment

Python 3.11 is recommended. The dependency versions in `requirements.txt` are
the versions used to validate this package.

PowerShell setup:

```powershell
cd <path-to-code>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

No GitHub token or AWS key is required for installation, simulation, training,
or offline analysis.

## External data contract

Do not copy data into this source directory. Pass external file paths on the
command line.

Each yearly CSV must contain:

```text
valid_time, latitude, longitude,
u10, v10, t2m, d2m, msl, sp, blh, ssrd, tp
```

Requirements:

1. `valid_time` must be parseable as a timestamp.
2. The requested anchor rows must use latitude `51.75` and longitude `-3.25`.
3. Rows must be hourly and sortable by `valid_time`.
4. Missing predictor values are rejected.
5. `ws10` is computed as `sqrt(u10^2 + v10^2)`; it need not be present.
6. Windows never cross gaps in the hourly record.

Scaling statistics are fitted only from each run's fitting subset.

## Train the proposed model

```powershell
python scripts/train_proposed.py `
  --train-2022 ..\external\era5\2022.csv `
  --train-2023 ..\external\era5\2023.csv `
  --train-2024 ..\external\era5\2024.csv `
  --test-2025 ..\external\era5\2025.csv `
  --horizon 1 `
  --output artifacts
```

Important outputs:

- `artifacts/seed_selection.json`: candidates, blocked-holdout RMSE, and seed.
- `artifacts/selection/seed*.pt`: validation-best candidate checkpoints.
- `artifacts/cnn_fcqnn_h1_seed40.pt`: canonical frozen checkpoint.
- `artifacts/test_prediction_h1.npy`: one-time 2025 predictions.
- `artifacts/test_metrics_h1.json`: RMSE, MAE, \(R^2\), and Skill.

The checkpoint contains the state dictionary, seed, best epoch, validation
RMSE, model/training configuration, and input/target scaling statistics.

## Train classical baselines

Supported values of `--model` are `mlp`, `lstm`, `patchtst`, `cnn-mlp`,
`cnn-lstm`, and `cnn-patchtst`.

```powershell
python scripts/train_baselines.py `
  --model lstm `
  --train-2022 ..\external\era5\2022.csv `
  --train-2023 ..\external\era5\2023.csv `
  --train-2024 ..\external\era5\2024.csv `
  --test-2025 ..\external\era5\2025.csv
```

Matched-CNN models initialize and train their own CNN frontend; they do not
reuse the proposed model's CNN weights.

SVR-RBF:

```powershell
python scripts/train_svr.py `
  --train-2022 ..\external\era5\2022.csv `
  --train-2023 ..\external\era5\2023.csv `
  --train-2024 ..\external\era5\2024.csv `
  --test-2025 ..\external\era5\2025.csv
```

The SVR summary records `len(support_vectors) + 1` as dual degrees of freedom;
this is not reported as a neural parameter count.

## Offline evaluation

Generate a deterministic, residual-independent quantile-stratified index set:

```powershell
python scripts/select_hardware_indices.py `
  --test-2025 ..\external\era5\2025.csv `
  --sample-count <approved-task-count> `
  --output artifacts\hardware_indices.json
```

Generate full-year, monthly, seasonal, high-wind, and ramp-event metrics from
saved predictions:

```powershell
python scripts/evaluate_predictions.py `
  --test-2025 ..\external\era5\2025.csv `
  --prediction artifacts\test_prediction_h1.npy `
  --horizon 1 `
  --output artifacts\temporal_metrics_h1.json
```

## Hardware execution

### Safety boundary

Hardware commands are dry-run by default. A paid forecast submission requires:

1. `--execute`;
2. `--max-tasks` at least as large as the requested index count;
3. a checkpoint whose embedded seed is exactly 40;
4. for Rigetti, a calibration file with matching shots and wire order.

The script validates indices, checkpoint parameters, calibration shape, shot
count, physical-wire order, and rewiring configuration before submitting a
forecast task. Counts are saved after every completed task, allowing an
interrupted run to resume without resubmitting completed samples.

### AWS runtime configuration

Never put AWS credentials, account IDs, task ARNs, or real bucket names in this
repository. Use the standard AWS credential-provider chain outside the project.
Only the private result location is supplied through environment variables:

```powershell
$env:BRAKET_S3_BUCKET = "your-private-bucket"
$env:BRAKET_S3_PREFIX = "cnn-fcqnn-paper"
```

The device ARNs in `src/config.py` are public AWS device identifiers, not
project or account identifiers.

Check device access without submitting a task:

```powershell
python scripts/run_hardware.py --backend rigetti --check-device
python scripts/run_hardware.py --backend ionq --check-device
```

### Shot modes

- `--shots 1000`: manuscript protocol.
- `--shots 100`: lower-cost pilot protocol only.

Outputs include the shot count and protocol label in both filenames and
metadata. Do not report 100-shot pilot results as manuscript-protocol results.

### Rigetti REM calibration

The Rigetti protocol uses physical wires `[100, 99, 90, 81]` with
`disable_qubit_rewiring=True`.

Dry run:

```powershell
python scripts/calibrate_rigetti_rem.py --shots 1000
```

Paid calibration:

```powershell
python scripts/calibrate_rigetti_rem.py `
  --shots 1000 `
  --execute `
  --confirm-tasks 8
```

The output contains four per-wire assignment matrices, their \(16\times16\)
Kronecker product, the Moore--Penrose pseudoinverse, condition number, and raw
calibration counts. REM applies the pseudoinverse, clips negative
quasi-probabilities to zero, renormalizes to the simplex, and reconstructs the
four Pauli-\(Z\) expectations.

### Rigetti forecast execution

Dry run:

```powershell
python scripts/run_hardware.py `
  --backend rigetti `
  --checkpoint artifacts\cnn_fcqnn_h1_seed40.pt `
  --test-2025 ..\external\era5\2025.csv `
  --indices artifacts\hardware_indices.json `
  --shots 1000 `
  --confusion-inverse artifacts\rigetti_calibration_1000shots.json
```

Paid execution:

```powershell
python scripts/run_hardware.py `
  --backend rigetti `
  --checkpoint artifacts\cnn_fcqnn_h1_seed40.pt `
  --test-2025 ..\external\era5\2025.csv `
  --indices artifacts\hardware_indices.json `
  --shots 1000 `
  --confusion-inverse artifacts\rigetti_calibration_1000shots.json `
  --execute `
  --max-tasks <approved-task-count>
```

### IonQ forecast execution

IonQ uses logical wires `[0, 1, 2, 3]` and raw readout. Passing a Rigetti
calibration file to an IonQ run is rejected.

```powershell
python scripts/run_hardware.py `
  --backend ionq `
  --checkpoint artifacts\cnn_fcqnn_h1_seed40.pt `
  --test-2025 ..\external\era5\2025.csv `
  --indices artifacts\hardware_indices.json `
  --shots 1000 `
  --execute `
  --max-tasks <approved-task-count>
```

The historical project contains a 100-shot IonQ pilot. The 1000-shot path in
this package implements the manuscript setting but requires a new paid run.

## Verification

Run from the package root:

```powershell
python scripts/audit_source_tree.py
python -m pytest
```

The tests verify:

- the 681-parameter model invariant;
- seed and hardware constants;
- identity behavior of the REM implementation;
- deterministic, unique quantile sampling;
- the finite-shot circuit on local devices with both IonQ and Rigetti wire
  labels.

The source-tree audit rejects datasets, checkpoints, result artifacts, local
absolute paths, stale deployment-seed references, AWS credentials and
identifiers, GitHub token formats, private keys, and private storage locations.

## Security and publication policy

- Do not add `.env`, `.aws`, credential, token, private-key, cost-ledger, task
  manifest, checkpoint, data, or result files.
- Do not paste GitHub personal access tokens into commands, remotes, source
  files, notebooks, or documentation.
- Use Git Credential Manager or an authenticated GitHub CLI session for GitHub
  access; neither stores a token in this source tree.
- If a token has ever been committed or shared, revoke it in GitHub immediately
  and create a replacement with the minimum required permissions. Deleting the
  current file is not sufficient because Git history may retain the secret.
- Commit this directory's source files only. Keep all generated artifacts and
  cloud evidence outside the commit.

## Known limits

- Data and checkpoints are intentionally not distributed here.
- Architecture-sweep figures and manuscript numerical tables are not generated
  from hard-coded values in this package.
- QPU availability, queueing, pricing, permissions, and calibration drift are
  external runtime conditions.
- A successful local test or dry run does not certify a paid QPU result.
- Physical-QPU metrics are valid only for their recorded checkpoint, indices,
  shots, calibration, and device session.

