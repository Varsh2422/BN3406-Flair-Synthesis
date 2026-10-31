# BN3406: baseline + infrastructure starter

This package is for Varrshane's role in T2-FLAIR synthesis. Task:
T1n + T1c + T2w → continuous FLAIR intensities. It includes a working U-Net,
training/evaluation infrastructure, data-free tests, and a five-person plan.
It contains no BraTS data and no trained MRI model. Software fixture scores are
not scientific results. See TESTED.md for what was actually executed.

## Put the files in your existing project

1. Unzip to a temporary folder and open it alongside your existing repository.
2. Commit/save your current work before replacing `train.py` and
   `src/models/unet.py`. The default model keeps the same architecture and
   parameter count you already checked; the training script is expanded.
3. Copy this package's `src`, `configs`, `scripts`, `tests`, `docs`, `train.py`,
   `infer.py`, `requirements-baseline.txt`, `README_BASELINE.md`, `TESTED.md`, and
   `TEAM_PLAN.md` into your repository. Merge existing directories; preserve
   teammates' files and your root README. Merge gitignore_additions.txt into
   the existing .gitignore. Do not copy the temporary package folder as an
   extra nested repository.
4. Work on `feature/unet-baseline`. Review your Git diff before committing.
   These files have not been pushed to your GitHub repository for you.

Start new runs with this expanded trainer. Checkpoints from the earlier short
train.py example use a different format and cannot be resumed by this version.

## Install in your existing Windows VS Code environment

You already installed torch. These commands explicitly use the same .venv:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
.\.venv\Scripts\python.exe src/models/unet.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Select `.venv\Scripts\python.exe` as VS Code's Python interpreter. A CPU build
of torch is sufficient for these checks. The independent scikit-image reference
test is optional and skips if scikit-image is absent. To run that check too:

```powershell
.\.venv\Scripts\python.exe -m pip install scikit-image
```

The tested reference library is a development check, not a training dependency.
Python 3.10+ and torch 2.3+ are assumed by the code; actual runtime validation
here was on Python 3.12 and torch 2.15 CPU, not every supported combination.

## Run now, before data arrives

Small CPU pipeline check (reduced channel widths for speed):

```powershell
.\.venv\Scripts\python.exe train.py --synthetic --config configs/smoke.json --run-dir runs/smoke
```

Use a new run directory for each new experiment. `runs/smoke` must not already
exist. Alternatively omit `--run-dir` to get a fresh timestamped folder.

Check the FULL 7,760,097-parameter baseline on synthetic data:

```powershell
.\.venv\Scripts\python.exe train.py --synthetic --epochs 3 --batch-size 4 --run-dir runs/full_baseline_check
```

Evaluate the small synthetic checkpoint and check prediction export:

```powershell
.\.venv\Scripts\python.exe infer.py --checkpoint runs/smoke/best_model.pt --output runs/smoke_validation --save-predictions
```

Try an intentionally shared training/validation debug subset:

```powershell
.\.venv\Scripts\python.exe train.py --synthetic --overfit --config configs/smoke.json --epochs 60 --run-dir runs/debug_overfit
```

This intentionally reuses up to eight training slices for validation to diagnose
optimization. Its numbers are never held-out results; infer.py rejects these
debug checkpoints. A short check need not reach zero loss. Verify a downward
training trend and inspect whether the model responds to the inputs.

## Exercise the file adapter without MRI

```powershell
.\.venv\Scripts\python.exe scripts/make_fixture.py --output data/software_fixture
.\.venv\Scripts\python.exe train.py --manifest data/software_fixture/manifest.json --config configs/smoke.json --run-dir runs/file_fixture
.\.venv\Scripts\python.exe infer.py --checkpoint runs/file_fixture/best_model.pt --split test --output runs/file_fixture_test --save-predictions
```

This tests the exact file-based interface that Toon Siang can supply. These are
still fake cases. Their data_kind is synthetic_fixture in saved metadata.

## When the real data is ready

Read docs/DATA_CONTRACT.md with Toon Siang first. No raw NIfTI loader or medical
preprocessing is included; those belong to the data role. The adapter expects
aligned, normalized slice stacks and a manifest with frozen patient splits.

Local two-epoch integration check, if local CPU speed permits:

```powershell
.\.venv\Scripts\python.exe train.py --manifest data/prepared/manifest.json --epochs 2 --batch-size 2 --run-dir runs/mri_integration
```

Real training in a GPU Colab runtime, from the repository root:

```python
# Colab code cells, after cloning/checking out feature/unet-baseline:
!pip install -r requirements-baseline.txt
!python -c "import torch; print(torch.cuda.is_available())"

# Replace both paths with YOUR actual data/run locations.
!python train.py --manifest /content/prepared/manifest.json --device cuda --run-dir /content/drive/MyDrive/BN3406/runs/unet_l1_seed42
```

Mount Drive first if using that output path. Mounting, authentication, dataset
download, and private-repo cloning are not automated here. Colab output checkpoints
must be written/copied to persistent storage before a runtime ends. Keep data on
local runtime disk if practical. A GPU, its type, and availability are not guaranteed.

Measure the first real epoch before committing to 30 epochs. Default: Adam lr=1e-4,
batch=8, max 30 epochs, patience=6, fixed LR, no augmentation, no mixed precision.
Reduce batch size on out-of-memory, and use that agreed batch size for comparisons.
If compute is limited, freeze a shared training-patient subset and document it;
do not quietly give one method less data. You can enable AMP in a copied config
after a correctness check, but the CUDA/AMP path was not tested here.

## Resume at an epoch boundary

Repeat the SAME data/config flags, set a higher total epoch limit, and use the
last checkpoint. Here the 3-epoch smoke run is continued to a total of 6 epochs:

```powershell
.\.venv\Scripts\python.exe train.py --synthetic --config configs/smoke.json --epochs 6 --resume runs/smoke/last_model.pt
```

MRI example in Colab:

```python
!python train.py --manifest /content/prepared/manifest.json --epochs 40 --device cuda --resume /content/drive/MyDrive/BN3406/runs/unet_l1_seed42/last_model.pt
```

Resuming restores model, optimizer, scaler, RNG states, loader generator, best
score, and patience counter. It appends to the original log. Config changes
other than total epochs are rejected, as are changed manifests. A relocated
data directory is allowed if the relative-path manifest bytes are unchanged.
Exact CPU continuation was tested; bitwise equivalence across hardware, CUDA,
library versions, or worker settings is not promised. If interrupted mid-write,
a log/checkpoint mismatch is rejected rather than silently producing duplicate
epochs. Keep that run as evidence and start a new run if recovery is needed.
Resume with unchanged source code and library environment; the config/manifest
checks do not prove that external data bytes or Python source are unchanged.

## Validation and final held-out test

```powershell
.\.venv\Scripts\python.exe infer.py --checkpoint runs/REAL_RUN/best_model.pt --split val --output runs/REAL_RUN_val
# After configurations/checkpoints are frozen, perform the coordinated test:
.\.venv\Scripts\python.exe infer.py --checkpoint runs/REAL_RUN/best_model.pt --split test --output runs/REAL_RUN_test --save-predictions
```

Use paths for real runs, not the literal REAL_RUN placeholder. Test is never
run by train.py. infer.py defaults to val. It saves patient_metrics.csv,
summary.json, example.png, and prediction_index.json; optional predictions are
raw float32 (S,1,H,W) .npy stacks. Toon Siang must reconstruct geometry for any
whole-volume segmentation experiment. The saved manifest/hash ties results to
one split and preprocessing version.

## Outputs of a training run

| File | Purpose |
|---|---|
| config.json | Original experiment, data source, model settings |
| manifest.json | Frozen real-data manifest snapshot, when provided |
| environment.json | Python/library/device/Git provenance |
| source_snapshot/ | Exact local Python source for this run |
| training_log.csv | Epoch losses, patient-mean validation metrics, LR, time |
| best_model.pt | Checkpoint selected by validation foreground SSIM |
| last_model.pt | Most recent complete epoch, for resuming |
| best_validation.json | Best epoch and its validation metrics |
| figures/best_validation.png | Same fixed validation example each time |
| learning_curves.png | Training/validation objective and validation SSIM |

Do not commit data, .venv, runs, or model checkpoints to Git. Commit source,
configs, split manifests without private paths, and selected small final figures
or tables in your team's agreed results folders. Keep large outputs on Drive/HPC.

## Optional controlled ablations

```powershell
.\.venv\Scripts\python.exe train.py --manifest data/prepared/manifest.json --config configs/ssim_ablation.json --run-dir runs/unet_l1_ssim
.\.venv\Scripts\python.exe train.py --manifest data/prepared/manifest.json --config configs/t2_only_ablation.json --run-dir runs/unet_t2_only
```

These configs override baseline defaults. SSIM weight .2 is a starting hypothesis,
not an optimized value. T2-only zeros the T1n/T1c channels in both training and
evaluation while retaining the same architecture/parameter count. It does not
prove modality importance from a single run; it provides a controlled comparison.
The GAN trainer is NOT supplied: Aakash owns its two-network update loop, but can
reuse the data contract, UNet2D, metrics, plotting, and provenance helpers.
