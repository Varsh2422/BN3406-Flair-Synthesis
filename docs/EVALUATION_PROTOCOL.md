# Evaluation protocol

## Scope and data identity

`evaluate.py` evaluates the supplied U-Net checkpoint on prepared slices. It defaults
to validation. Test inference requires `--split test --confirm-frozen-test` and must
only be used after the team explicitly freezes checkpoints. Pilot selection takes
the first sorted patient IDs and **all** retained cases/timepoints for those patients.

The epoch-30 U-Net uses 192×192 crops, 30 uniformly sampled eligible axial slices per
case, inputs T1n/T1c/T2w and a single FLAIR output. This is sampled/cropped evaluation,
not full-volume evaluation. Patient IDs group repeat timepoints. The loader checks
all manifest split identities for patient leakage, even when only validation arrays
are downloaded. It validates shape, finite values, input/target intensity bounds,
and binary nonempty brain masks. These checks cannot establish anatomical alignment
or the provenance of a supplied mask: confirm these with the preparation owner.

Use the **original byte-identical training manifest**. `--data-root` relocates its
array paths without editing that manifest. The prepared_30 manifest supplied on
7 November has identical parsed contents to the training manifest but a different
file hash; therefore commands below deliberately use the training-run manifest.
No preprocessing, resizing, clipping or prediction rescaling occurs in evaluation.

## Numerical definitions

- Pool absolute/squared errors and eligible pixel counts within each patient across
  all evaluated slices/timepoints. MAE and MSE divide those pooled sums by counts.
- Full-image scores include background. Brain scores use the supplied input-derived
  brain mask. Never infer a brain mask from the FLAIR target.
- PSNR is `-10 log10(max(patient_MSE, 1e-12))`, fixed intensity range 1, maximum
  120 dB. Predictions remain raw, including values outside [0,1].
- Full-image SSIM: 11×11 Gaussian, sigma 1.5, K1=.01, K2=.03, population moments,
  **replicated edge padding**, one map value per image pixel. Pool map sums/counts
  within patients. This explicit boundary convention is independently checked by
  a NumPy sliding-window reference with absolute float32 tolerance 1e-5.
- Supplementary foreground-window SSIM retains the original unpadded implementation:
  only windows wholly inside the brain qualify. Training and checkpoint-selection
  metrics are unchanged. `baseline_foreground_summary.json` uses the original
  `PatientMetrics` implementation for direct handoff reproduction.
- Patient summaries weight patients equally and use sample SD (`ddof=1`). Fewer
  than two eligible patients gives unavailable SD. Empty regions give unavailable
  scores, never zero. CSV blanks represent unavailable values.
- Whole-tumour/ED metrics require verified label IDs. Missing annotation, partial
  annotation, absent region and unverified labels are recorded distinctly. Partial
  annotation scores cover annotated slices only and include coverage counts.
- Out-of-range fraction counts raw brain predictions below 0 or above 1.

## Running on the supplied Windows files

From the repository root in PowerShell:

```powershell
$run = 'C:\Users\yeobe\Downloads\BN3406 Baseline training and handoff\runs\unet30_baseline_20261104_133128_544416'
.\.venv\Scripts\python.exe evaluate.py --checkpoint "$run\best_model.pt" --manifest "$run\manifest.json" --data-root 'C:\Users\yeobe\Downloads\prepared_30' --output outputs/validation_new --device cpu
```

Add `--max-patients 2` for a pilot. Output must be a new directory. No training is
performed. The default batch size is 8, CPU threads 4, precision float32. Add
`--save-predictions` only if bulk outputs are needed; these stay under ignored
`outputs/`. Run checks with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.

## Exports and limitations

- `patient_metrics.csv`, `summary_metrics.csv`: patient-pooled metrics/counts/statuses.
- `baseline_foreground_summary.json`: unchanged baseline metric definitions.
- `timing.csv`, `batch_timing.csv`: measured model-only inference after three warm-up
  batches. Inputs are transferred before timing; device synchronization brackets
  inference on CUDA. Loading, metric computation, saving and figures are excluded.
  Seconds/patient is total model time divided by evaluated patients, not individually
  timed patient latency. Final partial batches are included.
- `training_timing.json`: summed logged epoch seconds, hardware and log hash.
  Total session time is unknown. Different training hardware/budgets prevent a
  controlled training-speed comparison.
- `prediction_index.csv`: patient/case/slice/original-z identities and optional file
  paths. Geometry remains limited to whatever the frozen records provide; no
  original-space NIfTI reconstruction is claimed.
- `run_metadata.json`: checkpoint/manifest/source hashes, hardware, preprocessing,
  evaluated records and pilot exclusions. `status.json` must say complete before
  using a run's results. Interrupted runs are not complete evaluations.
- `good.png`, `typical.png`, `poor.png` and `qualitative_selection.json`: minimum,
  middle-ranked and maximum patient brain MAE (ties use patient ID). The middle
  evaluated slice is used when no verified tumour annotation is available. Verified
  masks select the slice of largest whole-tumour area. Display limits are fixed
  [0,1], including absolute-error maps; numerical scores always use raw values.
- `paired_comparisons.csv` is header-only when just U-Net is available. It is not a
  claim that a paired comparison ran. Multi-model orchestration still needs the
  corresponding artifacts and integration. Verified tumour close-ups are exported
  by the regional supplement described below.

## Optional annotations and other models

The frozen manifest has no segmentation references. `--annotations sidecar.json`
can add masks without changing its hash. The sidecar must contain:

```text
manifest_sha256: exact original manifest hash
labels:
  allowed: all documented integer labels, including background 0
  whole_tumour: documented union of tumour labels (exclude background)
  ed: documented oedema labels, a nonempty subset of whole_tumour
  source: supplied dataset document/version explaining these labels
records:
  <case_id>:
    seg: path relative to sidecar, array shape (S,1,H,W)
    original_z: exact ordered indices from frozen record
    alignment: preparation provenance describing crop/orientation/resampling
```

No numeric ED mapping is guessed here. Annotation shape, label values and slice
identities are checked, but manual/source-code confirmation of spatial alignment
is still necessary. Label resampling, if needed upstream, must use nearest neighbor.

### Label documentation found on 7 November 2026

An [official BraTS 2023 organizer response](https://www.synapse.org/Synapse%3Asyn51156910/discussion/threadId%3D10189)
documents the adult-glioma release as background 0, necrotic core 1,
peritumoral oedema/infiltrated tissue 2, and enhancing tumour 3. Whole tumour
is the union of 1, 2 and 3. The organizer explicitly identifies the change
from enhancing-tumour label 4 in the previous release.

The [BraSyn 2023 synthesis paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10441440/)
describes the earlier convention with enhancing tumour 4, ED 2 and necrotic
core 1. Therefore a release-name assumption is insufficient: inspect local
label values, establish source-data identity and check alignment before
attaching a mapping to this evaluation. Neither masks nor label IDs are
silently remapped by the evaluation loader.

### Verifying and preparing the local source masks

Install `requirements-evaluation.txt` for NiBabel. The validation-only preparation
script checks all raw modality and segmentation shapes/affines, reproduces each
prepared input and FLAIR target within absolute tolerance 1e-6 using the documented
percentiles, verifies the input-union brain mask exactly, and then extracts the
same centre crop and ordered `original_z` indices from the segmentation. No label
interpolation or resampling occurs. The GLI label set must be {0,1,2,3} or a subset.
An annotation sidecar is published only when every validation case passes.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_evaluation_annotations.py --manifest "$run\manifest.json" --data-root 'C:\Users\yeobe\Downloads\prepared_30' --raw-root 'C:\Users\yeobe\Downloads\BraTS2023\BraTS2023' --output outputs/annotations_val_new
.\.venv\Scripts\python.exe evaluate_regions.py --run outputs/validation_new --annotations outputs/annotations_val_new/annotations.json --output outputs/validation_regions_new
```

The second command requires a completed full validation run, the same checkpoint,
manifest and patient/case/slice cohort, and complete hash-verified annotations.
It reuses the original full-image/brain scores and adds patient-pooled tumour and
ED MAE. Only slices containing whole-tumour pixels need a second model prediction;
the other slices contribute zero eligible ROI pixels. **All** retained slices
remain in annotation coverage counts. A patient with no ROI pixels gets N/A.

The supplement exports updated patient/summary tables, its own provenance and
additional model runtime, and good/typical/poor tumour views. Patients are ranked
by baseline brain MAE; the largest whole-tumour-area slice across each patient's
evaluated cases/timepoints supplies the view. Close-ups use a bounding box with
eight-pixel margin and identical limits across reference/prediction/error panels.
Absent tumour is recorded explicitly. This additional ROI pass is not included
in the original run's model-only throughput figure.

`src/evaluation.py` also provides an explicit owner-adapter interface for future
pix2pix/ablation generators: `module:function(checkpoint_path, device)` returns
`(model, metadata)`. Metadata must verify `manifest_sha256`, `data_kind`,
`debug_overfit=false`, modality order, intensity range and input mode. The callable
model must map normalized (B,3,H,W) inputs to raw (B,1,H,W) predictions on the agreed
scale. This scaffolding is not a tested pix2pix implementation. No pix2pix artifacts
have yet been supplied and no multi-model MRI results are claimed.

## Matched model runner (8 November 2026)

`evaluate_models.py` now runs U-Net checkpoints and explicit owner adapters through
the same `evaluate.py` implementation. Copy `configs/evaluation_models.example.json`
to a local file and replace the placeholders. Checkpoint/report paths resolve relative
to that JSON file. Adapter modules must be importable from the repository/environment.
Do not guess an architecture or load a discriminator as the generator.

```powershell
.\.venv\Scripts\python.exe evaluate_models.py --models local_models.json --baseline unet --manifest "$run\manifest.json" --data-root 'C:\Users\yeobe\Downloads\prepared_30' --annotations outputs/annotations_val_20261107/annotations.json --output outputs/matched_validation --device cpu --batch-size 8 --cpu-threads 4
```

The runner checks all checkpoints before starting inference, fixes their hashes,
and runs serially with identical cohort, annotation and hardware/settings checks.
It exports combined patient/summary tables, paired patient differences and improvement
counts/proportions, timing and prediction indices. Each model keeps its own complete
run metadata and training-time records. Prediction arrays are not saved by default.
The joint figures use the baseline's good/typical/poor patient ranking and exact
same case and slice for every model, with tumour close-ups when masks are available.
Display/error limits are 0–1. Raw predictions supply the metrics.

Differences are model minus baseline. Negative MAE/MSE and positive PSNR/SSIM
indicate improvement. Ties do not count as improvement. Missing regions remain N/A.
The fixture comparison test uses two identical synthetic generators to verify zero
paired differences. It is software verification, not evidence of MRI performance.

### Final test procedure

First obtain team confirmation of the final checkpoint identities. Set `frozen`
to true and supply the SHA-256 for **every** model in the specification. Only then:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_evaluation_annotations.py --manifest "$run\manifest.json" --data-root 'C:\Users\yeobe\Downloads\prepared_30' --raw-root 'C:\Users\yeobe\Downloads\BraTS2023\BraTS2023' --split test --confirm-frozen-test --output outputs/annotations_test
.\.venv\Scripts\python.exe evaluate_models.py --models frozen_models.json --baseline unet --manifest "$run\manifest.json" --data-root 'C:\Users\yeobe\Downloads\prepared_30' --annotations outputs/annotations_test/annotations.json --split test --confirm-frozen-test --output outputs/matched_test --device cpu --batch-size 8 --cpu-threads 4
```

The explicit flags record the operator's confirmation; they cannot independently
establish that the team froze its models. Do not run test preparation/inference
while checkpoints are still being selected. Do not tune from the test outputs.
