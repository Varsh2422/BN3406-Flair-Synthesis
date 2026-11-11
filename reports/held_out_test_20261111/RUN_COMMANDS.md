# Reproducing the frozen test evaluation

Run from the repository root at commit `463c16f05a7dc735f250ee4f320bad633965187c`, with the dependencies installed in `.venv`. The MRI data and checkpoints are external and are not included in Git. Their original paths and SHA-256 identities are recorded in `frozen_selection.json` and each model's `run_metadata.json`. If paths change, update local copies of the model specs while retaining the checkpoint hashes and original manifests.

The completed results should be reused for reporting. These commands document reproduction; they are not an instruction to evaluate the test set repeatedly for tuning. Use a new output directory for any reproducibility run.

## Verified annotations

The existing annotations are in `outputs/annotations_test_20261111`. If they are unavailable, rebuild them from the same raw source, prepared arrays and frozen pix2pix manifest:

```powershell
.venv/Scripts/python.exe scripts/prepare_evaluation_annotations.py --manifest "C:/Users/yeobe/Downloads/pix2pix_runs/p2p_main_gpu/manifest.json" --data-root "C:/Users/yeobe/Downloads/prepared_30" --raw-root "C:/Users/yeobe/Downloads/BraTS2023/BraTS2023" --split test --confirm-frozen-test --output outputs/annotations_test_reproduction
```

The U-Net checkpoint retains its original manifest hash. Its annotation sidecar must reference the identical segmentation records and label definitions, changing only `manifest_sha256` to the U-Net manifest's recorded SHA-256. This is valid because the two original manifests have exactly equal parsed contents. Do not alter either original manifest or checkpoint. See `annotation_manifest_contract.json` and the archived orchestration script for the exact sidecar construction and checks.

## Inference

For each of `unet`, `pix2pix`, `pix2pix_ssim`, and `pix2pix_lam10`, use its saved model spec and original manifest. For example, the headline pix2pix command is:

```powershell
.venv/Scripts/python.exe evaluate.py --model-spec reports/held_out_test_20261111/pix2pix/model_spec.json --manifest "C:/Users/yeobe/Downloads/pix2pix_runs/p2p_main_gpu/manifest.json" --data-root "C:/Users/yeobe/Downloads/prepared_30" --annotations outputs/annotations_test_20261111/annotations.json --split test --confirm-frozen-test --output outputs/held_out_test_reproduction/pix2pix --device cpu --batch-size 8 --cpu-threads 4
```

For U-Net, use `annotations_unet.json`; the three pix2pix runs use `annotations.json`. The evaluator checks frozen checkpoint hashes and preprocessing identity before inference. It evaluates raw outputs without clipping or independent rescaling.

## Archived orchestration

The `reproduce_*.py` files preserve the scripts actually used for preparation, inference, aggregation, independent checks and figures. They contain this workstation's paths and work-directory layout, so they are audit records rather than portable command-line programs. `prepare` writes the pre-test selection record: do not rerun it over the original report. Prefer the shared repository CLIs above for a separate reproduction run.

`verification.json` records matched cohorts/protocols and independent NumPy checks. `displayed_slice_metrics.csv` contains the values printed below the matched example images. These describe individual displayed slices, whereas `combined_patient_metrics.csv` pools every retained slice/timepoint within each patient.
