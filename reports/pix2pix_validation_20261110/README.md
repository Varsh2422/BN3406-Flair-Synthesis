# Pix2pix validation and matched U-Net comparison

Validation only: 169 patients, 184 cases, 5,520 retained 192 × 192 slices. No test inference or training.

U-Net epoch 30 versus pix2pix best epoch 20. Both use T1n/T1c/T2w. Pix2pix has a sigmoid output and used mixed-precision training. These are differences in the complete training setups, not an isolated adversarial-loss ablation.

## Main findings

U-Net has lower full-image and brain MAE and higher full-image and brain PSNR/SSIM. Pix2pix has slightly lower **mean whole-tumour and ED MAE**, but improves these regions in only 85/169 and 81/169 patients respectively. This is mixed performance, not an across-the-board win for either model. No statistical significance or clinical equivalence is claimed.

The teammate's foreground handoff was reproduced within 0.00001 for all three metrics. Full-image and foreground values use different evaluation regions and must not be compared as interchangeable scores. SSIM foreground uses complete brain windows, not an arbitrary flattened mask.

In the matched examples, pix2pix adds apparent fine texture relative to the smoother U-Net output, but some texture and intensity differences remain inconsistent with the reference. Both retain errors in the baseline-ranked poor example. Cyan contours are reference annotations, not predicted segmentations.

An independent fresh inference on one patient's 30 slices reproduced exported MAE and PSNR using direct NumPy calculations (maximum MAE difference below 3e-12; PSNR below 9e-10). See `independent_patient_check.json`.

## Patient mean ± sample SD

| Metric | U-Net | Pix2pix |
|---|---:|---:|
| mae_full | 0.044210 ± 0.008365 | 0.052280 ± 0.008226 |
| mse_full | 0.005838 ± 0.002415 | 0.007843 ± 0.002373 |
| psnr_full | 22.658362 ± 1.633358 | 21.229826 ± 1.207423 |
| ssim_full | 0.497223 ± 0.039773 | 0.363060 ± 0.035983 |
| mae_brain | 0.094004 ± 0.028925 | 0.098843 ± 0.027118 |
| mse_brain | 0.015254 ± 0.008455 | 0.016856 ± 0.007897 |
| psnr_brain | 18.709749 ± 2.110473 | 18.141096 ± 1.849865 |
| ssim_brain_windows | 0.624386 ± 0.087100 | 0.571677 ± 0.082912 |
| mae_whole_tumour | 0.111388 ± 0.048810 | 0.106083 ± 0.037399 |
| mae_ed | 0.111087 ± 0.052826 | 0.105363 ± 0.040893 |
| out_of_range_fraction | 0.001152 ± 0.001383 | 0.000000 ± 0.000000 |

## Paired interpretation

Differences are pix2pix minus U-Net. Negative MAE/MSE or positive PSNR/SSIM indicates improvement. Patients receive equal weight; no slice-level independence assumption.

| Metric | Mean difference | Patients improved |
|---|---:|---:|
| mae_full | 0.008070 | 4 / 169 |
| mse_full | 0.002005 | 7 / 169 |
| psnr_full | -1.428536 | 7 / 169 |
| ssim_full | -0.134163 | 0 / 169 |
| mae_brain | 0.004839 | 50 / 169 |
| mse_brain | 0.001602 | 47 / 169 |
| psnr_brain | -0.568654 | 47 / 169 |
| ssim_brain_windows | -0.052709 | 3 / 169 |
| mae_whole_tumour | -0.005306 | 85 / 169 |
| mae_ed | -0.005724 | 81 / 169 |
| out_of_range_fraction | -0.001152 | 168 / 169 |

## Verification and limitations

The manifests have different byte hashes but exactly identical parsed contents. Raw source checks regenerated every mask. The baseline sidecar fingerprint was recovered exactly after substituting its manifest hash, so all segmentation-array hashes also agree.

The existing U-Net patient results were reused. Matching case/slice metadata, metric protocol and all eligible pixel/window counts were verified before paired comparison.

See handoff_reproduction.json for CPU/float32 reproduction of the pix2pix foreground handoff. See source_alignment_summary.json and preflight.json for provenance.

Timing is model-only after three warm-up batches on CPU/float32/batch 8/four threads. The baseline timing came from an earlier session with concurrent workloads; this is not a controlled model-speed benchmark. Training times are sums of logged epochs, not total session time.

Qualitative patients and slices were selected using the U-Net baseline ranking and largest annotated tumour slice. They are illustrative, not representative of all patients. No clinical equivalence is established.

Commands:
```powershell
.venv/Scripts/python.exe scripts/prepare_evaluation_annotations.py --manifest C:/Users/yeobe/Downloads/pix2pix_runs/p2p_main_gpu/manifest.json --data-root C:/Users/yeobe/Downloads/prepared_30 --raw-root C:/Users/yeobe/Downloads/BraTS2023/BraTS2023 --output outputs/annotations_pix2pix_val_20261110
.venv/Scripts/python.exe evaluate.py --model-spec reports/pix2pix_validation_20261110/model_spec.json --manifest C:/Users/yeobe/Downloads/pix2pix_runs/p2p_main_gpu/manifest.json --data-root C:/Users/yeobe/Downloads/prepared_30 --annotations outputs/annotations_pix2pix_val_20261110/annotations.json --output outputs/pix2pix_validation_reproduction --device cpu --batch-size 8 --cpu-threads 4
```