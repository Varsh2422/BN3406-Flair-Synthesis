# Pix2pix loss-variant validation

Completed validation of both supplied best checkpoints on 169 patients, 184 cases and 5,520 retained slices per model. No test evaluation or training.

## Main findings

- U-Net has the best full-image and brain averages among all four checkpoints.
- Main pix2pix (L1 weight 100) has the lowest mean whole-tumour and ED MAE among all four models.
- Adding SSIM loss raises foreground-window SSIM from 0.571677 to 0.598076, improving it for 160/169 patients relative to main pix2pix. It lowers full-image SSIM from 0.363060 to 0.268337, with no patient improving that score. The full-image/foreground distinction matters.
- Both loss variants worsen mean MAE in full-image, brain, WT and ED regions versus main pix2pix. Lambda10 also lowers mean foreground SSIM.
- The SSIM variant still has slightly lower mean WT/ED MAE than U-Net, so U-Net does not win every regional mean. Check paired counts before claiming consistency.

## Patient mean ± sample SD

| Metric | U-Net | Pix2pix λ100 | Pix2pix + SSIM | Pix2pix λ10 |
|---|---:|---:|---:|---:|
| mae_full | 0.044210 ± 0.008365 | 0.052280 ± 0.008226 | 0.069141 ± 0.008382 | 0.059244 ± 0.008881 |
| psnr_full | 22.658362 ± 1.633358 | 21.229826 ± 1.207423 | 20.188767 ± 1.008517 | 20.829676 ± 1.257111 |
| ssim_full | 0.497223 ± 0.039773 | 0.363060 ± 0.035983 | 0.268337 ± 0.039340 | 0.298037 ± 0.038671 |
| mae_brain | 0.094004 ± 0.028925 | 0.098843 ± 0.027118 | 0.101065 ± 0.027429 | 0.101920 ± 0.027802 |
| psnr_brain | 18.709749 ± 2.110473 | 18.141096 ± 1.849865 | 17.958574 ± 1.827029 | 17.840059 ± 1.866145 |
| ssim_brain_windows | 0.624386 ± 0.087100 | 0.571677 ± 0.082912 | 0.598076 ± 0.081443 | 0.546081 ± 0.082164 |
| mae_whole_tumour | 0.111388 ± 0.048810 | 0.106083 ± 0.037399 | 0.110027 ± 0.040867 | 0.113613 ± 0.040128 |
| mae_ed | 0.111087 ± 0.052826 | 0.105363 ± 0.040893 | 0.109005 ± 0.046786 | 0.113559 ± 0.044191 |

## Interpretation

The SSIM-loss variant improves complete-brain-window SSIM over main pix2pix, but the full-image SSIM must be assessed separately. Full-image and foreground scores use different pixel/window populations and boundary rules. The SSIM training term uses brain-mask windows; it does not directly optimise full-image SSIM.

Regional MAE compares intensity errors within reference masks. It does not measure segmentation accuracy. Differences between cohort means do not imply consistent benefit in every patient; paired summaries report improvement counts. No significance or clinical-equivalence claim is made.

## Reproduction and experimental scope

Both supplied foreground handoffs passed an absolute mean tolerance of 1e-5. Full checkpoints, source, manifest and annotation identities are recorded in the individual reports and preflight. Independent fresh inference and direct NumPy aggregation passed for one full 30-slice patient per variant. Maximum MAE discrepancy was below 9e-12 and PSNR below 5e-10. See the copied independent_patient_check files.

The main pix2pix log selects epoch 20 within its first 20 epochs. Variants trained for 20 epochs, while main trained for 30. See training_comparison_contract.json for actual configuration and source differences. These are single-seed experiments, so loss effects are not established across repeated runs.

All models share patient/case/slice coverage. The main/U-Net rows were reused without repeat inference. Previous verified annotation-equivalence evidence reconciles baseline manifest serialisation.

## Timing

Model-only timings and training epoch sums are retained. The λ10 run paused for roughly 3,450 seconds, so its raw elapsed or model time may be contaminated. Do not use these sessions for model-speed ranking.

## Artifacts

Combined patient/summary CSVs contain all four models. Paired CSVs compare each model with U-Net and with main pix2pix. Individual reports retain every metric, patient row, handoff check and own-ranked qualitative example. Figures here use the same baseline-selected patients/slices across models.

## Observed qualitative findings

All four methods reproduce broad brain/tumour appearance in the selected examples, with local intensity and texture discrepancies. U-Net is visibly smoother. The SSIM variant has a visible grid-like pattern in the background of the selected full-slice examples, while its foreground reconstruction can look similar to main pix2pix. This observation is limited to these illustrations and does not establish the cause of the full-cohort metric difference. Large residual intensity errors remain in the baseline-ranked poor example for every model. Cyan contours are reference masks, not predicted segmentations.

## Reproduction

The original downloaded manifests are byte-identical to main pix2pix. Each individual report contains its model_spec.json and run_metadata.json. Invoke the shared evaluator with that model spec and original manifest, `--data-root C:/Users/yeobe/Downloads/prepared_30`, `--annotations outputs/annotations_pix2pix_val_20261110/annotations.json`, `--split val --device cpu --batch-size 8 --cpu-threads 4` and a new output directory. Existing completed inference should not be rerun by default. No shared evaluator/model code changed for these evaluations.
