# U-Net validation results ? 7 November 2026

Completed evaluation of the frozen epoch-30 U-Net on **169 patients, 184 cases/timepoints and 5,520 retained slices**. These are validation findings, not held-out test findings. No pix2pix or ablation comparison has run.

## Patient-level results

Errors/window counts are pooled across each patient's retained slices/timepoints, then patients receive equal weight. SD is sample standard deviation. All 169 patients have eligible brain, whole-tumour and ED regions; all retained slices have verified annotations.

| Metric | Mean | Sample SD | Eligible patients |
|---|---:|---:|---:|
| mae_full | 0.044210 | 0.008365 | 169 |
| mse_full | 0.005838 | 0.002415 | 169 |
| psnr_full | 22.658362 | 1.633358 | 169 |
| ssim_full | 0.497223 | 0.039773 | 169 |
| mae_brain | 0.094004 | 0.028925 | 169 |
| mse_brain | 0.015254 | 0.008455 | 169 |
| psnr_brain | 18.709749 | 2.110473 | 169 |
| ssim_brain_windows | 0.624386 | 0.087100 | 169 |
| mae_whole_tumour | 0.111388 | 0.048810 | 169 |
| mae_ed | 0.111087 | 0.052826 | 169 |
| out_of_range_fraction | 0.001152 | 0.001383 | 169 |

Full-image metrics include background. Brain metrics exclude it. Full-image SSIM uses replicated edge padding; supplementary foreground SSIM uses only complete brain windows. Their values describe different evaluation domains. Predictions are raw, without clipping or rescaling; intensity range is 1 and PSNR has a 120 dB cap.

## Reproduction and source verification

The original checkpoint and manifest hashes match the training handoff. Recomputed foreground metric means differ from the recorded epoch-30 validation results by less than 1e-5, with a largest difference of 1.66e-6 in SSIM. See [baseline_reproduction.json](baseline_reproduction.json). The evaluation used CPU float32 while training validation used a Tesla T4.

All 184 validation cases were checked against their raw MRI source volumes. The maximum difference between reconstructed and supplied prepared images was 1.7641e-7. All brain masks matched the union of nonzero input-modality voxels exactly. Modality and segmentation shapes/affines agreed; identical centre crops and ordered slice indices were applied without resampling. Geometry and source-check summaries are supplied alongside the results.

The local masks contain only labels 0,1,2,3, matching the [official BraTS-GLI 2023 organizer clarification](https://www.synapse.org/Synapse%3Asyn51156910/discussion/threadId%3D10189): whole tumour is 1/2/3 and ED is 2. This was verified rather than assuming the older label-4 convention from the synthesis paper.

## Qualitative observations

Patients were selected by minimum, middle-ranked and maximum baseline brain MAE, with patient ID breaking ties. Whole-image examples use the middle evaluated slice. Tumour examples use the largest annotated whole-tumour slice across each selected patient's evaluated cases, with an eight-pixel-margin close-up. Fixed display limits are [0,1] for images and absolute-error maps. The cyan outline is the reference whole-tumour annotation, not a predicted segmentation.

- [Good example](good_tumour.png): BraTS-GLI-01337, z=68. The bright annotated region is reproduced in broad location and extent, but the prediction has smoother internal detail. Boundary differences and residual background signal remain visible.
- [Typical example](typical_tumour.png): BraTS-GLI-00338, z=61. The broad bright region is present, with loss of finer reference texture and local intensity differences in the close-up.
- [Poor example](poor_tumour.png): BraTS-GLI-00999, z=92. Large regions of the predicted brain appear darker than the reference, with widespread errors; the tumour interior is smoother. This patient was selected by whole-brain MAE, not by tumour MAE.

These observations describe the selected figures only. They do not establish clinical equivalence or downstream segmentation performance. The mean brain MAE exceeds the mean full-image MAE, showing why background-inclusive averages alone are insufficient. Regional MAE is approximately 0.111 for both whole tumour and ED, so global reconstruction scores should not stand in for tumour-region fidelity.

## Timing

The full pass measured 906.77 seconds of model-only CPU inference: 0.16427 seconds/slice and 5.36550 seconds/patient averaged across the cohort, batch size 8, four threads, float32, after three warm-up batches. Input loading/transfers, metrics, exports and figures are outside the model timer. Source verification and tests ran concurrently during portions of this pass: this is an observed runtime, not an isolated benchmark or a cross-model speed comparison.

Training logs contain 24,320.54 summed epoch seconds over 30 epochs (about 6.76 hours) on a Tesla T4, batch size 8. Total session duration is unknown. The ROI supplement required a separate prediction pass over 2,703 tumour-containing slices; its additional runtime is recorded separately in region_metadata.json and is not added to the full-pass throughput figure.

## Files and reproducibility

- [patient_metrics.csv](patient_metrics.csv): one row per patient/model, region counts and annotation status.
- [summary_metrics.csv](summary_metrics.csv): patient mean, sample SD and eligible counts.
- [prediction_index.csv](prediction_index.csv) and [geometry_index.json](geometry_index.json): original slice identities and geometry. Bulk predictions were not saved.
- [run_metadata.json](run_metadata.json), [region_metadata.json](region_metadata.json), [source_alignment_summary.json](source_alignment_summary.json): checkpoint/manifest/source identities and protocol provenance.
- [timing.csv](timing.csv), [training_timing.json](training_timing.json), [timing_limitations.json](timing_limitations.json): timing with its limits.
- [verification.json](verification.json): software and real-data checks.
- [Evaluation protocol and commands](../../docs/EVALUATION_PROTOCOL.md).

Detailed local audits and extracted masks remain under ignored outputs/validation_full_20261107 and outputs/annotations_val_20261107. Prepared MRI data and weights stay outside the repository. A CSV export casting issue was corrected by restoring all non-ROI columns exactly from the original complete baseline run; ROI calculations were unchanged, and provenance records the correction.

## Remaining work

The evaluation covers 192x192 crops and 30 sampled slices per case, not full volumes. These validation patients were used for checkpoint selection, so scores are not an unbiased final-test estimate. No final test inference has run. Pix2pix/ablation checkpoints and their verified loading/preprocessing contracts are still needed for matched model comparisons; paired_comparisons.csv is intentionally header-only. Final test comparisons require explicit frozen-checkpoint confirmation. No claim about model superiority, statistical significance, clinical utility or downstream segmentation is made.
