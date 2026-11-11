# Frozen four-model held-out test evaluation

Held-out test cohort: 171 patients, 189 cases, 5,670 retained axial slices per model, with 192 x 192 crops. This is sampled/cropped evaluation, not full-volume assessment.

## Frozen comparison

Before any test inference, U-Net epoch30 was fixed as baseline, main pix2pix lambda100 epoch20 as headline alternative, and SSIM epoch10/lambda10 epoch20 as ablations. The selection came from validation results. See frozen_selection.json. Test outcomes do not change that selection.

## Patient mean and sample standard deviation

| Metric | U-Net | Main pix2pix | + SSIM | lambda10 |
|---|---:|---:|---:|---:|
| mae_full | 0.044799 +/- 0.010350 (n=171) | 0.052837 +/- 0.009146 (n=171) | 0.068779 +/- 0.009094 (n=171) | 0.059532 +/- 0.010175 (n=171) |
| psnr_full | 22.516263 +/- 1.831347 (n=171) | 21.145329 +/- 1.268216 (n=171) | 20.177403 +/- 1.066540 (n=171) | 20.738342 +/- 1.378086 (n=171) |
| ssim_full | 0.497430 +/- 0.041952 (n=171) | 0.362717 +/- 0.037771 (n=171) | 0.270294 +/- 0.041450 (n=171) | 0.300344 +/- 0.039631 (n=171) |
| mae_brain | 0.094367 +/- 0.034222 (n=171) | 0.098794 +/- 0.030008 (n=171) | 0.099632 +/- 0.029624 (n=171) | 0.102385 +/- 0.031412 (n=171) |
| psnr_brain | 18.660230 +/- 2.343471 (n=171) | 18.135989 +/- 2.008040 (n=171) | 18.026524 +/- 1.934803 (n=171) | 17.786413 +/- 2.022953 (n=171) |
| ssim_brain_windows | 0.615940 +/- 0.094398 (n=171) | 0.567972 +/- 0.091583 (n=171) | 0.593674 +/- 0.090027 (n=171) | 0.539487 +/- 0.091470 (n=171) |
| mae_whole_tumour | 0.121156 +/- 0.052290 (n=171) | 0.118566 +/- 0.046514 (n=171) | 0.118055 +/- 0.048593 (n=171) | 0.123148 +/- 0.045728 (n=171) |
| mae_ed | 0.119099 +/- 0.053452 (n=171) | 0.115723 +/- 0.049487 (n=171) | 0.115341 +/- 0.051553 (n=171) | 0.121287 +/- 0.047312 (n=171) |

Lower MAE and higher PSNR/SSIM indicate closer reference reconstruction. Foreground SSIM uses only complete brain windows; full-image SSIM uses replicated edges. Their absolute values are not interchangeable.

## Method

The unchanged shared evaluate.py measured raw predictions without clipping or independent rescaling. Errors and eligible pixel/window counts were pooled within each patient across retained slices and timepoints, then patients received equal weight. Spread is sample SD. Missing/absent regions remain unavailable rather than zero.

The original checkpoint manifests have equal parsed contents but distinct U-Net/pix2pix byte hashes. Each checkpoint retained its original manifest. Annotation sidecars reference identical raw-source-verified test masks and differ only in manifest identity. All source modalities, target and segmentation affines/shapes, intensity normalisation and input-derived brain masks were verified before inference. WT labels1/2/3; ED label2.

## How to use these results

The prespecified headline comparison is U-Net vs main pix2pix. The two loss variants test whether the validation trade-offs extend to unseen patients. Report all planned comparisons, including unfavourable outcomes. Do not tune losses, thresholds, preprocessing or checkpoint choice using these test results.

Paired summaries compare the same patients and include mean differences and fractions improved. Mean +/- SD alone does not establish consistency, statistical significance or clinical equivalence. The validation_test_descriptive_comparison.csv compares different cohorts and is not a paired test.

## Timing and figures

Timing excludes data loading, metrics and saving, and follows three warmup batches. Timings are serial CPU float32 passes, batch8/fourthreads, without repeated benchmarking. Any possible interruption is flagged in timing_comparison.csv.

Figures use low/middle/high U-Net patient brain-MAE ranks. This is a prespecified illustrative selection rule, not a ranking of each other model or disease severity. Each patient uses the retained slice with the largest reference tumour area and identical crops/ranges across methods. Cyan denotes reference whole tumour. Per-image MAE refers to the displayed slice, while headline tables pool the full retained patient data.

## Artifacts

Each model folder contains patient metrics, mean/SD summary, prediction identities, timing, original checkpoint/manifest/source hashes and its own-ranked examples. The combined report adds paired comparisons, validation/test descriptive differences and matched qualitative images. All four independent patient checks and the combined figure review passed; see verification.json and status.json.

## Matched patient consistency

Main pix2pix is compared with U-Net below. Differences are main minus U-Net; a negative MAE difference or positive PSNR/SSIM difference favours main pix2pix. Improved counts use strict improvement, so ties are not counted as improvements.

| Metric | Mean paired difference | Patients improved with main pix2pix |
|---|---:|---:|
| mae_full | +0.008038 | 4/171 (2.3%) |
| psnr_full | -1.370935 | 7/171 (4.1%) |
| ssim_full | -0.134713 | 0/171 (0.0%) |
| mae_brain | +0.004427 | 44/171 (25.7%) |
| psnr_brain | -0.524241 | 39/171 (22.8%) |
| ssim_brain_windows | -0.047969 | 5/171 (2.9%) |
| mae_whole_tumour | -0.002590 | 86/171 (50.3%) |
| mae_ed | -0.003376 | 85/171 (49.7%) |

## Observed mean rankings

These describe this frozen test cohort, not a new model-selection rule.
- mae_full: U-Net has the best patient mean (0.044799).
- psnr_full: U-Net has the best patient mean (22.516263).
- ssim_full: U-Net has the best patient mean (0.497430).
- mae_brain: U-Net has the best patient mean (0.094367).
- psnr_brain: U-Net has the best patient mean (18.660230).
- ssim_brain_windows: U-Net has the best patient mean (0.615940).
- mae_whole_tumour: Pix2pix + SSIM has the best patient mean (0.118055).
- mae_ed: Pix2pix + SSIM has the best patient mean (0.115341).

Timing exclusion: unet has an interrupted/outlying model-timed batch. Its raw timing is retained for audit but is unsuitable for throughput or model-speed comparisons. Image-quality metrics are not derived from timing and remain available.

This is one trained checkpoint per configuration and one seed, not repeated training trials. U-Net versus pix2pix also differs in output activation and training precision; the results do not isolate adversarial loss as the sole cause. Region MAE measures intensity reconstruction inside reference annotations; it is not a downstream segmentation or clinical outcome.

See [RUN_COMMANDS.md](RUN_COMMANDS.md) for shared CLI reproduction and external artifact requirements.

## Interpretation for the presentation

U-Net remains strongest on full-image and brain averages in the held-out test cohort. Main pix2pix has lower mean whole-tumour MAE (0.118566 vs 0.121156) and ED MAE (0.115723 vs 0.119099) than U-Net, but improves those errors in only 86/171 and 85/171 patients. The average gain is not a consistent benefit for each patient.

The SSIM-loss variant improves foreground-window SSIM over main pix2pix (0.593674 vs 0.567972), while its full-image SSIM is lower (0.270294 vs 0.362717). U-Net still leads foreground-window SSIM at 0.615940. Different SSIM evaluation regions must be labelled separately.

Unlike the validation ranking, the SSIM-loss variant has the lowest test mean WT/ED MAE (0.118055/0.115341). Its advantages over main pix2pix are small in absolute terms (about 0.000510/0.000382); they do not establish significance or clinical relevance. Main pix2pix remains the prespecified headline alternative. SSIM beats U-Net's WT/ED MAE in 81/171 and 84/171 patients respectively. Report this as an ablation finding without selecting a replacement headline using test scores. Lambda10 does not improve any of these eight mean reconstruction metrics over U-Net or main pix2pix.

The matched examples show that image appearance and regional scores can vary by patient. In the median-ranked U-Net example, the displayed tumour MAE is lower with main pix2pix and SSIM loss; in the low-error U-Net example, main pix2pix has higher displayed tumour MAE. Grid-like background patterns are visible in the SSIM-loss illustrations. These are observations from three baseline-ranked illustrations, not a cohort-wide artefact prevalence estimate or proof of a causal mechanism.

All 171 patients are eligible for every reported metric. Four fresh one-patient checks independently reproduced MAE/PSNR, and all model cohorts, slice indices, eligible counts, source identities and frozen checkpoint hashes matched. Evaluation covers 30 retained slices per case and a 192 x 192 crop, not full volumes. No downstream segmentation evaluation was performed here. No test-based training, tuning, checkpoint reselection, commit or push was performed.

## Figure links

- [Full-image comparison, patient means and sample SD](full_image_comparison.png)
- [Regional MAE, values labelled and lowest means bold](regional_mae_comparison.png)
- [Patient improvement percentages, main pix2pix vs U-Net](patient_improvement_comparison.png)
- [Low U-Net error matched example](good_four_model_comparison.png)
- [Median-ranked U-Net error matched example](typical_four_model_comparison.png)
- [High U-Net error matched example](poor_four_model_comparison.png)
