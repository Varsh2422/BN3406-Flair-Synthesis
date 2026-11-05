# Data handoff: Toon Siang → model and evaluation owners

Agree on this interface before Saturday, 31 October 2026. This is an optional
adapter format, not a new requirement from the module. If an existing Dataset
is already being built, adapt its output to the dictionary below rather than
doing the preprocessing twice.

## One slice returned by Dataset.__getitem__

| Key | Type and shape | Meaning |
|---|---|---|
| x | float32, (3,H,W) | Channels are T1n, T1c, T2w, in exactly that order |
| y | float32, (1,H,W) | Real FLAIR target, used for loss/evaluation only |
| brain_mask | binary float32, (1,H,W) | Derived from available input anatomy; not tumour segmentation |
| seg | int64, (1,H,W) | Optional labels for evaluation; adapter returns -1 if absent |
| patient_id | string | Stable subject ID shared across all repeat timepoints |
| case_id | string | Unique acquisition/timepoint ID |
| slice_index | int | Index in the preprocessed stack |
| original_z | int | Index in the original aligned volume |

DataLoader makes x=(B,3,H,W), y=(B,1,H,W). All retained slices in a batch need
the same H,W. Only x is passed to UNet2D. The target, brain mask, and segmentation
are never concatenated to the model input. The brain mask weights training loss
and defines the evaluation region; it must not depend on the missing target.

## Minimum scientific checks

1. Build a subject-level 70/15/15 split, or another documented ratio. Group all
   repeated timepoints before splitting. Case `BraTS-GLI-00052-000` and case
   `BraTS-GLI-00052-001` should share the stable subject ID if the supplied
   metadata confirms that naming convention. Do not split slices independently.
2. Commit a single split manifest and its seed. All experiments use exactly the
   same patient sets. The code checks overlap in the supplied patient_id values;
   it cannot discover incorrectly assigned patient identities automatically.
3. Check file completeness, equal shapes, affines/orientation, and representative
   overlays. Registration is expected from BraTS preprocessing but should still
   be checked. Do not perform independent random crops or flips on modalities.
4. Construct a brain mask from the aligned, skull-stripped available inputs
   BEFORE normalization. A documented union of nonzero input masks is one option.
   Do not define it as FLAIR>0: suppressed fluid and clipped tissue can be zero.
5. Suggested intensity convention: per volume and modality, use nonzero brain
   voxels to estimate 0.5th/99.5th percentiles, clip, scale to [0,1], then explicitly
   set outside-brain voxels to zero. Reject or investigate degenerate intensity
   ranges. Save percentiles and preprocessing version. Apply the same specified
   rule to the real target for supervised training and retrospective evaluation.
   Never fit a prediction-to-target intensity correction during evaluation.
6. Prefer preserving anatomy. Use 192x192 only after verifying that the chosen
   crop contains the needed brain/tumour region. Otherwise retain 240x240 or use
   a documented pad/crop strategy. The U-Net is not hardcoded to 192. Avoid
   resizing away small lesions purely to save time.
7. Retain slices based on an input-derived brain-coverage rule. Document the
   threshold and original slice indices; do not select only slices that look
   easy. Save excluded-case reasons and train/val/test case and slice counts.
8. Confirm actual segmentation label meanings from the supplied dataset. Do not
   assume an integer code for ED from another BraTS release.
9. Keep spatial metadata (original shape, affine, orientation, crop coordinates,
   retained z indices) if whole-volume reconstruction/downstream segmentation is
   planned. The included inference code exports normalized slice stacks, not
   original-space NIfTI images.

## Included .npy adapter

Save separate case-level arrays:

```python
# x: (S,3,H,W), y/mask: (S,1,H,W)
np.save("case_x.npy", x.astype(np.float32))
np.save("case_y.npy", y.astype(np.float32))
np.save("case_brain_mask.npy", brain_mask.astype(np.uint8))
# Optional; verify actual label mapping first.
np.save("case_seg.npy", seg.astype(np.int16))
```

The reader memory-maps these arrays and copies only requested slices. Float16
stored x/y arrays are accepted and converted to float32 per slice; assess whether
this storage precision is acceptable before freezing preprocessing. Uncompressed
arrays trade disk space for faster access. Do not duplicate the entire dataset
blindly on a small Colab disk. Copy the selected data to local runtime disk for
training where practical; repeated small reads from mounted Drive can be slow.
For a different storage format, keep the batch contract and write a Dataset
adapter with Toon Siang.

Manifest paths are relative to the manifest file, so a whole data directory can
move between computers without changing its hash. A minimum example is below;
there must be nonempty train, val, and test lists with different patients.

```json
{
  "version": 1,
  "data_kind": "brats",
  "modality_order": ["t1n", "t1c", "t2w"],
  "intensity_range": [0, 1],
  "preprocessing": "Describe percentile clipping, normalization, orientation, crop, slice rule and seed here",
  "splits": {
    "train": [{"patient_id": "SUBJECT_A", "case_id": "SUBJECT_A_000",
      "num_slices": 100, "original_z": ["REPLACE WITH 100 INTEGER Z INDICES"],
      "x": "SUBJECT_A_000_x.npy", "y": "SUBJECT_A_000_y.npy",
      "brain_mask": "SUBJECT_A_000_brain_mask.npy"}],
    "val": [{"patient_id": "SUBJECT_B", "case_id": "SUBJECT_B_000",
      "num_slices": 100, "original_z": ["REPLACE WITH 100 INTEGER Z INDICES"],
      "x": "SUBJECT_B_000_x.npy", "y": "SUBJECT_B_000_y.npy",
      "brain_mask": "SUBJECT_B_000_brain_mask.npy"}],
    "test": [{"patient_id": "SUBJECT_C", "case_id": "SUBJECT_C_000",
      "num_slices": 100, "original_z": ["REPLACE WITH 100 INTEGER Z INDICES"],
      "x": "SUBJECT_C_000_x.npy", "y": "SUBJECT_C_000_y.npy",
      "brain_mask": "SUBJECT_C_000_brain_mask.npy"}]
  }
}
```

This is a schema illustration, not a runnable manifest. Generate a runnable
example with `python scripts/make_fixture.py --output data/software_fixture`.
That example contains fake data and must never be reported as MRI results.

## Evaluation convention to freeze together

- Predictions are evaluated RAW, with no prediction-specific min-max scaling
  or automatic clipping. Target convention is [0,1]; metric data_range is 1.
- MAE and MSE use brain-mask pixels. PSNR is -10 log10(patient MSE), with a
  numerical MSE floor of 1e-12 (maximum 120 dB for an exact match).
- SSIM uses an 11x11 Gaussian window, sigma=1.5, K1=.01, K2=.03, population
  moments. Only complete windows inside the brain mask are averaged. This is
  explicitly foreground-window SSIM, not a full-image challenge leaderboard
  score. A patient without any eligible windows raises an error.
- Aggregate squared/absolute errors and SSIM windows within each patient across
  retained slices/timepoints, then report equally weighted patient mean and
  sample standard deviation. Patient count is the statistical sample size.
- Baseline checkpoint selection maximizes patient-mean validation SSIM. Test
  patients do not decide architectures, loss weights, stopping, or checkpoints.
- Bernadette should add tumour/ED ROI MAE or MSE after verifying label IDs. Small
  ROIs may have no complete SSIM windows: do not silently substitute whole-image
  SSIM. Report eligible counts and missing values explicitly.
- If confidence intervals are added, resample patients, not individual slices.
  Model comparisons should use paired patient results on the same test subjects.

The supplied metric module implements foreground metrics; it does not implement
LPIPS, ROI statistics, or segmentation Dice. Those are assigned extensions.
