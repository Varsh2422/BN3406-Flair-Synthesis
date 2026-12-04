## Supplementary Pix2pix archives

The following ZIP archives are hosted on Google Drive.

| Archive | Download |
|---|---|
| Pix2pix — SSIM | [Download ZIP](https://drive.google.com/file/d/1bWMvrAYdAdO1F2eHWwg0bIK2NwH8Nqsv/view?usp=drive_link) |
| Pix2pix — lam10 | [Download ZIP](https://drive.google.com/file/d/13RXehtAKFHY2hJy23CkmOHcDuPXUIjte/view?usp=drive_link) |
| Pix2pix runs | [Download ZIP](https://drive.google.com/file/d/1IlfTFiMosVThsNhQawbmsYayZb7sbPtN/view?usp=drive_link) |

## Supplementary U-Net files

| Resource | Link |
|---|---|
| U-Net baseline folder | [Open folder](https://drive.google.com/drive/folders/1GFH6bMeIkmf1cVPTaoLDU2MbZLxBG4F4?usp=drive_link) |
| Timestamped U-Net baseline folder | [Open folder](https://drive.google.com/drive/folders/1EouWzyyas-qlhOoS8P5qhbQB8BKOaIj7?usp=drive_link) |
| U-Net bundle (.tar.gz) | [Download archive](https://drive.google.com/file/d/1lCTXoab1cyOPWwH_TOJfSN7ySzflFu9l/view?usp=drive_link) |
| U-Net training code (.zip) | [Download archive](https://drive.google.com/file/d/16FSvMYVt8P60Av2yQZ4vPRPusQscGdhm/view?usp=drive_link) |

Open a link and select Download in Google Drive to obtain the ZIP archive.

## Prepared dataset

The prepared dataset is available on Google Drive:

[Open prepared_30 dataset](https://drive.google.com/drive/folders/1O8iOtBE_nh5aoM6GtDGp4P8T0T8b8TBU?usp=drive_link)

The folder contains:

- `train/` — training split
- `val/` — validation split
- `test/` — test split
- `manifest.json` — dataset manifest

Download the dataset from Google Drive and preserve its folder structure.
Update the data path in the relevant training script or configuration
to point to the downloaded folder.

# BN3406-Flair-Synthesis
T2-FLAIR synthesis from T1n, T1c and T2w using U-Net and pix2pix

This BN3406 group project investigates synthesising a missing T2-FLAIR MRI sequence from three available sequences in the provided BraTS 2023 adult glioma dataset.

Inputs: native T1-weighted (T1n), contrast-enhanced T1-weighted (T1c), and T2-weighted (T2w) MRI.
Target: the corresponding reference T2-FLAIR image (T2f).

The task is supervised image-to-image regression: three aligned input images are used to predict one continuous-valued output image. The study will compare reconstruction quality, preservation of annotated abnormal regions, and computational cost.

**Planned experiments**
A: Baseline	2D U-Net with L1 reconstruction loss:
   How well does a standard reconstruction model synthesise FLAIR?
B: Adversarial comparison	The same U-Net generator trained with conditional PatchGAN and L1 losses	
   Does adversarial training improve reconstruction quality and visual appearance?
C: Extension:	Pix2pix with an additional SSIM loss term	
   Does structural supervision improve agreement with reference FLAIR?

Quantitative results and verified run commands will be added as implementation and experiments are completed.

| Location | Purpose |
| --- | --- |
| `configs/` | Shared model and experiment settings |
| `docs/` | Design decisions, meeting notes, and implementation instructions |
| `notebooks/` | Colab notebooks for inspection, training, and demonstrations |
| `results/figures/` | Selected learning curves and reconstruction figures |
| `results/metrics/` | Small CSV files containing evaluation results |
| `splits/` | Fixed patient-grouped training, validation, and test lists |
| `src/` | Reusable loading, training, inference, and evaluation code |
| `src/models/` | Model architectures, including the shared U-Net generator |
| `.gitignore` | Rules excluding data, checkpoints, temporary files, and credentials |
| `requirements.txt` | Python dependencies, with versions recorded after environment verification |

**Dataset and preparation**
Use the BraTS dataset supplied through the course. Dataset files are not distributed in this repository.

Each complete synthesis case requires the corresponding t1n, t1c, t2w, and t2f volumes. Where supplied, seg masks can define annotated regions for evaluation; they are not synthesis inputs.

The data preparation workflow should:
1. Audit available cases, modalities, image dimensions, orientations, and mask label values.
2. Split by patient before extracting slices. Keep repeat timepoints from the same patient in the same split.
3. Save a single shared split manifest for all model comparisons.
4. Apply a consistent intensity-normalisation and spatial-preprocessing procedure.
5. Apply paired spatial augmentation identically to all inputs and the reference target, on training data only.
6. Verify that cropping and slice filtering preserve the brain and annotated abnormal regions.
Record the actual number of patients, cases, and retained slices after the audit. Do not treat case folders or slices as independent patients.

**Baseline U-Net**
The initial baseline is a 2D U-Net with three input channels, one output channel, and L1 reconstruction loss. Adam is the proposed starting optimiser. Exact hyperparameters and normalisation settings must be saved with each run.

**Planned baseline deliverables:**
| File | Responsibility |
| --- | --- |
| `src/models/unet.py` | Reusable U-Net architecture |
| `src/train_unet.py` | Training, validation, logging, and checkpoint management |
| `src/predict.py` | Checkpoint loading and prediction generation |
| `configs/unet_baseline.yaml` | Reproducible baseline settings |
| `notebooks/unet_baseline.ipynb` | Colab entry point and demonstration |
| `docs/unet_baseline.md` | Design rationale, run instructions, and observations |

Training and reproducibility
- Use the same patient split and preprocessing across experiments.
- Keep training budgets comparable and document differences in runtime and model size.
- Set random seeds and record software versions.
- Log training loss, validation loss, and the agreed validation metrics.
- Select checkpoints using a predefined validation criterion, such as validation SSIM; reserve the test set for final evaluation.
- Save both the best checkpoint and a latest checkpoint for resuming interrupted training.
- A resumable checkpoint should contain model state, optimiser state, epoch, best validation score, configuration, and scheduler or mixed-precision state when used.
For each run, record its run ID, code commit ID, configuration, seed, split version, selected epoch, training time, and checkpoint location.
Evaluation
Report MAE, PSNR, and SSIM using a documented, consistent intensity range and evaluation region. Do not independently rescale each prediction before scoring.

Evaluation should include:
- Brain-foreground reconstruction quality, so empty background does not dominate the interpretation.
- Errors within annotated abnormal regions, such as ED, where masks are available.
- Patient-level summaries, with the aggregation of multiple slices and timepoints documented.
- Reference-versus-prediction comparisons and error maps using consistent display settings.
- Representative successful, typical, and failed cases.
- Training and inference costs on documented hardware.
Regional metrics must have an explicit definition. Whole-image similarity alone does not establish preservation of every abnormality or improved downstream segmentation.

| Workstream | Main ownership |
| --- | --- |
| Data and reproducibility | Data audit, loading, preprocessing, and patient-grouped splits |
| Baseline U-Net | Generator architecture, baseline training, validation, checkpointing, and inference |
| Conditional GAN | Conditional discriminator and adversarial training |
| Experiment design and extension | Shared configurations, controlled comparisons, and optional SSIM-loss experiment |
| Evaluation and analysis | Common metric implementation, regional analysis, figures, and interpretation |

GitHub workflow
- Keep main as the shared, reviewed project version.
- Use task branches, such as feature/unet-baseline, for development.
- Make small commits describing the actual change.
- Open a pull request that explains what changed and how it was checked.
- Review changes before merging and update local copies afterward.
- Avoid simultaneous edits to the same notebook; place reusable functions in Python modules.
- Keep credentials, data archives, model weights, and bulk predictions out of commits.
