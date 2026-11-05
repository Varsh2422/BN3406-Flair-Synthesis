# BN3406 T2-FLAIR synthesis: build plan and team responsibilities

Prepared for a five-person team on Thursday, 29 October 2026. Assumptions:
data preprocessing and splits are ready on Saturday, 31 October; presentation
is Thursday, 12 November. The names and roles follow your supplied team table.
Dates are project targets, not estimates of GPU availability or guaranteed run times.

## 1. What should the team build?

**Core deliverable:** a reproducible 2D U-Net baseline, one pix2pix comparison,
and a shared evaluation pipeline with patient-level results and honest failure
analysis. Add one controlled ablation only after those are working. Do not
make a diffusion model a dependency for the presentation.

Your rubric explicitly accepts U-Net and prioritizes pipeline completeness,
analysis, and problem solving. A complicated model with missing evaluation
does not address those priorities. The baseline remains a valid final model
even if the GAN fails to improve. Your report is 70% of the project grade and
presentation 30%; with a 40% course project weighting, those correspond to
28% and 12% of the course grade. The report is group-assessed and presentation
individually assessed, so everyone needs to explain their decisions and evidence.

### Research question

Can three available aligned sequences, T1n/T1c/T2w, predict normalized FLAIR
while preserving the anatomy and tumour-related signal that matter for analysis?

FLAIR synthesis is a prediction from partially shared information, not a perfect
recovery of an acquired missing image. It should not be described as simply
subtracting CSF from T2 or as a clinically validated replacement. The BraSyn
challenge connects synthesis quality to downstream tumour segmentation; this
motivates evaluating pathology preservation as well as image appearance [3].

### Experiment hierarchy

| Priority | Experiment | Question | Owner |
|---|---|---|---|
| Required | A: three-input U-Net + foreground L1 | Does a stable regression baseline work? | Varrshane |
| Planned comparison | B: same U-Net generator + conditional PatchGAN + reconstruction loss | Does adversarial learning improve useful structure/texture, and at what fidelity cost? | Aakash |
| Optional, choose ONE | C1: U-Net + L1 + 0.2(1-SSIM) | Does explicit structure supervision improve foreground SSIM/ROI fidelity? | Sree, with Varrshane |
| Alternative optional | C2: T2-only, other channels zeroed, same U-Net/L1 | What is gained by adding T1n/T1c? | Sree |
| Stretch only | Frozen downstream segmentation comparison | Is synthesized FLAIR useful to a compatible segmentation model? | Toon Siang |

The optional configs are supplied for C1/C2. Do not run every possible model
just because a config exists. Freeze one by 5 November. If B is unstable, A+C1
or A+C2 plus a documented GAN failure analysis is a coherent alternative.

## 2. What Varrshane owns: baseline + infrastructure

The package contains the actual model and working training/inference code,
not just pseudocode. It does not contain medical preprocessing, a GAN trainer,
pretrained weights, or actual MRI results.

| File/component | Your responsibility | Why it matters |
|---|---|---|
| src/models/unet.py | 3→1 regression U-Net | Stable reference and reusable GAN generator |
| train.py / src/engine.py | Training, validation, Adam updates, early stopping | Reliable optimization and separation of train/val/test |
| configs/ | Record architecture, LR, batch size, seed, loss variant | Reproduce and compare runs |
| src/utils.py | CSV logs, best/latest checkpoints, resume, plots, source/environment capture | Prevent lost work and support the report |
| src/data.py | Synthetic tests + optional prepared-array adapter | Start now and expose a concrete handoff interface |
| src/metrics.py | Initial shared foreground MAE/MSE/PSNR/SSIM implementation | Avoid inconsistent checkpoint and evaluation definitions |
| infer.py | Frozen-checkpoint validation/test export | Give Bernadette consistent patient-level results/predictions |
| tests/ | Software invariants and integration checks | Catch wrong shapes, split leakage, broken resume, or metric errors |

Bernadette should own scientific review of the shared metric definitions and
any extensions. Providing starter metrics does not transfer her role to you.
Aakash should reuse shared utilities, not force the single-optimizer baseline
loop to run a two-optimizer GAN. You are not responsible for building every
team member's model or writing their analysis.

### Baseline design and motivations

| Choice | Motivation | Trade-off / limitation |
|---|---|---|
| 2D axial slices | Lower activation memory and fast iteration; permitted by brief | Adjacent-slice consistency is not explicitly modelled |
| Three channels in one encoder | Inputs are aligned views of the same anatomy; simple early fusion | Requires correct alignment and fixed channel order |
| Four encoder stages: 32/64/128/256; bottleneck 512 | Multi-scale context with manageable capacity | Width is a practical starting point, not an optimized result |
| U-Net skip concatenations | Transfer spatial detail to the decoder [1] | Can also pass unhelpful contrast; synthesis still needs learning |
| 3x3 padded convolutions + ReLU | Straightforward, same-size feature processing | This is an adapted U-Net, not an exact replication of the 2015 network |
| No batch/instance normalization in baseline | Avoid an additional dependence on batch statistics or feature-intensity normalization | A design hypothesis; normalization could help and can be studied later |
| One linear output channel | Intensity regression; no class probabilities or softmax | Predictions can leave [0,1]; log that fraction rather than silently fixing metrics |
| Foreground-masked L1 | Supervise actual brain pixels, rather than letting empty padding dominate | Background is not directly constrained; mask for display/export only with a declared policy |
| Adam, lr=1e-4, fixed LR | Simple, documented starting strategy | Not claimed optimal; only adjust using validation and record changes |
| Gradient clipping at norm 5 | Fail fast on non-finite gradients and limit large updates | Another fixed training setting to preserve across controlled comparisons |
| Best checkpoint by patient-mean foreground-window validation SSIM | Align checkpoint choice with structural fidelity and equal patient weighting | Other metrics can disagree; report the trade-off |
| Max 30 epochs, patience 6 initially | Set a starting compute budget and stopping rule | Reassess using the first real epoch; 30 is not a required or guaranteed sufficient duration |
| No augmentation/AMP initially | Keep the first correctness baseline easy to interpret | Add paired augmentation or mixed precision only after checks, consistently across comparisons |

The default model has **7,760,097 parameters**. The smoke config deliberately
uses narrower channels for a fast infrastructure check; never label its scores
as the final baseline. The full baseline is also executable on fake data.

Training loss is

`L_brain = sum(M * abs(prediction - target)) / sum(M)`

where M is an input-derived binary brain mask. The optional structure variant
adds `0.2 * (1 - SSIM_brain_windows)`. The value .2 is an initial hypothesis,
not a literature-derived optimum. The mask and target supervise training;
only the three available MRI images enter the U-Net at inference.

### What to do before the data arrives

1. Merge the package into your existing branch and run model/tests/smoke commands
   in README_BASELINE.md. Confirm CPU works in the selected VS Code .venv.
2. Open the generated learning curves, CSV, and fixed validation preview. Know
   which checkpoint is best and which is latest.
3. Run the file fixture so the Dataset adapter is exercised, not just tensors
   held in memory. This gives Toon Siang a runnable example.
4. Agree on DATA_CONTRACT.md together. If he already has a loader, agree on the
   output dictionary and adapt once; avoid duplicating preprocessing.
5. Push source/configs/docs to feature/unet-baseline; do not commit .venv, MRI
   data, preprocessed arrays, or checkpoint files.

### What to do after Saturday's handoff

1. Inspect paired sequences and targets from several patients. Check shapes,
   ranges, mask coverage, alignment, and subject IDs together with Toon Siang.
2. Run a one-batch forward/backward pass, then an intentionally tiny training
   subset to check optimization. Label overfit debugging separately.
3. Run one real train/validation epoch. Estimate compute from actual slices,
   batch count, iteration speed, and GPU. Choose a shared batch size, maximum
   epochs, and training-patient subset that all comparison models can finish.
4. Restart formal A/B/C experiments with frozen settings. Keep patient splits,
   preprocessing, training patients, sample/update budget, evaluation, and
   checkpoint selection consistent. Record unavoidable differences and wall time.
5. Deliver a checkpoint, config, logs, validation preview, and patient metrics
   to Bernadette and Sree. Do not tune using test results.

## 3. The other four members' work

### Toon Siang — data + possible downstream evaluation

**Before Saturday:** check complete modality pairs, patient identities,
orientation/registration, normalization, crop coverage, excluded cases, and
frozen split counts. Export batches using the agreed contract and demonstrate
the adapter on a few actual patients. Preserve geometry and verified tumour-label
mapping for evaluation. Deliver preprocessing code, manifest/seed, QA images,
and an exclusion log, not just a folder of arrays.

**After handoff:** support data/integration bugs and verify ED labels/ROI masks
with Bernadette. Assess by 4 November whether a downstream segmentation pilot
is genuinely feasible. Do not start a new 3D segmentation training project now.

An optional controlled substitution test can compare a fixed compatible
segmentation model with (i) real FLAIR, (ii) zero/missing FLAIR, (iii) synthesized
FLAIR, holding its other inputs/weights constant. Verify preprocessing, label
mapping, geometry, and that pretraining did not include the evaluation patients.
Zero FLAIR may be out of distribution, so it is an illustrative substitution
control, not automatically a fair missing-modality model. If provenance or
compatibility cannot be established, skip a quantitative downstream claim and
prioritize pathology ROI errors instead.

### Aakash — advanced model

**Now:** build/test conditional pix2pix on fake paired batches. Reuse the same
UNet2D generator architecture for a clearer objective comparison. The
discriminator receives the three input sequences concatenated with a real or
generated FLAIR image: four channels total. Its task is conditioned on anatomy,
not just whether a single image resembles a FLAIR image.

Use a PatchGAN-style discriminator and a declared adversarial objective plus
reconstruction term [2]. For BCEWithLogitsLoss, the discriminator should output
logits; do not add another sigmoid. Detach generated images in the discriminator
update; preserve the path through the discriminator to the generator during
the generator update. Save both networks, both optimizers, any scalers, epoch,
RNG state, configs, and validation metrics.

The original pix2pix work provides a useful adversarial-plus-L1 starting point,
but a reconstruction weight such as 100 is not automatically optimal for this
foreground-normalized MRI objective. Keep any validation-only pilot small.
Maintain the same train patients, normalization, generator width, and validation
protocol as A; log G/D/reconstruction losses and inference time. If optimizer
settings or training budget differ, state them rather than calling it a strict
single-variable ablation. Sharper-looking images are not proof of preserved
tumour signal: inspect ROI errors and failure cases.

### Bernadette — image metrics and held-out evaluation

**Now:** review src/metrics.py and freeze the evaluation protocol with the team.
Test identity predictions, known intensity offsets, background-only errors,
empty masks, and equal patient weighting. The supplied tests provide examples.
Define whether full-image or foreground-window SSIM is reported; do not compare
unlike definitions under one unlabeled SSIM column. Fix data_range=1 for the
agreed [0,1] target convention [5].

**After data:** verify ED labels and add ED/whole-tumour MAE or MSE; report how
many patients have eligible ROIs. Produce per-patient paired result tables,
mean/SD, and optional patient-bootstrap confidence intervals. Validate inference
exports and independently review a few metric computations. Time inference
on the same device/batch size after warm-up if reporting efficiency.

After all model configurations/checkpoints are frozen, run the agreed test
evaluation and give Sree standardized tables. Maintain one final test cohort;
do not send model developers repeated test scores for tuning. LPIPS is optional
under this rubric; MAE/MSE, PSNR, SSIM, and pathology analysis are enough to
support a substantive synthesis evaluation. Dice is relevant only if real
segmentation masks are predicted by a downstream model, not directly to a
grayscale FLAIR image.

### Sree — analysis + integration

**Now:** set up an experiment ledger, shared commands, figure template, and
presentation outline. Track experiment ID, source commit, data/split hash,
train-patient count, settings, checkpoint epoch, runtime, and validation metrics.
Do not put fabricated scores into draft tables.

**After baseline works:** own one optional controlled ablation, selected with
the team. The supplied configs support L1+SSIM or T2-only; choose one first.
Use the same split/data/budget and document the hypothesis before inspecting
the test set. Work with Bernadette on same-patient model comparisons.

Create quantitative tables and aligned qualitative panels. Select successful,
median, and failed patients by a declared metric rule; for tumour views, use a
predeclared lesion-slice rule such as largest annotated tumour area. Keep the
same cases, display scale, and error-map limits across models. Distinguish
measured findings from proposed explanations. Assemble the slides, coordinate
contributions, and make sure each member owns their scientific explanation.

## 4. Timeline and exit criteria

| Date | Work and owners | Concrete result / decision |
|---|---|---|
| Thu 29–Fri 30 Oct | You: baseline/tests/Colab setup; Toon: data QA; Aakash: fake-data GAN; Bernadette: metric contract; Sree: ledger/outline | Runnable software checks; agreed batch and metric interfaces |
| Sat 31 Oct | Toon hands over real preprocessing/splits; you and Bernadette inspect paired batches | Frozen patient manifest, preprocessing version, counts, QA examples |
| Sun 1 Nov | You: real overfit/integration check and first measured epoch; Aakash connects same loader | No leakage/shape/range issues; measured GPU budget |
| Mon 2 Nov | You: formal baseline A; Aakash: first GAN validation run; Bernadette: foreground/ROI pipeline | First real validation results + logs and saved checkpoints |
| Tue 3–Wed 4 Nov | Aakash: stabilize B; Sree: one optional ablation; Toon: assess downstream feasibility | Comparable pilot results; yes/no downstream decision |
| Thu 5 Nov | Whole team: choose final experiments using validation and available compute | Stop adding architectures; drop unstable/unnecessary scope |
| Fri 6 Nov | Finish selected runs; you/Aakash/Sree nominate checkpoints by predefined validation rule | Frozen configs, checkpoints, manifests, provenance |
| Sat 7 Nov | Bernadette: coordinated held-out test; Toon: ROI/downstream checks if ready | Final patient-level tables, eligible counts, prediction exports |
| Sun 8 Nov | Sree + model owners: paired figures and failure analysis | Main comparison table; success/median/failure panels |
| Mon 9 Nov | Everyone submits their slide content and explanations; Sree integrates | Complete presentation draft with actual results |
| Tue 10 Nov | Full rehearsal and Q&A; check metric definitions and claims | Timed presentation; resolve unclear findings |
| Wed 11 Nov | Fix presentation-only issues; back up slides, figures, config/checkpoint IDs | Frozen presentation and offline copies |
| Thu 12 Nov | Present | Each person explains their contribution and its limitations |

Dependencies: data contract → integration check → credible training → checkpoint
freeze → held-out test → interpretation. Model code, metric checks, GAN shape
tests, figure templates, and presentation structure can all start before data.
Parallel work means separate member tasks; GPU-heavy jobs may still need to be
scheduled sequentially if you share one available GPU.

### Scope rules to protect the presentation

- By 2 November, get A working before adding complexity to your own branch.
- By 4 November, retain downstream evaluation only if a trustworthy compatible
  model and spatial reconstruction are ready. Otherwise use ROI analysis.
- By 5 November, choose at most one extra ablation and stop architecture hunting.
- Use one coordinated held-out test round after freezing. A software bug may
  require a transparently documented rerun of affected comparisons; a disappointing
  score is not a reason to retune on the test patients.
- If compute fails, use the frozen common training subset and a smaller agreed
  budget, report it, and complete analysis. Do not change test patients to fit time.

## 5. What to present to stand out

Use a clear question: **Does better-looking synthetic FLAIR preserve useful
pathology, or only improve appearance?** The evidence, not a preferred answer,
should determine your conclusion.

1. **One trustworthy pipeline slide.** Show patient grouping, modality order,
   normalization, 3→1 model, validation checkpointing, and held-out test. Mention
   repeat timepoints and show actual split counts.
2. **A controlled model comparison.** Show the same patients and training budget
   for U-Net and pix2pix. Explain any differences and the cost of adversarial
   training. Report the actual best epochs, not the nominal maximum epochs.
3. **Global fidelity versus tumour fidelity.** Present foreground PSNR/SSIM/MSE
   alongside ED/whole-tumour error where labels are valid. A high background-heavy
   score can miss important pathology errors, so foreground definitions matter.
4. **Aligned real examples.** T1n/T1c/T2w, real FLAIR, baseline, GAN, and fixed-scale
   error maps; add a tumour close-up/contour if appropriate. Show a failure as
   well as a success, without independently rescaling every panel.
5. **Evidence-based limitations.** Examine boundary blur, ventricular/CSF errors,
   faint lesion signal, unusual anatomy, and adjacent-slice inconsistency if
   present. These are hypotheses to check, not fabricated findings. Discuss
   per-volume normalization, cropped evaluation, single-seed training, and
   lack of external/clinical validation when applicable.
6. **One useful ablation.** Explain the hypothesis, what stayed fixed, and what
   changed. A negative result can still reveal a trade-off or a constraint.

If downstream Dice is available with trustworthy provenance, use it as a
secondary practical test. Do not make the entire story depend on it. Avoid
claiming clinical substitutability from visually convincing examples.

### Who presents which part?

| Presenter | Main contribution to explain | A question they should be ready for |
|---|---|---|
| Toon Siang | Dataset, patient split, preprocessing/QA, optional downstream test | How did you prevent leakage and preserve anatomy? |
| Varrshane | Regression U-Net, loss/training strategy, logs/checkpoints | Why a 2D U-Net and how was the best checkpoint selected? |
| Aakash | Conditional GAN and stable/failing training behaviour | What did adversarial learning add, and were errors introduced? |
| Bernadette | Metric definitions, per-patient statistics, ROI evaluation | Could background or normalization make your scores misleading? |
| Sree | Controlled ablation, qualitative comparison, failure analysis/conclusion | What evidence supports the conclusion, and what remains uncertain? |

Adjust slide/time allocation to the actual presentation limit; it was not given
in the current request. Everyone should understand the overall pipeline because
presentation grading is individual.

## 6. Method wording you can adapt once the experiment is run

The following describes the planned baseline. Replace planned settings with
actual executed settings before presenting it as a completed experiment:

> We formulate missing FLAIR synthesis as supervised image regression from
> aligned T1n, T1c, and T2w slices. Our baseline is an adapted 2D U-Net with
> four encoder stages of 32, 64, 128, and 256 channels, a 512-channel bottleneck,
> skip concatenations, and a single linear output channel. The model is trained
> using an input-derived foreground-masked L1 objective and Adam with an initial
> fixed learning rate of 1e-4. Patient identities, including repeated timepoints,
> are kept disjoint across splits. We select checkpoints using the mean
> patient-level foreground-window validation SSIM and reserve the test set for
> evaluation after model selection. We report foreground intensity and structural
> metrics together with tumour-region errors and qualitative failure analysis
> where the relevant annotations are available.

Keep an experiment ledger and concise notes while building; these become the
Method, Experiments, and Results/Discussion material for the research-style
report. Do not write anticipated improvements as measured results.

## References

[1] Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for Biomedical
Image Segmentation. MICCAI 2015. https://arxiv.org/abs/1505.04597

[2] Isola P, Zhu J-Y, Zhou T, Efros AA. Image-to-Image Translation with Conditional
Adversarial Networks. CVPR 2017. https://arxiv.org/abs/1611.07004

[3] Li HB et al. The Brain Tumor Segmentation (BraTS) Challenge 2023: Brain MR
Image Synthesis for Tumor Segmentation (BraSyn). https://arxiv.org/abs/2305.09011

[4] PyTorch. Saving and Loading Models. https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html

[5] scikit-image. structural_similarity and peak_signal_noise_ratio documentation.
https://scikit-image.org/docs/stable/api/skimage.metrics.html

The roles, implementation choices, experiment scope, and dates above are
proposed team decisions tailored to your rubric and schedule, not requirements
claimed from these papers.
