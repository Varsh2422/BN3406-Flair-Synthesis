# BN3406-Flair-Synthesis
T2-FLAIR synthesis from T1n, T1c and T2w using U-Net and pix2pix

This BN3406 group project investigates synthesising a missing T2-FLAIR MRI sequence from three available sequences in the provided BraTS 2023 adult glioma dataset.

Inputs: native T1-weighted (T1n), contrast-enhanced T1-weighted (T1c), and T2-weighted (T2w) MRI.
Target: the corresponding reference T2-FLAIR image (T2f).

The task is supervised image-to-image regression: three aligned input images are used to predict one continuous-valued output image. The study will compare reconstruction quality, preservation of annotated abnormal regions, and computational cost.

Planned experiments
Experiment	Method	Question
A: Baseline	2D U-Net with L1 reconstruction loss:
   How well does a standard reconstruction model synthesise FLAIR?
B: Adversarial comparison	The same U-Net generator trained with conditional PatchGAN and L1 losses	
   Does adversarial training improve reconstruction quality and visual appearance?
C: Extension:	Pix2pix with an additional SSIM loss term	
   Does structural supervision improve agreement with reference FLAIR?

Quantitative results and verified run commands will be added as implementation and experiments are completed.

Repository organisation
- Location/	Purpose
- configs/	
  Shared model and experiment settings
- docs/	
  Design decisions, meeting notes, and implementation instructions
- notebooks/	
  Colab notebooks for inspection, training, and demonstrations
- results/figures/	
  Selected learning curves and reconstruction figures
- results/metrics/	
  Small CSV files containing evaluation results
- splits/	
  Fixed patient-grouped training, validation, and test lists
- src/	
  Reusable loading, training, inference, and evaluation code
- src/models/	
  Model architectures, including the shared U-Net generator
- .gitignore	
  Rules excluding data, checkpoints, temporary files, and credentials
- requirements.txt	
  Python dependencies, with versions recorded after environment verification
