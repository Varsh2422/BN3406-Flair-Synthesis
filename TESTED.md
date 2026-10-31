# Validation record

Executed in a temporary CPU environment on 29 October 2026:

- Python 3.12.14
- PyTorch 2.15.0+cpu
- NumPy 2.3.5
- Matplotlib 3.10.8
- scikit-image 0.26.0 (optional independent SSIM reference)

`python -m unittest discover -s tests -v`: **10 tests passed**.

1. Default U-Net odd-size output shape, gradients, and 7,760,097 parameter count.
2. Paired augmentation preserves the known synthetic input/target relationship.
3. Foreground metrics ignore background-only errors; exact-match checks.
4. Patient macro-averaging does not accidentally weight patients by slice count.
5. Empty brain masks fail clearly.
6. The prepared .npy adapter loads slices and rejects cross-split patient leakage.
7. Two-epoch uninterrupted CPU training matches one epoch plus resumed second
   epoch exactly in model state; logs append correctly.
8. File-fixture training, held-out fixture inference, metric export, and saved
   prediction shape all work end to end.
9. Optional SSIM loss backpropagates finite gradients.
10. SSIM agrees to five decimal places with scikit-image on a nontrivial full-mask
    example using Gaussian weights, sigma=1.5, population covariance, data_range=1.

Also executed the full-width baseline for three CPU epochs on 24 synthetic
training slices and 8 synthetic validation slices at 64x64. Its training loss
decreased across those epochs, and best/latest checkpoints and plots were saved.
This is only an optimization/infrastructure check of a known synthetic mapping.
It does not establish MRI accuracy or the number of epochs needed on real data.

Not tested here: actual BraTS preprocessing/data, real-patient learning or
generalization, CUDA/AMP execution, your Windows installation, Colab storage,
GAN training, tumour ROI statistics, downstream segmentation, or original-space
NIfTI reconstruction. Inspect those during integration rather than treating
these software checks as project performance results.

The requirements file gives compatibility ranges, not an exhaustive cross-version
test matrix. Check the selected local Python interpreter if an import fails.
