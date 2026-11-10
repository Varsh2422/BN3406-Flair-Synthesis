# pix2pix_lam10 validation

Completed all 169 patients, 184 cases, 5,520 retained slices. Original sigmoid checkpoint and raw predictions, CPU float32, batch 8, four threads. Test untouched.

- summary_metrics.csv: patient mean and sample SD, full image, brain and annotated tumour/ED regions.
- patient_metrics.csv: each patient's values, pixel/window counts and region status.
- handoff_reproduction.json: supplied foreground mean reproduction within 1e-5.
- independent_patient_check.json: fresh one-patient NumPy MAE/PSNR check.
- model_spec.json, run_metadata.json and training_config.json: checkpoint/data/protocol provenance.
- good.png, typical.png, poor.png: examples ranked within this model. Use combined report figures for matched cross-model examples.

Four-model comparison: ../pix2pix_loss_variants_validation_20261111/README.md

Timing caution: separate runs do not support model-speed ranking. Lambda10 has a 3449.815-second interrupted timed batch, making its raw inference total unsuitable for throughput reporting.
