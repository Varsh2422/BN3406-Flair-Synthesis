# U-Net baseline training handoff

Completed epoch: 30
Selected validation epoch: 30

These are training/validation outputs, not held-out test results.

## Code
- train.py and src/: model and training implementation
- configs/baseline.json: actual latest training configuration
- requirements-baseline.txt: dependencies
- load_unet.py: model-loading and prediction interface
- reports/unet_baseline/: logs, curves, preview and handoff metadata

## Checkpoints and data
Large checkpoints and prepared MRI arrays remain in Drive:
/content/drive/MyDrive/BN3406 Baseline training and handoff/runs/unet30_baseline_20261104_133128_544416

The team needs best_model.pt, the frozen manifest.json and the prepared
arrays referenced by that manifest.

Keep manifest.json beside the prepared split folders because its paths
are relative. Its SHA-256 is recorded in handoff.json.

## Model interface
Inputs: normalized float tensor (B, 3, 192, 192), ordered T1n/T1c/T2w.
Outputs: raw predictions (B, 1, 192, 192).
The evaluator supplies matching FLAIR targets and binary brain masks.

From the repository root:

    from load_unet import load_unet, predict_flair
    model, config, device = load_unet("PATH/TO/best_model.pt")
    prediction = predict_flair(model, input_tensor, config, device)

Use prediction.cpu().numpy() if a NumPy output is required.

## Responsibilities
You: U-Net, training, validation monitoring and checkpoint handoff.
Bernadette: formal inference/evaluation and metric reporting.
Sree: ablation runs using separate configs and fresh run folders.
Toon Siang: downstream evaluation with the appropriate spatial metadata.

Agree masking, prediction-range and patient-aggregation conventions
before comparing models.

## Training
Resume only from the original last_model.pt with unchanged data/settings.
Use a fresh --run-dir and omit --resume for a newly initialized experiment.

Use VS Code for editing/Git and Colab's GPU for long training runs.
The notebook is a Colab launcher; train.py and src/ are portable Python code.
