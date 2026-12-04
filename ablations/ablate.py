#!/usr/bin/env python3
"""BN3406 Group 3 - U-Net ablation runs on NUS Vanda (Sree).

    python3 ablate.py setup          unpack code + data, verify them, quick test
    python3 ablate.py train NAME     train one ablation (resumes if interrupted)
    python3 ablate.py compare        tables, curves and per-patient statistics

Every run retrains the baseline U-Net with ONE setting changed. Data, split, model size,
optimiser, epochs and checkpoint rule are identical to the baseline. Only the validation
set is used; the test set is never touched.
"""
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
CODE, BUNDLE, RESULTS = BASE / "code", BASE / "bundle", BASE / "results"

# name -> (settings changed relative to configs/baseline.json, label used in tables)
RUNS = {
    "baseline_vanda": ({}, "baseline rerun on Vanda, seed 42"),
    "seed43": ({"seed": 43}, "baseline repeat, seed 43"),
    "t2_only": ({"input_mode": "t2_only"}, "T2w only (T1n+T1c removed)"),
    "ssim": ({"ssim_weight": 0.2}, "L1 + 0.2 SSIM loss"),
    "augment": ({"augment": True}, "flip augmentation"),
    "drop_t1c": ({"input_mode": "drop_t1c"}, "T1c removed"),
    "drop_t1n": ({"input_mode": "drop_t1n"}, "T1n removed"),
    "drop_t2w": ({"input_mode": "drop_t2w"}, "T2w removed"),
}
N_VAL = 169                    # validation patients
BASELINE_SSIM = 0.62438        # logged best validation SSIM of the Colab baseline
MANIFEST_SHA = "11608a5b9db02055d07ae64774c221b8084ff9584138db938df0cf5dd8ee5210"
BASE_CKPT_SHA = "c767f6034c209e12bfa28b183e1f2fa2105762ee70569f9aaed3287498a9ac1e"

# Three extra input modes (drop one scan). "all" and "t2_only" behave exactly as before.
DROP = '{"t2_only": [0, 1], "drop_t1n": [0], "drop_t1c": [1], "drop_t2w": [2]}'
PATCHES = {
    "train.py": [('not in ("all", "t2_only"):',
                  'not in ("all", "t2_only", "drop_t1n", "drop_t1c", "drop_t2w"):')],
    "src/engine.py": [('    if input_mode == "t2_only":\n        x = x.clone()\n        x[:, :2] = 0\n',
                       f'    drop = {DROP}.get(input_mode)\n    if drop:\n        x = x.clone()\n        x[:, drop] = 0\n')],
    "src/utils.py": [('    if input_mode == "t2_only":\n        x[:, :2] = 0\n',
                      f'    drop = {DROP}.get(input_mode)\n    if drop:\n        x[:, drop] = 0\n')],
}


def stop(message):
    sys.exit(f"\nSTOP: {message}\n")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find(name, root):
    return sorted(p for p in Path(root).rglob(name) if "source_snapshot" not in p.parts)


def locate():
    """Return (repo folder, manifest path) after setup."""
    repos = [p.parent for p in find("train.py", CODE) if (p.parent / "src" / "engine.py").exists()]
    manifests = [p for p in find("manifest.json", BUNDLE) if (p.parent / "train").is_dir()]
    if not repos or not manifests:
        stop("Code or data not unpacked yet. Run:  python3 ablate.py setup")
    return repos[0], manifests[0]


def run_stream(cmd, cwd):
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


# ----------------------------------------------------------------------------- setup
def setup():
    zips, tars = sorted(BASE.glob("*.zip")), sorted(BASE.glob("*.tar*"))
    if not zips:
        stop(f"Put the code zip (unet_training_code_...zip or the GitHub ZIP) in {BASE}")
    if not tars:
        stop(f"Put unet30_bundle.tar.gz in {BASE}")
    if not CODE.exists():
        print("Unpacking code:", zips[0].name)
        with zipfile.ZipFile(zips[0]) as archive:
            archive.extractall(CODE)
    if not (BUNDLE / ".done").exists():
        print("Unpacking data:", tars[0].name, "(a few minutes)")
        BUNDLE.mkdir(exist_ok=True)
        if subprocess.run(["tar", "-xf", str(tars[0]), "-C", str(BUNDLE)]).returncode:
            stop("Could not unpack the tar (disk quota?). Send the message above to Claude.")
        (BUNDLE / ".done").touch()
    repo, manifest = locate()
    if not (repo / "infer.py").exists():     # train.py archives infer.py with each run; the handoff zip omits it
        (repo / "infer.py").write_text("# Placeholder: infer.py was not included in the training handoff zip.\n")
        print("Note: infer.py not in the zip; a placeholder was added (training does not use it).")
    for needed in ("configs/baseline.json", "src/models/unet.py"):
        if not (repo / needed).exists():
            stop(f"{needed} is missing from the code zip - send Claude a screenshot of the zip's contents.")
    for name, edits in PATCHES.items():
        text = (repo / name).read_text()
        for old, new in edits:
            if new not in text:
                if text.count(old) != 1:
                    stop(f"{name} has changed since this script was written - send the file to Claude.")
                text = text.replace(old, new)
        (repo / name).write_text(text)
    if hashlib.sha256(json.dumps(json.loads(manifest.read_text()), sort_keys=True).encode()).hexdigest() != MANIFEST_SHA:
        stop("This manifest is NOT the one the baseline used - tell the team.")
    cfg = json.loads((repo / "configs/baseline.json").read_text())
    if not (cfg["epochs"] == 30 and cfg["input_mode"] == "all" and cfg["ssim_weight"] == 0.0
            and cfg["augment"] is False and cfg["seed"] == 42):
        stop("configs/baseline.json differs from the trained baseline settings - tell the team.")
    if [p for p in find("best_model.pt", BASE / "baseline") + find("best_model.pt", BUNDLE)
            if sha256(p) == BASE_CKPT_SHA]:
        print("Baseline model: found, checksum matches the handoff record")
    else:
        print(f"NOTE: the Colab baseline's best_model.pt is not in {BASE / 'baseline'}. "
              "Training does not need it; the compare step does.")
    print("Code:    ", repo)
    print("Manifest:", manifest, "- same data as the baseline: verified")

    for module in ("matplotlib", "scipy"):
        try:
            __import__(module)
        except ImportError:
            print(f"Installing {module} ...")
            if subprocess.run([sys.executable, "-m", "pip", "install", "--user", "-q", module]).returncode:
                stop(f"Could not install {module}. Send the message above to Claude.")
    import torch
    print("PyTorch", torch.__version__, "| GPU:",
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (fine for setup only)")

    sys.path.insert(0, str(repo))
    from src.data import PreparedSlices
    sample = PreparedSlices(manifest, "train")[0]
    if tuple(sample["x"].shape) != (3, 192, 192):
        stop(f"Unexpected slice shape {tuple(sample['x'].shape)}")
    print("Real data loads correctly: one slice =", tuple(sample["x"].shape))

    smoke_cfg, smoke_run = BASE / "smoke.json", BASE / "smoke_run"
    smoke_cfg.write_text(json.dumps({"features": [8, 16, 32, 64], "epochs": 2, "batch_size": 4, "patience": 0,
                                     "synthetic_size": 32, "synthetic_counts": [16, 8, 8],
                                     "input_mode": "drop_t1c", "ssim_weight": 0.2, "augment": True}))
    subprocess.run(["rm", "-rf", str(smoke_run)])
    code = run_stream([sys.executable, "train.py", "--synthetic", "--config", str(smoke_cfg),
                       "--run-dir", str(smoke_run)], repo)
    if code or not (smoke_run / "best_model.pt").exists():
        stop("The quick test failed - send the message above to Claude.")
    RESULTS.mkdir(exist_ok=True)
    print("\nSETUP OK. Type 'exit' to leave the GPU node, then submit the runs:  bash submit.sh")


# ----------------------------------------------------------------------------- train
def train(name):
    if name not in RUNS:
        stop(f"Unknown run '{name}'. Choose from: {', '.join(RUNS)}")
    repo, manifest = locate()
    epochs = json.loads((repo / "configs/baseline.json").read_text())["epochs"]
    RESULTS.mkdir(exist_ok=True)
    run, cfg = RESULTS / f"unet30_{name}", RESULTS / f"{name}_config.json"
    cfg.write_text(json.dumps(RUNS[name][0]))
    if (run / "DONE").exists():
        print(name, "already finished.")
        return
    log = run / "training_log.csv"
    done = len(log.read_text().strip().splitlines()) - 1 if log.exists() else 0
    cmd = [sys.executable, "train.py", "--manifest", str(manifest), "--config", str(cfg), "--device", "cuda"]
    if done >= epochs:
        (run / "DONE").touch()
        print(name, "already finished.")
        return
    if (run / "last_model.pt").exists():
        print(f"Resuming {name} after epoch {done} ...", flush=True)
        cmd += ["--resume", str(run / "last_model.pt")]
    else:
        if run.exists():      # crashed before the first epoch finished
            os.rename(run, f"{run}_failed_{len(glob.glob(str(run) + '_failed_*'))}")
        cmd += ["--run-dir", str(run)]
    if run_stream(cmd, repo):
        stop(f"Training '{name}' stopped with an error - send the message above to Claude.")
    (run / "DONE").touch()
    print("FINISHED:", run)


# ----------------------------------------------------------------------------- compare
def show(rows):
    widths = {k: max(len(str(k)), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    for row in [dict(zip(rows[0], rows[0]))] + rows:
        print("  ".join(str(row[k]).ljust(widths[k]) for k in rows[0]))


def save(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from scipy.stats import wilcoxon
    from torch.utils.data import DataLoader

    repo, manifest = locate()
    sys.path.insert(0, str(repo))
    from src.data import PreparedSlices
    from src.engine import evaluate
    from src.models.unet import UNet2D

    candidates = [p for p in find("best_model.pt", BASE / "baseline") + find("best_model.pt", BUNDLE)
                  if sha256(p) == BASE_CKPT_SHA]
    if not candidates:
        stop(f"Put the Colab baseline's best_model.pt in {BASE / 'baseline'} (it was not in the bundle).")
    base_ckpt = candidates[0]
    base_dir = base_ckpt.parent
    if not (base_dir / "training_log.csv").exists():      # fall back to the copy kept in the repo
        base_dir = [p.parent for p in find("best_validation.json", repo / "reports")
                    if (p.parent / "training_log.csv").exists()][0]
    runs = {"Colab baseline (all inputs, L1, seed 42)": base_dir}
    for name, (_, label) in RUNS.items():
        folder = RESULTS / f"unet30_{name}"
        if (folder / "best_validation.json").exists():
            runs[label + ("" if (folder / "DONE").exists() else " [UNFINISHED]")] = folder

    # Table 1: each run's own logged best-validation scores
    keys = [("mae_brain", "MAE"), ("psnr_brain", "PSNR_dB"), ("ssim_brain_windows", "SSIM")]
    rows, first = [], None
    for label, folder in runs.items():
        best = json.loads((folder / "best_validation.json").read_text())
        log = list(csv.DictReader((folder / "training_log.csv").open()))
        if best["metrics"]["n_patients"] != N_VAL:
            stop(f"{label}: expected {N_VAL} validation patients")
        row = {"run": label, "best_epoch": best["epoch"], "epochs_run": len(log),
               "final_train_loss": f'{float(log[-1]["train_loss"]):.4f}',
               "final_val_loss": f'{float(log[-1]["val_loss"]):.4f}'}
        means = {k: best["metrics"][k]["mean"] for k, _ in keys}
        first = first or means
        for k, short in keys:
            row[short] = f'{means[k]:.4f} +/- {best["metrics"][k]["std"]:.4f}'
            row[f"{short}_change"] = f"{means[k] - first[k]:+.4f}"
        rows.append(row)
    if abs(first["ssim_brain_windows"] - BASELINE_SSIM) > 1e-4:
        stop("The baseline folder in the bundle is not the 30-epoch U-Net baseline.")
    save(RESULTS / "ablation_results.csv", rows)
    print(f"\nTABLE 1 - validation set, {N_VAL} patients, mean +/- std across patients "
          "(MAE lower is better; PSNR, SSIM higher is better)\n")
    show(rows)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for label, folder in runs.items():
        log = list(csv.DictReader((folder / "training_log.csv").open()))
        epochs = [int(r["epoch"]) for r in log]
        axes[0].plot(epochs, [float(r["val_ssim"]) for r in log], label=label)
        axes[1].plot(epochs, [float(r["val_mae"]) for r in log])
        axes[2].plot(epochs, [float(r["val_loss"]) - float(r["train_loss"]) for r in log])
    axes[0].set(xlabel="Epoch", ylabel="Validation SSIM (brain windows)")
    axes[1].set(xlabel="Epoch", ylabel="Validation MAE (brain)")
    axes[2].set(xlabel="Epoch", ylabel="Validation loss minus training loss (overfitting gap)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "ablation_curves.png", dpi=160)

    # Table 2: re-score every saved model per patient, then paired tests against the baseline
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_set = PreparedSlices(manifest, "val")
    per_patient_dir = RESULTS / "per_patient"
    per_patient_dir.mkdir(exist_ok=True)

    def per_patient(tag, checkpoint, input_mode=None):
        out = per_patient_dir / f"{tag}.csv"
        if not out.exists():
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = UNet2D(**ckpt["model_config"])
            model.load_state_dict(ckpt["model_state_dict"])
            cfg = dict(ckpt["config"])
            if input_mode:
                cfg["input_mode"] = input_mode
            _, metrics = evaluate(model.to(device), DataLoader(val_set, batch_size=32), device, cfg)
            save(out, metrics.rows())
            print("scored", tag, flush=True)
        return {r["patient_id"]: {k: float(r[k]) for k, _ in keys} for r in csv.DictReader(out.open())}

    base = per_patient("baseline_colab", base_ckpt)
    patients = sorted(base)
    rescored = np.mean([base[p]["ssim_brain_windows"] for p in patients])
    if len(patients) != N_VAL or abs(rescored - BASELINE_SSIM) > 1e-3:
        stop(f"Re-scoring the Colab baseline gave SSIM {rescored:.4f}, not the logged {BASELINE_SSIM:.4f}. "
             "Tell Claude before using any numbers.")
    print(f"\nCheck passed: re-scored Colab baseline SSIM = {rescored:.4f} (logged {BASELINE_SSIM:.4f}).")

    comparisons = {}
    for name, (_, label) in RUNS.items():
        folder = RESULTS / f"unet30_{name}"
        if (folder / "DONE").exists():
            comparisons[label + " (retrained)"] = per_patient(name, folder / "best_model.pt")
    for mode, scan in [("drop_t1n", "T1n"), ("drop_t1c", "T1c"), ("drop_t2w", "T2w"), ("t2_only", "T1n+T1c")]:
        comparisons[f"Colab baseline, {scan} blanked at test time (no retraining)"] = \
            per_patient(f"baseline_knockout_{mode}", base_ckpt, mode)

    better = {"mae_brain": -1, "psnr_brain": 1, "ssim_brain_windows": 1}
    stats = []
    for label, scores in comparisons.items():
        row = {"comparison_vs_Colab_baseline": label}
        for k, short in keys:
            a = np.array([scores[p][k] for p in patients])
            b = np.array([base[p][k] for p in patients])
            diff = a - b
            row[short] = f"{a.mean():.4f}"
            row[f"{short}_change"] = f"{diff.mean():+.4f}"
            row[f"{short}_patients_better"] = f"{int((better[k] * diff > 0).sum())}/{N_VAL}"
            row[f"{short}_p"] = f"{wilcoxon(a, b).pvalue:.1e}" if diff.any() else "1"
        stats.append(row)
    save(RESULTS / "ablation_paired_stats.csv", stats)
    print(f"\nTABLE 2 - paired per-patient comparison (p = Wilcoxon signed-rank, {N_VAL} patients).")
    print(f"With {len(stats)} comparisons, treat p < {0.05 / len(stats):.4f} as significant (Bonferroni).")
    print("Read the two 'baseline' rows first: their change is the noise floor for every other row.\n")
    show(stats)
    print("\nSaved in", RESULTS, ": ablation_results.csv, ablation_paired_stats.csv, ablation_curves.png")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["setup"]:
        setup()
    elif len(args) == 2 and args[0] == "train":
        train(args[1])
    elif args == ["compare"]:
        compare()
    else:
        sys.exit(__doc__)
