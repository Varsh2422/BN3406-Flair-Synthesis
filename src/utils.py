import csv
import json
import random
import shutil
import subprocess
import sys
import platform
from pathlib import Path

import numpy as np
import torch


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state(generator):
    state = np.random.get_state()
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python": random.getstate(),
            "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
            "loader": generator.get_state()}


def restore_rng(state, generator):
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    random.setstate(state["python"])
    s = state["numpy"]
    np.random.set_state((s[0], np.array(s[1], dtype=np.uint32), s[2], s[3], s[4]))
    generator.set_state(state["loader"].cpu())


def save_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def record_environment(run_dir, project_root, device):
    def git(*arguments):
        result = subprocess.run(["git", *arguments], cwd=project_root,
                                capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else "unavailable"
    try:
        commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except FileNotFoundError:
        commit, status = "unavailable", "unavailable"
    write_json(run_dir / "environment.json", {
        "python": sys.version, "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": np.__version__,
        "device": str(device), "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git_commit": commit, "git_has_uncommitted_changes": status != "",
    })
    snapshot = run_dir / "source_snapshot"
    shutil.copytree(project_root / "src", snapshot / "src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("train.py", "infer.py"):
        source_file = project_root / filename
        if source_file.is_file():
            shutil.copy2(source_file, snapshot / filename)


def save_preview(path, model, dataset, device, input_mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Middle dataset item is fixed across epochs; no random example selection.
    sample = dataset[len(dataset)//2]
    x = sample["x"].unsqueeze(0).to(device)
    if input_mode == "t2_only":
        x[:, :2] = 0
    model.eval()
    with torch.no_grad():
        prediction = model(x).float().cpu()[0, 0]
    target = sample["y"][0]
    mask = sample["brain_mask"][0]
    display = prediction.clamp(0, 1) * mask  # display only; metrics use RAW predictions
    images = [sample["x"][0], sample["x"][1], sample["x"][2], target,
              display, (prediction-target).abs()*mask]
    titles = ["T1n", "T1c", "T2w", "Real target", "Prediction (display clipped)",
              "Absolute error (0 to 1)"]
    fig, axes = plt.subplots(1, 6, figsize=(15, 3))
    for axis, image, title in zip(axes, images, titles):
        axis.imshow(image.numpy(), cmap="magma" if "error" in title else "gray", vmin=0, vmax=1)
        axis.set_title(title, fontsize=8)
        axis.axis("off")
    fig.suptitle(sample["case_id"] + " | synthetic if ID starts SYNTHETIC", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_history(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (run_dir / "training_log.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    epochs = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key in ("train_loss", "val_loss"):
        axes[0].plot(epochs, [float(r[key]) for r in rows], label=key)
    axes[0].set(xlabel="Epoch", ylabel="Training objective")
    axes[0].legend()
    axes[1].plot(epochs, [float(r["val_ssim"]) for r in rows])
    axes[1].set(xlabel="Epoch", ylabel="Patient-mean foreground-window SSIM")
    fig.tight_layout()
    fig.savefig(run_dir / "learning_curves.png", dpi=140)
    plt.close(fig)
