"""Baseline training entry point: synthetic checks or a fixed data manifest."""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.data import PreparedSlices, SyntheticSlices, sha256
from src.engine import evaluate, train_epoch
from src.models.unet import UNet2D
from src.utils import (plot_history, record_environment, restore_rng, rng_state,
                       save_checkpoint, save_preview, seed_everything, write_json)

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--overfit", action="store_true",
                        help="DEBUG: use up to eight training slices for BOTH train and val")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/baseline.json").read_text())
    if args.config:
        overrides = json.loads(args.config.read_text())
        unknown = set(overrides) - set(config)
        if unknown:
            parser.error(f"Unknown config keys: {sorted(unknown)}")
        config.update(overrides)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    config["debug_overfit"] = args.overfit
    if min(config["epochs"], config["batch_size"], config["cpu_threads"]) < 1:
        parser.error("epochs, batch_size, cpu_threads must be positive")
    if config["learning_rate"] <= 0 or config["ssim_weight"] < 0 or config["grad_clip"] <= 0:
        parser.error("Invalid learning rate, SSIM weight, or clipping threshold")
    if config["input_mode"] not in ("all", "t2_only"):
        parser.error("input_mode must be all or t2_only")
    if min(config["synthetic_counts"]) < 1 or config["synthetic_size"] < 16:
        parser.error("Invalid synthetic fixture dimensions")
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use CPU for checks or a GPU Colab runtime for training")
    device = torch.device(device_name)
    if args.synthetic:
        datasets = [SyntheticSlices(split, count, config["synthetic_size"], config["seed"])
                    for split, count in zip(("train", "val"), config["synthetic_counts"])]
        source_info = {"mode": "synthetic", "data_kind": "synthetic_fixture"}
    else:
        datasets = [PreparedSlices(args.manifest, split) for split in ("train", "val")]
        source_info = {"mode": "prepared", "manifest_path": str(args.manifest.resolve()),
                       "manifest_sha256": sha256(args.manifest),
                       "data_kind": datasets[0].manifest["data_kind"]}
    if args.overfit:
        datasets[0] = Subset(datasets[0], range(min(8, len(datasets[0]))))
        datasets[1] = datasets[0]
        config["augment"], config["patience"] = False, 0
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(datasets[0], batch_size=config["batch_size"], shuffle=True,
                              generator=generator, num_workers=config["num_workers"],
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(datasets[1], batch_size=config["batch_size"], shuffle=False,
                            generator=torch.Generator().manual_seed(config["seed"]+17),
                            num_workers=config["num_workers"], pin_memory=device.type == "cuda")
    model_config = {"in_channels": 3, "out_channels": 1, "features": config["features"],
                    "output_activation": "identity"}
    model = UNet2D(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                  betas=tuple(config["betas"]), weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"] and device.type == "cuda")
    start, best, bad_epochs = 1, -float("inf"), 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        previous = checkpoint["config"]
        changed = [key for key in config if key != "epochs" and config[key] != previous[key]]
        if changed or source_info.get("manifest_sha256") != checkpoint["source"].get("manifest_sha256"):
            parser.error(f"Resume config/data differs: {changed}. Start a new run for an experiment")
        if source_info["mode"] != checkpoint["source"]["mode"]:
            parser.error("Resume data mode differs")
        run_dir = args.resume.resolve().parent
        if args.run_dir and args.run_dir.resolve() != run_dir:
            parser.error("Resume appends to the original run directory; omit --run-dir")
        if args.resume.resolve() != (run_dir / "last_model.pt").resolve():
            parser.error("Resume from last_model.pt to keep logs consistent")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start, best, bad_epochs = checkpoint["epoch"]+1, checkpoint["best_val_ssim"], checkpoint["bad_epochs"]
        restore_rng(checkpoint["rng"], generator)
        with (run_dir / "training_log.csv").open(encoding="utf-8") as file:
            logged = list(csv.DictReader(file))
        if not logged or int(logged[-1]["epoch"]) != checkpoint["epoch"]:
            parser.error("Log/checkpoint epoch mismatch; preserve this run and start a new one")
        write_json(run_dir / "resume_settings.json", {"config": config, "source": source_info,
                                                      "device": str(device)})
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        prefix = "SYNTHETIC" if source_info["data_kind"] == "synthetic_fixture" else "MRI"
        if args.overfit:
            prefix += "_DEBUG_OVERFIT"
        run_dir = args.run_dir or ROOT / "runs" / f"{prefix}_{timestamp}"
        run_dir = run_dir.resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "figures").mkdir()
        write_json(run_dir / "config.json", {"config": config, "source": source_info,
                                            "model": model_config})
        if args.manifest:
            (run_dir / "manifest.json").write_bytes(args.manifest.read_bytes())
        record_environment(run_dir, ROOT, device)
    if start > config["epochs"]:
        parser.error(f"Already completed epoch {start-1}; increase --epochs to resume")
    print(f"Mode: {source_info['data_kind']} | debug_overfit={args.overfit} | Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train slices: {len(datasets[0])} | Val slices: {len(datasets[1])}")
    print(f"Run directory: {run_dir}", flush=True)
    fields = ["epoch", "train_loss", "val_loss", "val_mae", "val_mse", "val_psnr",
              "val_ssim", "lr", "epoch_seconds"]
    with (run_dir / "training_log.csv").open("a" if args.resume else "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not args.resume:
            writer.writeheader()
        for epoch in range(start, config["epochs"]+1):
            beginning = time.perf_counter()
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device, config)
            val_loss, metrics = evaluate(model, val_loader, device, config)
            summary = metrics.summary()
            score = summary["ssim_brain_windows"]["mean"]
            row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                       val_mae=summary["mae_brain"]["mean"], val_mse=summary["mse_brain"]["mean"],
                       val_psnr=summary["psnr_brain"]["mean"], val_ssim=score,
                       lr=optimizer.param_groups[0]["lr"], epoch_seconds=time.perf_counter()-beginning)
            improved = score > best
            if improved:
                best, bad_epochs = score, 0
            else:
                bad_epochs += 1
            writer.writerow(row)
            file.flush()
            checkpoint = {"epoch": epoch, "model_config": model_config, "config": config,
                          "source": source_info, "best_val_ssim": best, "bad_epochs": bad_epochs,
                          "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                          "scaler_state_dict": scaler.state_dict(), "rng": rng_state(generator)}
            save_checkpoint(run_dir / "last_model.pt", checkpoint)
            if improved:
                save_checkpoint(run_dir / "best_model.pt", checkpoint)
                write_json(run_dir / "best_validation.json", {"epoch": epoch, "metrics": summary})
                try:
                    save_preview(
                        run_dir / "figures" / f"best_validation_epoch_{epoch:03d}.png",
                        model, datasets[1], device, config["input_mode"]
                    )
                except OSError as exc:
                    import matplotlib.pyplot as plt
                    plt.close("all")
                    print(f"Preview save failed; training continues: {exc}", flush=True)
            print(f"Epoch {epoch:03d} | train={train_loss:.5f} | val={val_loss:.5f} | "
                  f"SSIM={score:.5f} | seconds={row['epoch_seconds']:.1f}" +
                  (" | best saved" if improved else ""), flush=True)
            if config["patience"] and bad_epochs >= config["patience"]:
                print("Early stopping: validation SSIM did not improve.")
                break
    plot_history(run_dir)
    print(f"Done. Best validation SSIM: {best:.5f}. Synthetic/debug scores are NOT MRI results.")


if __name__ == "__main__":
    main()
