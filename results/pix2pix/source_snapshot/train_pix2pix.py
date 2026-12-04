"""pix2pix training (U-Net generator + PatchGAN) using the baseline's data and metric protocol.

Same manifest, patient splits, [0,1] intensities, masked patient-level validation metrics and
best-checkpoint rule (validation SSIM) as train.py, so results are directly comparable.
best_model.pt loads with the existing load_unet.py (it holds the generator + model_config).
"""
import argparse
import csv
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from src.data import PreparedSlices, SyntheticSlices, paired_flips, sha256
from src.engine import evaluate
from src.metrics import ssim_maps, synthesis_loss
from src.models.patchgan import PatchDiscriminator
from src.models.unet import UNet2D
from src.utils import (plot_history, record_environment, save_checkpoint, save_preview,
                       seed_everything, write_json)

ROOT = Path(__file__).resolve().parent


def adversarial_loss(logits, is_real, mode):
    target = torch.full_like(logits, 1.0 if is_real else 0.0)
    if mode == "lsgan":
        return F.mse_loss(logits, target)
    return F.binary_cross_entropy_with_logits(logits, target)


def reconstruction_loss(prediction, target, mask, seg, config):
    """Masked L1 (+ optional SSIM term, + optional extra weight on tumour pixels)."""
    weight = config["tumour_weight"]
    if weight <= 0:
        return synthesis_loss(prediction, target, mask, config["ssim_weight"])
    if (seg < 0).any():
        raise ValueError("tumour_weight > 0 needs segmentation masks in the manifest. The frozen "
                         "prepared_30 manifest has no 'seg' arrays, so this option cannot be used "
                         "with it (adding seg would change the manifest and the shared split hash).")
    pixel_weight = mask + weight * (seg > 0).float() * mask
    loss = ((prediction - target).abs() * pixel_weight).sum() / pixel_weight.sum()
    if config["ssim_weight"]:
        values, valid = ssim_maps(prediction, target, mask)
        loss = loss + config["ssim_weight"] * (1 - (values * valid).sum() / valid.sum())
    return loss


def check_finite(*losses):
    if not all(torch.isfinite(loss).item() for loss in losses):
        raise RuntimeError("Non-finite training loss")


def train_epoch(generator, discriminator, loader, opt_g, opt_d, scalers, device, config,
                log_every=0):
    generator.train()
    discriminator.train()
    scaler_g, scaler_d = scalers
    amp = scaler_g.is_enabled()
    totals = {"rec": 0.0, "adv": 0.0, "d": 0.0, "d_real": 0.0, "d_fake": 0.0}
    count = 0.0
    mode, clip = config["gan_mode"], config["grad_clip"]
    # With AMP, an overflowing step is skipped by the GradScaler, so a non-finite gradient
    # must not raise there; without AMP it is a real bug and should stop the run.
    strict = not amp
    started = time.perf_counter()
    for step, batch in enumerate(loader, 1):
        if config["augment"]:
            batch = paired_flips(batch)
        x = batch["x"].to(device, non_blocking=True)
        if config["input_mode"] == "t2_only":
            x = x.clone()
            x[:, :2] = 0
        y = batch["y"].to(device, non_blocking=True)
        mask = batch["brain_mask"].to(device, non_blocking=True)
        seg = batch["seg"].to(device, non_blocking=True)
        # The discriminator only ever sees brain pixels, so it cannot tell real from fake by
        # the (zero) background, and the generator is not asked to model it.
        with torch.autocast(device_type=device.type, enabled=amp):
            fake = generator(x)
            real_in, fake_in = y * mask, fake * mask
            real_logits = discriminator(x, real_in)
            fake_logits = discriminator(x, fake_in.detach())
        # Losses are computed in float32 outside autocast.
        real_logits, fake_logits = real_logits.float(), fake_logits.float()
        d_loss = 0.5 * (adversarial_loss(real_logits, True, mode) +
                        adversarial_loss(fake_logits, False, mode))
        check_finite(d_loss)
        opt_d.zero_grad(set_to_none=True)
        scaler_d.scale(d_loss).backward()
        scaler_d.unscale_(opt_d)
        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), clip, error_if_nonfinite=strict)
        scaler_d.step(opt_d)
        scaler_d.update()

        for parameter in discriminator.parameters():
            parameter.requires_grad_(False)
        with torch.autocast(device_type=device.type, enabled=amp):
            generated_logits = discriminator(x, fake_in)
        adv = adversarial_loss(generated_logits.float(), True, mode)
        rec = reconstruction_loss(fake.float(), y, mask, seg, config)
        check_finite(adv, rec)
        opt_g.zero_grad(set_to_none=True)
        scaler_g.scale(adv + config["lambda_l1"] * rec).backward()
        scaler_g.unscale_(opt_g)
        torch.nn.utils.clip_grad_norm_(generator.parameters(), clip, error_if_nonfinite=strict)
        scaler_g.step(opt_g)
        scaler_g.update()
        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)

        pixels = mask.sum().item()
        count += pixels
        for key, value in (("rec", rec), ("adv", adv), ("d", d_loss),
                           ("d_real", torch.sigmoid(real_logits).mean()),
                           ("d_fake", torch.sigmoid(fake_logits).mean())):
            totals[key] += value.item() * pixels
        if log_every and step % log_every == 0:
            elapsed = time.perf_counter() - started
            print(f"  step {step}/{len(loader)} | {elapsed / step:.3f} s/step | "
                  f"L1 {totals['rec'] / count:.4f} | D {totals['d'] / count:.3f} | "
                  f"epoch ETA {elapsed / step * (len(loader) - step) / 60:.1f} min", flush=True)
    if not count:
        raise ValueError("Empty training loader")
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path, help="JSON overrides for configs/pix2pix.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lambda-l1", type=float)
    parser.add_argument("--ssim-weight", type=float)
    parser.add_argument("--tumour-weight", type=float,
                        help="extra L1 weight on tumour pixels (seg > 0); 0 = off")
    parser.add_argument("--amp", action="store_true",
                        help="mixed precision on CUDA (optional speed-up; changes numbers slightly)")
    parser.add_argument("--log-every", type=int, default=200,
                        help="print step time + running losses every N steps (0 = off)")
    parser.add_argument("--resume", type=Path, help="run_dir/last_model.pt of an interrupted run")
    parser.add_argument("--overfit", action="store_true",
                        help="DEBUG: up to eight training slices used for BOTH train and val")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    config = json.loads((ROOT / "configs/pix2pix.json").read_text())
    if args.config:
        overrides = json.loads(args.config.read_text())
        unknown = set(overrides) - set(config)
        if unknown:
            parser.error(f"Unknown config keys: {sorted(unknown)}")
        config.update(overrides)
    for flag, key in (("epochs", "epochs"), ("batch_size", "batch_size"),
                      ("lambda_l1", "lambda_l1"), ("ssim_weight", "ssim_weight"),
                      ("tumour_weight", "tumour_weight")):
        if getattr(args, flag) is not None:
            config[key] = getattr(args, flag)
    if args.amp:
        config["amp"] = True
    config["debug_overfit"] = args.overfit
    if min(config["epochs"], config["batch_size"], config["cpu_threads"]) < 1:
        parser.error("epochs, batch_size, cpu_threads must be positive")
    if min(config["lr_g"], config["lr_d"], config["grad_clip"]) <= 0:
        parser.error("Learning rates and grad_clip must be positive")
    if min(config["lambda_l1"], config["ssim_weight"], config["tumour_weight"]) < 0:
        parser.error("lambda_l1, ssim_weight, tumour_weight must be >= 0")
    if config["gan_mode"] not in ("vanilla", "lsgan"):
        parser.error("gan_mode must be vanilla or lsgan")
    if config["output_activation"] not in ("identity", "sigmoid"):
        parser.error("output_activation must be identity or sigmoid (data are in [0,1])")
    if config["input_mode"] not in ("all", "t2_only"):
        parser.error("input_mode must be all or t2_only")
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    device_name = (("cuda" if torch.cuda.is_available() else "cpu")
                   if args.device == "auto" else args.device)
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use CPU for checks or a GPU runtime for training")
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
    generator_rng = torch.Generator().manual_seed(config["seed"])
    pin = device.type == "cuda"
    train_loader = DataLoader(datasets[0], batch_size=config["batch_size"], shuffle=True,
                              generator=generator_rng, num_workers=config["num_workers"],
                              pin_memory=pin)
    val_loader = DataLoader(datasets[1], batch_size=config["batch_size"], shuffle=False,
                            num_workers=config["num_workers"], pin_memory=pin)

    model_config = {"in_channels": 3, "out_channels": 1, "features": config["features"],
                    "output_activation": config["output_activation"]}
    disc_config = {"in_channels": 4, "base": config["d_base"], "n_layers": config["d_layers"]}
    generator = UNet2D(**model_config).to(device)
    discriminator = PatchDiscriminator(**disc_config).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=config["lr_g"],
                             betas=tuple(config["betas"]), weight_decay=config["weight_decay"])
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=config["lr_d"],
                             betas=tuple(config["betas"]), weight_decay=config["weight_decay"])
    use_amp = bool(config["amp"]) and device.type == "cuda"
    config["amp"] = use_amp  # record the effective setting, so --resume compares like with like
    scalers = (torch.amp.GradScaler("cuda", enabled=use_amp),
               torch.amp.GradScaler("cuda", enabled=use_amp))
    # Validation always reports plain masked L1 so val_loss is comparable across all runs.
    eval_config = {"ssim_weight": 0.0, "input_mode": config["input_mode"]}

    start, best, bad_epochs = 1, -float("inf"), 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        changed = [k for k in config if k != "epochs" and config[k] != checkpoint["config"].get(k)]
        if changed or source_info.get("manifest_sha256") != checkpoint["source"].get("manifest_sha256"):
            parser.error(f"Resume config/data differs: {changed}. Start a new run for an experiment")
        run_dir = args.resume.resolve().parent
        if args.resume.resolve() != (run_dir / "last_model.pt").resolve():
            parser.error("Resume from last_model.pt to keep logs consistent")
        if args.run_dir and args.run_dir.resolve() != run_dir:
            parser.error("Resume appends to the original run directory; omit --run-dir")
        generator.load_state_dict(checkpoint["model_state_dict"])
        discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
        opt_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
        opt_d.load_state_dict(checkpoint["optimizer_d_state_dict"])
        start, best, bad_epochs = (checkpoint["epoch"] + 1, checkpoint["best_val_ssim"],
                                   checkpoint["bad_epochs"])
        with (run_dir / "training_log.csv").open(encoding="utf-8") as file:
            logged = list(csv.DictReader(file))
        if not logged or int(logged[-1]["epoch"]) != checkpoint["epoch"]:
            parser.error("Log/checkpoint epoch mismatch; preserve this run and start a new one")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        prefix = "SYNTHETIC" if source_info["data_kind"] == "synthetic_fixture" else "MRI_P2P"
        if args.overfit:
            prefix += "_DEBUG_OVERFIT"
        run_dir = (args.run_dir or ROOT / "runs" / f"{prefix}_{stamp}").resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "figures").mkdir()
        write_json(run_dir / "config.json", {"config": config, "source": source_info,
                                            "model": model_config, "discriminator": disc_config})
        if args.manifest:
            (run_dir / "manifest.json").write_bytes(args.manifest.read_bytes())
        record_environment(run_dir, ROOT, device)
        shutil.copy2(Path(__file__).resolve(), run_dir / "source_snapshot" / "train_pix2pix.py")
        shutil.copy2(ROOT / "configs/pix2pix.json", run_dir / "source_snapshot" / "pix2pix.json")
    if start > config["epochs"]:
        parser.error(f"Already completed epoch {start - 1}; increase --epochs to resume")

    print(f"Mode: {source_info['data_kind']} | debug_overfit={args.overfit} | Device: {device}")
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,} | "
          f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    print(f"Train slices: {len(datasets[0])} | Val slices: {len(datasets[1])}")
    print(f"lambda_l1={config['lambda_l1']} ssim_weight={config['ssim_weight']} "
          f"tumour_weight={config['tumour_weight']} gan_mode={config['gan_mode']} amp={use_amp}")
    print(f"Run directory: {run_dir}", flush=True)

    fields = ["epoch", "train_loss", "g_adv", "d_loss", "d_real", "d_fake", "val_loss",
              "val_mae", "val_mse", "val_psnr", "val_ssim", "lr", "epoch_seconds"]
    with (run_dir / "training_log.csv").open("a" if args.resume else "w", newline="",
                                             encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not args.resume:
            writer.writeheader()
        for epoch in range(start, config["epochs"] + 1):
            beginning = time.perf_counter()
            generator_rng.manual_seed(config["seed"] + epoch)  # same shuffle after a resume
            stats = train_epoch(generator, discriminator, train_loader, opt_g, opt_d,
                                scalers, device, config, args.log_every)
            val_loss, metrics = evaluate(generator, val_loader, device, eval_config)
            summary = metrics.summary()
            score = summary["ssim_brain_windows"]["mean"]
            row = dict(epoch=epoch, train_loss=stats["rec"], g_adv=stats["adv"],
                       d_loss=stats["d"], d_real=stats["d_real"], d_fake=stats["d_fake"],
                       val_loss=val_loss, val_mae=summary["mae_brain"]["mean"],
                       val_mse=summary["mse_brain"]["mean"],
                       val_psnr=summary["psnr_brain"]["mean"], val_ssim=score,
                       lr=opt_g.param_groups[0]["lr"],
                       epoch_seconds=time.perf_counter() - beginning)
            improved = score > best
            best, bad_epochs = (score, 0) if improved else (best, bad_epochs + 1)
            writer.writerow(row)
            file.flush()
            checkpoint = {"epoch": epoch, "model_config": model_config, "config": config,
                          "source": source_info, "best_val_ssim": best, "bad_epochs": bad_epochs,
                          "model_state_dict": generator.state_dict(),
                          "discriminator_config": disc_config,
                          "discriminator_state_dict": discriminator.state_dict(),
                          "optimizer_g_state_dict": opt_g.state_dict(),
                          "optimizer_d_state_dict": opt_d.state_dict()}
            save_checkpoint(run_dir / "last_model.pt", checkpoint)
            if improved:
                save_checkpoint(run_dir / "best_model.pt", checkpoint)
                write_json(run_dir / "best_validation.json", {"epoch": epoch, "metrics": summary})
                try:
                    save_preview(run_dir / "figures" / f"best_validation_epoch_{epoch:03d}.png",
                                 generator, datasets[1], device, config["input_mode"])
                except OSError as exc:
                    import matplotlib.pyplot as plt
                    plt.close("all")
                    print(f"Preview save failed; training continues: {exc}", flush=True)
            print(f"Epoch {epoch:03d} | L1={stats['rec']:.4f} | D={stats['d']:.3f} "
                  f"(real {stats['d_real']:.2f} / fake {stats['d_fake']:.2f}) | "
                  f"val L1={val_loss:.4f} | SSIM={score:.4f} | {row['epoch_seconds']:.0f}s" +
                  (" | best saved" if improved else ""), flush=True)
            if config["patience"] and bad_epochs >= config["patience"]:
                print("Early stopping: validation SSIM did not improve.")
                break
    plot_history(run_dir)
    write_json(run_dir / "handoff.json", {
        "run_name": run_dir.name, "completed_epoch": epoch, "best_validation_ssim": best,
        "model_config": model_config, "discriminator_config": disc_config,
        "training_config": config, "manifest_sha256": source_info.get("manifest_sha256"),
        "input_order": ["t1n", "t1c", "t2w"], "intensity_range": [0, 1]})
    print(f"Done. Best validation SSIM: {best:.5f}. Synthetic/debug scores are NOT MRI results.")


if __name__ == "__main__":
    main()
