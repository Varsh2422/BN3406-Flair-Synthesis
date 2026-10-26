"""Train the baseline U-Net using synthetic data to check the pipeline."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.unet import UNet2D


def make_synthetic_dataset(num_samples, image_size, seed):
    """Create reproducible input/target pairs with a learnable relationship."""
    generator = torch.Generator().manual_seed(seed)

    inputs = torch.rand(
        num_samples, 3, image_size, image_size,
        generator=generator,
    )

    # Synthetic target only — this is NOT a simulation of real FLAIR.
    targets = (
        0.2 * inputs[:, 0:1]
        + 0.3 * inputs[:, 1:2]
        + 0.5 * inputs[:, 2:3]
    )

    return TensorDataset(inputs, targets)


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(inputs)
        loss = loss_fn(predictions, targets)

        if not torch.isfinite(loss).item():
            raise RuntimeError("Training loss became NaN or infinity.")

        loss.backward()
        optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        predictions = model(inputs)
        loss = loss_fn(predictions, targets)

        if not torch.isfinite(loss).item():
            raise RuntimeError("Validation loss became NaN or infinity.")

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run a pipeline check using generated data.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not args.synthetic:
        parser.error(
            "Real MRI loading is not connected yet. Use --synthetic."
        )

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Epochs, batch size, and learning rate must be positive.")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Each run gets its own folder.
    project_root = Path(__file__).resolve().parent
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = (
        project_root / "results" / "unet_baseline"
        / f"synthetic_{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    model_config = {
        "in_channels": 3,
        "out_channels": 1,
        "features": [32, 64, 128, 256],
        "output_activation": "identity",
    }

    config = {
        **vars(args),
        "data_mode": "synthetic",
        "image_size": 64,
        "train_samples": 24,
        "val_samples": 8,
        "device": str(device),
        "loss": "L1",
        "checkpoint_metric": "val_l1",
        "model": model_config,
    }

    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    # Separate generated examples for training and validation.
    train_dataset = make_synthetic_dataset(
        config["train_samples"],
        config["image_size"],
        seed=args.seed,
    )
    val_dataset = make_synthetic_dataset(
        config["val_samples"],
        config["image_size"],
        seed=args.seed + 1,
    )

    shuffle_generator = torch.Generator().manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=shuffle_generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = UNet2D(**model_config).to(device)
    loss_fn = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")

    print("SYNTHETIC DATA CHECK — not real MRI training")
    print(f"Device: {device}")
    print(f"Training examples: {len(train_dataset)}")
    print(f"Validation examples: {len(val_dataset)}")
    print(f"Results folder: {run_dir}", flush=True)

    with (run_dir / "training_log.csv").open(
        "w", newline="", encoding="utf-8"
    ) as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_l1", "val_l1", "learning_rate"])

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model, train_loader, optimizer, loss_fn, device
            )
            val_loss = validate(
                model, val_loader, loss_fn, device
            )

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss

            writer.writerow([
                epoch,
                train_loss,
                val_loss,
                optimizer.param_groups[0]["lr"],
            ])
            log_file.flush()

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_l1": train_loss,
                "val_l1": val_loss,
                "best_val_l1": best_val_loss,
                "config": config,
            }

            torch.save(checkpoint, run_dir / "last_model.pt")

            if improved:
                torch.save(checkpoint, run_dir / "best_model.pt")

            message = (
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"Train L1: {train_loss:.6f} | "
                f"Val L1: {val_loss:.6f}"
            )
            if improved:
                message += " | Saved best model"

            print(message, flush=True)

    print(f"\nFinished. Best validation L1: {best_val_loss:.6f}")
    print(f"Saved files: {run_dir}")


if __name__ == "__main__":
    main()