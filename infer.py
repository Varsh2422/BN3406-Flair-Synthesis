"""Evaluate a frozen checkpoint. Default: validation; request --split test once frozen."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import PreparedSlices, SyntheticSlices, sha256
from src.engine import evaluate
from src.models.unet import UNet2D
from src.utils import save_preview, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, help="Optional relocated copy of the SAME manifest")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config, source = checkpoint["config"], checkpoint["source"]
    if config["debug_overfit"]:
        parser.error("DEBUG_OVERFIT checkpoints are not eligible for held-out evaluation")
    torch.set_num_threads(config["cpu_threads"])
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device(device_name)
    if source["mode"] == "synthetic":
        if args.manifest:
            parser.error("A synthetic checkpoint cannot be evaluated as an MRI checkpoint")
        index = {"val": 1, "test": 2}[args.split]
        dataset = SyntheticSlices(args.split, config["synthetic_counts"][index],
                                  config["synthetic_size"], config["seed"])
        records = []
        for i in range(0, len(dataset), 4):
            sample = dataset[i]
            n = min(4, len(dataset)-i)
            records.append({"case_id": sample["case_id"], "patient_id": sample["patient_id"],
                            "num_slices": n, "original_z": list(range(n))})
    else:
        manifest_path = args.manifest or Path(source["manifest_path"])
        if sha256(manifest_path) != source["manifest_sha256"]:
            parser.error("Manifest differs from training. Use the exact frozen split/preprocessing manifest")
        dataset = PreparedSlices(manifest_path, args.split)
        records = dataset.records
    args.output.mkdir(parents=True, exist_ok=False)
    model = UNet2D(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    specifications = {record["case_id"]: record for record in records}
    arrays = {}

    def save_batch(batch, predictions):
        if not args.save_predictions:
            return
        directory = args.output / "predictions"
        directory.mkdir(exist_ok=True)
        for i, case_id in enumerate(batch["case_id"]):
            if case_id not in arrays:
                arrays[case_id] = np.lib.format.open_memmap(
                    directory / f"{case_id}.npy", mode="w+", dtype=np.float32,
                    shape=(specifications[case_id]["num_slices"], *predictions.shape[1:]))
            arrays[case_id][int(batch["slice_index"][i])] = predictions[i].numpy()

    loss, metrics = evaluate(model, loader, device, config, on_batch=save_batch)
    for array in arrays.values():
        array.flush()
    write_csv(args.output / "patient_metrics.csv", metrics.rows())
    write_json(args.output / "summary.json", {
        "mode": source["mode"], "data_kind": source["data_kind"],
        "split": args.split, "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": checkpoint["epoch"], "manifest_sha256": source.get("manifest_sha256"),
        "evaluation_objective": loss, "metrics": metrics.summary(),
        "protocol": "RAW predictions; data_range=1; foreground pixels; complete 11x11 brain SSIM windows; patient macro mean; PSNR cap 120 dB",
    })
    write_json(args.output / "prediction_index.json", {"saved_predictions": args.save_predictions,
               "records": records, "warning": "Slice arrays in normalized units, NOT reconstructed NIfTI volumes"})
    save_preview(args.output / "example.png", model, dataset, device, config["input_mode"])
    print(json.dumps(metrics.summary(), indent=2))
    print(f"Saved evaluation: {args.output.resolve()}")
    if source["data_kind"] == "synthetic_fixture":
        print("SYNTHETIC CHECK ONLY: these scores are not MRI performance.")


if __name__ == "__main__":
    main()
