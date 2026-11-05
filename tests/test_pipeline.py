"""Data-free software checks; not scientific model validation."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.make_fixture import make_fixture
from src.data import PreparedSlices, SyntheticSlices, paired_flips, read_manifest
from src.metrics import PatientMetrics, masked_l1, ssim_maps, synthesis_loss
from src.models.unet import UNet2D

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class PipelineTests(unittest.TestCase):
    def test_model_shapes_gradients_and_parameter_count(self):
        model = UNet2D()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 7760097)
        prediction = model(torch.rand(1, 3, 33, 35))
        self.assertEqual(tuple(prediction.shape), (1, 1, 33, 35))
        prediction.mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_paired_augmentation_preserves_relationship(self):
        batch = next(iter(DataLoader(SyntheticSlices("train", 4, 32), batch_size=4)))
        result = paired_flips(batch)
        expected = .2*result["x"][:, :1] + .3*result["x"][:, 1:2] + .5*result["x"][:, 2:3]
        torch.testing.assert_close(result["y"], expected)
        self.assertTrue(torch.all(result["x"] * (1-result["brain_mask"]) == 0))

    def test_foreground_metrics_ignore_background(self):
        batch = next(iter(DataLoader(SyntheticSlices("val", 1, 32), batch_size=1)))
        prediction = batch["y"] + (1-batch["brain_mask"]) * 10
        self.assertEqual(masked_l1(prediction, batch["y"], batch["brain_mask"]).item(), 0)
        metrics = PatientMetrics()
        metrics.update(prediction, batch["y"], batch["brain_mask"], batch["patient_id"])
        row = metrics.rows()[0]
        self.assertEqual(row["mse_brain"], 0)
        self.assertEqual(row["psnr_brain"], 120)
        self.assertAlmostEqual(row["ssim_brain_windows"], 1, places=5)

    def test_patient_aggregation_is_not_slice_weighted(self):
        metrics = PatientMetrics()
        target = torch.zeros(4, 1, 16, 16)
        prediction = torch.tensor([.1, .3, .3, .3])[:, None, None, None].expand_as(target)
        metrics.update(prediction, target, torch.ones_like(target), ["A", "B", "B", "B"])
        self.assertAlmostEqual(metrics.summary()["mae_brain"]["mean"], .2, places=5)
        self.assertEqual(metrics.summary()["n_patients"], 2)

    def test_empty_mask_fails(self):
        with self.assertRaises(ValueError):
            masked_l1(torch.zeros(1,1,16,16), torch.zeros(1,1,16,16), torch.zeros(1,1,16,16))

    def test_ssim_loss_has_finite_gradients(self):
        prediction = torch.rand(2,1,32,32, requires_grad=True)
        loss = synthesis_loss(prediction, torch.rand_like(prediction), torch.ones_like(prediction), .2)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_ssim_against_optional_scikit_image_reference(self):
        try:
            from skimage.metrics import structural_similarity
        except ImportError:
            self.skipTest("Optional reference check: install scikit-image")
        rng = np.random.default_rng(7)
        target = rng.random((32,32), dtype=np.float32)
        prediction = target*.8 + .05
        a, b = torch.tensor(prediction)[None,None], torch.tensor(target)[None,None]
        values, valid = ssim_maps(a, b, torch.ones_like(a))
        actual = (values*valid).sum().item()/valid.sum().item()
        expected = structural_similarity(target, prediction, data_range=1,
                                         gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
        self.assertAlmostEqual(actual, expected, places=5)

    def test_prepared_adapter_and_leakage_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = make_fixture(Path(directory)/"fixture")
            # Close mappings BEFORE TemporaryDirectory attempts to delete files.
            with PreparedSlices(path, "train") as dataset:
                self.assertEqual(len(dataset), 8)
                self.assertEqual(tuple(dataset[7]["x"].shape), (3,32,32))
                np.testing.assert_allclose(dataset[7]["y"].numpy(),
                    .2*dataset[7]["x"][:1].numpy()+.3*dataset[7]["x"][1:2].numpy()+.5*dataset[7]["x"][2:3].numpy())
            manifest = json.loads(path.read_text())
            manifest["splits"]["val"][0]["patient_id"] = manifest["splits"]["train"][0]["patient_id"]
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Patient leakage"):
                read_manifest(path)

    def test_dataset_closes_mappings_and_keeps_returned_tensors_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = make_fixture(Path(directory)/"fixture")
            with PreparedSlices(path, "train") as dataset:
                sample = dataset[0]
                mappings = [array._mmap for array in dataset.cache[0].values()]
                expected = sample["x"].clone()
                self.assertTrue(all(not mapping.closed for mapping in mappings))
            self.assertTrue(all(mapping.closed for mapping in mappings))
            self.assertEqual(len(dataset.cache), 0)
            torch.testing.assert_close(sample["x"], expected)
            dataset.close()  # Explicit repeated cleanup is harmless.

    def run_script(self, *arguments):
        result = subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_resume_matches_uninterrupted_cpu_run(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            common = ["train.py", "--synthetic", "--config", ROOT/"configs/smoke.json", "--device", "cpu"]
            self.run_script(*common, "--epochs", 2, "--run-dir", directory/"full")
            self.run_script(*common, "--epochs", 1, "--run-dir", directory/"resumed")
            self.run_script(*common, "--epochs", 2, "--resume", directory/"resumed/last_model.pt")
            a = torch.load(directory/"full/last_model.pt", weights_only=True, map_location="cpu")
            b = torch.load(directory/"resumed/last_model.pt", weights_only=True, map_location="cpu")
            for key in a["model_state_dict"]:
                self.assertTrue(torch.equal(a["model_state_dict"][key], b["model_state_dict"][key]), key)
            with (directory/"resumed/training_log.csv").open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 2)

    def test_file_adapter_training_and_prediction_export(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            manifest = make_fixture(directory/"fixture")
            self.run_script("train.py", "--manifest", manifest, "--config", ROOT/"configs/smoke.json",
                            "--epochs", 1, "--device", "cpu", "--run-dir", directory/"run")
            self.run_script("infer.py", "--checkpoint", directory/"run/best_model.pt", "--manifest", manifest,
                            "--split", "test", "--output", directory/"evaluation", "--device", "cpu", "--save-predictions")
            summary = json.loads((directory/"evaluation/summary.json").read_text())
            self.assertEqual(summary["metrics"]["n_patients"], 1)
            predictions = list((directory/"evaluation/predictions").glob("*.npy"))
            self.assertEqual(len(predictions), 1)
            self.assertEqual(np.load(predictions[0]).shape, (4,1,32,32))


if __name__ == "__main__":
    unittest.main()
