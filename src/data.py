"""Synthetic fixtures and an optional memory-mapped preprocessed-slice adapter."""
import bisect
import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path, required_splits=None, data_root=None):
    path = Path(path).resolve()
    root = Path(data_root).resolve() if data_root else path.parent
    required_splits = set(required_splits or ("train", "val", "test"))
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != 1:
        raise ValueError("Expected manifest version 1")
    if manifest.get("data_kind") not in ("brats", "synthetic_fixture"):
        raise ValueError("Set data_kind to brats or synthetic_fixture")
    if manifest.get("modality_order") != ["t1n", "t1c", "t2w"]:
        raise ValueError("Input channel order must be t1n, t1c, t2w")
    if manifest.get("intensity_range") != [0, 1]:
        raise ValueError("This package requires a documented [0,1] intensity convention")
    if not manifest.get("preprocessing"):
        raise ValueError("Record the preprocessing procedure in the manifest")
    patient_sets, case_ids, paths = {}, set(), set()
    for split in ("train", "val", "test"):
        records = manifest.get("splits", {}).get(split, [])
        if not records:
            raise ValueError(f"Missing or empty split: {split}")
        patient_sets[split] = set()
        for record in records:
            for key in ("patient_id", "case_id"):
                if not isinstance(record[key], str) or not re.fullmatch(r"[\w.-]+", record[key]):
                    raise ValueError(f"Invalid {key}")
            patient_sets[split].add(record["patient_id"])
            if record["case_id"] in case_ids:
                raise ValueError("A case appears more than once")
            case_ids.add(record["case_id"])
            if record["num_slices"] < 1 or len(record["original_z"]) != record["num_slices"]:
                raise ValueError("num_slices and original_z must agree")
            if len(set(record["original_z"])) != record["num_slices"]:
                raise ValueError("original_z contains duplicate slice indices")
            for key in ("x", "y", "brain_mask"):
                full_path = (root / record[key]).resolve()
                if split in required_splits and not full_path.is_file():
                    raise FileNotFoundError(full_path)
                if full_path in paths:
                    raise ValueError("A preprocessed array is reused by different records")
                paths.add(full_path)
            if split in required_splits and "seg" in record and not (root / record["seg"]).is_file():
                raise FileNotFoundError(record["seg"])
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = patient_sets[first] & patient_sets[second]
        if overlap:
            raise ValueError(f"Patient leakage between {first} and {second}: {sorted(overlap)}")
    return manifest


class SyntheticSlices(Dataset):
    """Simple known mapping; no claim to model MRI acquisition or pathology."""
    def __init__(self, split, count=24, size=64, seed=42):
        self.split, self.count, self.size, self.seed = split, count, size, seed
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, size),
                                torch.linspace(-1, 1, size), indexing="ij")
        self.mask = ((xx/0.82)**2 + (yy/0.92)**2 < 1).float()[None]

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        offset = {"train": 0, "val": 100000, "test": 200000}[self.split]
        generator = torch.Generator().manual_seed(self.seed + offset + index)
        x = torch.rand(3, self.size, self.size, generator=generator) * self.mask
        y = 0.2*x[:1] + 0.3*x[1:2] + 0.5*x[2:3]
        case_id = f"SYNTHETIC-{self.split}-{index//4:04d}"
        return {"x": x, "y": y, "brain_mask": self.mask.clone(),
                "seg": torch.full_like(y, -1, dtype=torch.int64),
                "patient_id": case_id, "case_id": case_id,
                "slice_index": index % 4, "original_z": index % 4}


class PreparedSlices(Dataset):
    """Read .npy slices; close() releases cached mappings (important on Windows).

    Cached arrays are private. Returned tensors always own copies, so their
    contents remain valid after mappings are closed or evicted.
    """
    def __init__(self, manifest_path, split, *, data_root=None, selected_split_only=False):
        self.path = Path(manifest_path).resolve()
        self.root = Path(data_root).resolve() if data_root else self.path.parent
        self.manifest = read_manifest(self.path, [split] if selected_split_only else None, self.root)
        self.records = self.manifest["splits"][split]
        self.ends, total = [], 0
        for record in self.records:
            total += record["num_slices"]
            self.ends.append(total)
        self.cache = OrderedDict()

    def __len__(self):
        return self.ends[-1]

    @staticmethod
    def _close_arrays(arrays):
        # np.load(..., mmap_mode='r') creates independently owned mappings here.
        # No memmap views are exposed by __getitem__; all output data is copied.
        for array in arrays.values():
            mapping = getattr(array, "_mmap", None)
            if mapping is not None and not mapping.closed:
                mapping.close()

    def close(self):
        """Release owned file mappings; safe to call repeatedly."""
        while self.cache:
            _, arrays = self.cache.popitem()
            self._close_arrays(arrays)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __getstate__(self):
        # Windows DataLoader workers must open their own file mappings.
        state = self.__dict__.copy()
        state["cache"] = OrderedDict()
        return state

    def _arrays(self, case_index):
        if case_index not in self.cache:
            record = self.records[case_index]
            arrays = {}
            try:
                for key in ("x", "y", "brain_mask", "seg"):
                    if key in record:
                        arrays[key] = np.load(self.root / record[key], mmap_mode="r", allow_pickle=False)
                s = record["num_slices"]
                if arrays["x"].ndim != 4 or arrays["x"].shape[:2] != (s, 3):
                    raise ValueError("x must have shape (S,3,H,W)")
                expected = (s, 1, *arrays["x"].shape[-2:])
                if any(arrays[key].shape != expected for key in arrays if key != "x"):
                    raise ValueError("y, brain_mask, and optional seg must have shape (S,1,H,W)")
            except Exception:
                self._close_arrays(arrays)
                raise
            self.cache[case_index] = arrays
            if len(self.cache) > 8:
                _, evicted = self.cache.popitem(last=False)
                self._close_arrays(evicted)
        self.cache.move_to_end(case_index)
        return self.cache[case_index]

    def __getitem__(self, index):
        case_index = bisect.bisect_right(self.ends, index)
        start = 0 if case_index == 0 else self.ends[case_index-1]
        z = index - start
        record, arrays = self.records[case_index], self._arrays(case_index)
        tensors = {key: torch.from_numpy(np.array(arrays[key][z], dtype=np.float32, copy=True))
                   for key in ("x", "y", "brain_mask")}
        for key, value in tensors.items():
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite {key} in {record['case_id']}")
            if value.min().item() < -1e-5 or value.max().item() > 1+1e-5:
                raise ValueError(f"{key} outside [0,1] in {record['case_id']}")
        mask = tensors["brain_mask"]
        if not torch.all((mask == 0) | (mask == 1)) or mask.sum() == 0:
            raise ValueError("brain_mask must be binary and nonempty")
        if "seg" in arrays:
            labels = arrays["seg"][z]
            if not np.isfinite(labels).all() or (labels < 0).any() or not np.equal(labels, np.floor(labels)).all():
                raise ValueError("Segmentation labels must be finite nonnegative integers")
        tensors["seg"] = (torch.from_numpy(np.array(arrays["seg"][z], dtype=np.int64, copy=True))
                          if "seg" in arrays else torch.full_like(mask, -1, dtype=torch.int64))
        tensors.update(patient_id=record["patient_id"], case_id=record["case_id"],
                       slice_index=z, original_z=record["original_z"][z])
        return tensors


def paired_flips(batch):
    """Training only; one shared spatial transformation per paired example."""
    result = dict(batch)
    for key in ("x", "y", "brain_mask", "seg"):
        result[key] = batch[key].clone()
    for i in range(batch["x"].shape[0]):
        dims = [axis for axis in (-2, -1) if torch.rand(()).item() < 0.5]
        if dims:
            for key in ("x", "y", "brain_mask", "seg"):
                result[key][i] = torch.flip(result[key][i], dims)
    return result
