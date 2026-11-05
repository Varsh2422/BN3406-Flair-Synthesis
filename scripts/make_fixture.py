"""Generate tiny fake .npy case files to test the real-data adapter without MRI."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SyntheticSlices
from src.utils import write_json


def make_fixture(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"version": 1, "data_kind": "synthetic_fixture",
                "modality_order": ["t1n", "t1c", "t2w"],
                "intensity_range": [0, 1],
                "preprocessing": "SYNTHETIC SOFTWARE FIXTURE. No patients, MRI, or tumour labels.",
                "splits": {}}
    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        dataset = SyntheticSlices(split, count=count, size=32)
        manifest["splits"][split] = []
        for start in range(0, count, 4):
            samples = [dataset[i] for i in range(start, start+4)]
            case_id = samples[0]["case_id"]
            record = {"patient_id": case_id, "case_id": case_id,
                      "num_slices": 4, "original_z": list(range(4))}
            for key in ("x", "y", "brain_mask"):
                name = f"{case_id}_{key}.npy"
                np.save(output/name, np.stack([sample[key].numpy() for sample in samples]))
                record[key] = name
            manifest["splits"][split].append(record)
    write_json(output / "manifest.json", manifest)
    return output / "manifest.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/software_fixture"))
    args = parser.parse_args()
    print(make_fixture(args.output).resolve())
