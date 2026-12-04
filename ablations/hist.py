# Real intensity histograms (after normalisation) for the first training case + a 40-case summary.
import json, csv, glob, numpy as np
from pathlib import Path
man = [p for p in Path("bundle").rglob("manifest.json") if (p.parent / "train").is_dir()][0]
recs = json.loads(man.read_text())["splits"]["train"]
names = ["t1n", "t1c", "t2w", "t2f"]
rows = []
def add(tag, x, y, m):
    m = m[:, 0] > 0
    for c, name in enumerate(names):
        v = (x[:, c] if c < 3 else y[:, 0])[m]
        cnt, edges = np.histogram(v, bins=100, range=(0, 1))
        for i in range(100):
            rows.append([tag, name, round(edges[i], 3), round(edges[i+1], 3), int(cnt[i])])
for k, r in enumerate(recs[:40]):
    x = np.load(man.parent / r["x"], mmap_mode="r"); y = np.load(man.parent / r["y"], mmap_mode="r")
    m = np.load(man.parent / r["brain_mask"], mmap_mode="r")
    if k == 0: add(r["case_id"], x, y, m); first = r["case_id"]
    add("first40", x, y, m)
with open("results/hist_normalised.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["set", "modality", "bin_left", "bin_right", "count"]); w.writerows(rows)
print("Saved results/hist_normalised.csv  (first case:", first, ")")
