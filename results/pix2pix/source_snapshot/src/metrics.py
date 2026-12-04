"""Fixed-range foreground metrics. See docs/DATA_CONTRACT.md for definitions."""
import math
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F


def masked_l1(prediction, target, mask):
    count = mask.sum()
    if count.item() <= 0:
        raise ValueError("Empty brain mask")
    return ((prediction - target).abs() * mask).sum() / count


def ssim_maps(prediction, target, mask):
    """11x11 Gaussian SSIM; retain only windows entirely within brain."""
    p, t, m = prediction.float(), target.float(), mask.float()
    if min(p.shape[-2:]) < 11:
        raise ValueError("SSIM requires images at least 11x11")
    axis = torch.arange(11, device=p.device, dtype=p.dtype) - 5
    g = torch.exp(-(axis ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :])[None, None]
    b = p.shape[0]
    moments = F.conv2d(torch.cat([p, t, p*p, t*t, p*t], dim=0), kernel)
    up, ut, ep2, et2, ept = moments.split(b, dim=0)
    vp = (ep2 - up*up).clamp_min(0)
    vt = (et2 - ut*ut).clamp_min(0)
    covariance = ept - up*ut
    c1, c2 = 0.01 ** 2, 0.03 ** 2  # fixed data_range = 1
    values = ((2*up*ut + c1) * (2*covariance + c2)) / (
        (up*up + ut*ut + c1) * (vp + vt + c2)
    )
    valid = (F.avg_pool2d(m, 11, stride=1) >= 1 - 1e-6).float()
    return values, valid


def synthesis_loss(prediction, target, mask, ssim_weight=0.0):
    loss = masked_l1(prediction.float(), target.float(), mask.float())
    if ssim_weight:
        values, valid = ssim_maps(prediction, target, mask)
        if valid.sum().item() == 0:
            raise ValueError("No complete brain windows for SSIM loss")
        loss = loss + ssim_weight * (1 - (values * valid).sum() / valid.sum())
    return loss


class PatientMetrics:
    """Pool pixels/windows within patient, then weight each patient equally."""
    def __init__(self):
        self.totals = defaultdict(lambda: np.zeros(6, dtype=np.float64))

    @torch.no_grad()
    def update(self, prediction, target, mask, patient_ids):
        p, t, m = prediction.float(), target.float(), mask.float()
        values, valid = ssim_maps(p, t, m)
        difference = p - t
        dims = (1, 2, 3)
        stats = torch.stack([
            (difference.abs() * m).sum(dims),
            (difference.square() * m).sum(dims),
            m.sum(dims),
            (values * valid).sum(dims),
            valid.sum(dims),
            (((p < 0) | (p > 1)).float() * m).sum(dims),
        ], dim=1).double().cpu().numpy()
        if not np.isfinite(stats).all():
            raise ValueError("Non-finite predictions or metrics")
        for patient_id, row in zip(patient_ids, stats):
            self.totals[str(patient_id)] += row

    def rows(self):
        rows = []
        for patient_id, (ae, se, n, ss, nw, outside) in sorted(self.totals.items()):
            if n == 0 or nw == 0:
                raise ValueError(f"No brain pixels or complete SSIM windows for {patient_id}")
            mse = se / n
            rows.append({
                "patient_id": patient_id,
                "mae_brain": float(ae/n), "mse_brain": float(mse),
                # Numerical cap: an exact match is recorded as 120 dB.
                "psnr_brain": float(-10 * math.log10(max(mse, 1e-12))),
                "ssim_brain_windows": float(ss/nw),
                "out_of_range_fraction": float(outside/n),
                "brain_pixels": int(n), "ssim_windows": int(nw),
            })
        return rows

    def summary(self):
        rows = self.rows()
        if not rows:
            raise ValueError("No patients were evaluated")
        result = {"n_patients": len(rows)}
        for key in ("mae_brain", "mse_brain", "psnr_brain", "ssim_brain_windows",
                    "out_of_range_fraction"):
            values = np.array([row[key] for row in rows])
            result[key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
        return result
