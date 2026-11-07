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


def full_image_ssim_map(prediction, target):
    """Same moments as baseline SSIM, with replicated edge padding (one value/pixel).

    This is an evaluation-only definition. Baseline valid-window SSIM is unchanged.
    """
    p = F.pad(prediction.float(), (5, 5, 5, 5), mode="replicate")
    t = F.pad(target.float(), (5, 5, 5, 5), mode="replicate")
    return ssim_maps(p, t, torch.ones_like(p))[0]


EVALUATION_METRICS = ("mae_full", "mse_full", "psnr_full", "ssim_full", "mae_brain",
                      "mse_brain", "psnr_brain", "ssim_brain_windows",
                      "mae_whole_tumour", "mae_ed", "out_of_range_fraction")


class EvaluationMetrics:
    """Patient-pooled evaluation; missing annotations never become zero error.

    A partially annotated patient has ROI values over annotated slices only,
    with explicit coverage counts/status. Comparisons require matching coverage.
    """
    def __init__(self, whole_tumour_labels=(), ed_labels=()):
        self.whole = tuple(whole_tumour_labels)
        self.ed = tuple(ed_labels)
        if bool(self.whole) != bool(self.ed) or not set(self.ed) <= set(self.whole):
            raise ValueError("ED labels must be a nonempty subset of whole-tumour labels")
        self.totals = defaultdict(lambda: defaultdict(float))

    @torch.no_grad()
    def update(self, prediction, target, mask, patient_ids, seg=None):
        p, t, m = prediction.float(), target.float(), mask.float()
        if p.shape != t.shape or m.shape != t.shape or t.ndim != 4 or t.shape[1] != 1:
            raise ValueError("Prediction, reference and mask must align as (B,1,H,W)")
        if len(patient_ids) != len(p) or min(p.shape[-2:]) < 11:
            raise ValueError("Patient IDs must match batch; SSIM needs at least 11x11")
        if not all(torch.isfinite(a).all() for a in (p, t, m)):
            raise ValueError("Non-finite inputs")
        if (t < 0).any() or (t > 1).any() or not ((m == 0) | (m == 1)).all():
            raise ValueError("Target must be [0,1] and brain mask binary")
        if seg is None:
            seg = torch.full_like(t, -1)
        if seg.shape != t.shape or not torch.isfinite(seg).all() or not (seg == seg.round()).all():
            raise ValueError("Segmentation must contain aligned integer labels")
        if (seg < -1).any():
            raise ValueError("Only -1 is allowed as missing annotation sentinel")
        values, valid = ssim_maps(p, t, m)
        full = full_image_ssim_map(p, t)
        diff = (p-t).double()
        for i, patient in enumerate(patient_ids):
            row = self.totals[str(patient)]
            row['slices'] += 1
            row['full_pixels'] += t[i].numel()
            row['full_ae'] += diff[i].abs().sum().item()
            row['full_se'] += diff[i].square().sum().item()
            row['full_ss'] += full[i].double().sum().item()
            row['brain_pixels'] += m[i].sum().item()
            row['brain_ae'] += (diff[i].abs()*m[i]).sum().item()
            row['brain_se'] += (diff[i].square()*m[i]).sum().item()
            row['ssim_windows'] += valid[i].sum().item()
            row['brain_ss'] += (values[i].double()*valid[i]).sum().item()
            row['outside'] += (((p[i]<0)|(p[i]>1))*m[i]).sum().item()
            missing = seg[i] == -1
            if missing.any() and not missing.all():
                raise ValueError("Annotation must be present or missing for the entire slice")
            annotated = not missing.all().item()
            row['annotated_slices'] += int(annotated)
            if annotated and self.whole:
                for region, labels in [('whole_tumour', self.whole), ('ed', self.ed)]:
                    roi = torch.zeros_like(seg[i], dtype=torch.bool)
                    for label in labels:
                        roi |= seg[i] == label
                    row[region+'_pixels'] += roi.sum().item()
                    row[region+'_ae'] += diff[i].abs()[roi].sum().item()

    def rows(self):
        result = []
        for patient, s in sorted(self.totals.items()):
            r = {'patient_id': patient, 'slices': int(s['slices'])}
            for region in ('full', 'brain'):
                n = s[region+'_pixels']
                mse = s[region+'_se']/n if n else None
                r.update({f'mae_{region}': s[region+'_ae']/n if n else None,
                          f'mse_{region}': mse,
                          f'psnr_{region}': -10*math.log10(max(mse, 1e-12)) if n else None,
                          region+'_pixels': int(n)})
            r['ssim_full'] = s['full_ss']/s['full_pixels']
            r['full_ssim_windows'] = int(s['full_pixels'])
            r['ssim_brain_windows'] = s['brain_ss']/s['ssim_windows'] if s['ssim_windows'] else None
            r['ssim_windows'] = int(s['ssim_windows'])
            r['out_of_range_fraction'] = s['outside']/s['brain_pixels'] if s['brain_pixels'] else None
            r['annotated_slices'] = int(s['annotated_slices'])
            r['missing_annotation_slices'] = int(s['slices']-s['annotated_slices'])
            for region in ('whole_tumour', 'ed'):
                n = s[region+'_pixels']
                r[region+'_pixels'] = int(n) if self.whole else None
                r['mae_'+region] = s[region+'_ae']/n if n else None
                r[region+'_status'] = ('unverified_labels' if not self.whole else
                    'missing_annotation' if not s['annotated_slices'] else
                    'partial_annotation' if s['annotated_slices'] < s['slices'] else
                    'present' if n else 'absent')
            result.append(r)
        return result


def evaluation_summary(rows):
    """Equal patient weights; sample SD is unavailable for fewer than two patients."""
    result = []
    for name in EVALUATION_METRICS:
        values = [r[name] for r in rows if r[name] is not None]
        result.append({'metric': name, 'mean': float(np.mean(values)) if values else None,
                       'sample_sd': float(np.std(values, ddof=1)) if len(values)>1 else None,
                       'eligible_patients': len(values), 'total_patients': len(rows)})
    return result
