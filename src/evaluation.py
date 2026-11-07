"""Evaluation orchestration helpers; training metrics and model code stay independent."""
import csv
import importlib
import json
import platform
import re
from pathlib import Path

import numpy as np
import torch

from .data import PreparedSlices, sha256
from .metrics import EVALUATION_METRICS
from .models import UNet2D


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def export_csv(path, rows, fields=None):
    with Path(path).open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class EvaluationSlices(PreparedSlices):
    """Optional annotation sidecar adds masks without changing the frozen manifest."""
    def __init__(self, manifest, split, data_root=None, annotations=None):
        super().__init__(manifest, split, data_root=data_root, selected_split_only=True)
        self.annotation_path = Path(annotations).resolve() if annotations else None
        self.annotation = read_json(annotations) if annotations else {}
        self.labels = self.annotation.get('labels', {})
        if self.annotation:
            if self.annotation.get('manifest_sha256') != sha256(manifest):
                raise ValueError('Annotation sidecar must identify the exact frozen manifest hash')
            whole, ed, allowed = (self.labels.get(k, []) for k in ('whole_tumour', 'ed', 'allowed'))
            if (not whole or not ed or not set(ed) <= set(whole) or
                not set(whole) <= set(allowed) or 0 in whole or 0 not in allowed or
                any(type(v) is not int or v < 0 for v in allowed + whole + ed) or
                not self.labels.get('source')):
                raise ValueError('Provide documented integer labels: allowed, whole_tumour, ed, source')
            records = {r['case_id']: r for group in self.manifest['splits'].values() for r in group}
            for case, ann in self.annotation.get('records', {}).items():
                if case not in records or ann.get('original_z') != records[case]['original_z']:
                    raise ValueError('Annotation case/slice indices differ from frozen manifest')
                if not ann.get('alignment'):
                    raise ValueError('Document annotation crop/orientation/alignment provenance')
        self.annotation_cache = None
        self.annotation_case = None

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        case = sample['case_id']
        ann = self.annotation.get('records', {}).get(case)
        if ann:
            if self.annotation_case != case:
                self._close_annotation()
                array = np.load(self.annotation_path.parent / ann['seg'], mmap_mode='r', allow_pickle=False)
                self.annotation_cache, self.annotation_case = array, case
                record = next(r for r in self.records if r['case_id'] == case)
                if array.shape != (record['num_slices'], *sample['y'].shape):
                    raise ValueError('Annotation shape/crop does not match reference')
            labels = np.array(self.annotation_cache[sample['slice_index']], copy=True)
            if not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all():
                raise ValueError('Segmentation labels must be finite integers')
            sample['seg'] = torch.from_numpy(labels.astype(np.int64))
        seg = sample['seg']
        if self.labels and not (seg == -1).all():
            allowed = set(self.labels['allowed'])
            if not set(torch.unique(seg).tolist()) <= allowed:
                raise ValueError(f'Undocumented segmentation labels in {case}')
        return sample

    def _close_annotation(self):
        if self.annotation_cache is not None:
            self._close_arrays({'seg': self.annotation_cache})
        self.annotation_cache = self.annotation_case = None

    def close(self):
        super().close()
        self._close_annotation()


def load_generator(spec, manifest_hash, data_kind, device):
    """Load U-Net or an explicitly supplied owner adapter; never guess pix2pix architecture."""
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', spec['name']) or spec['name'] in ('.', '..'):
        raise ValueError('Model name must be a safe filename component')
    checkpoint_path = Path(spec['checkpoint'])
    digest = sha256(checkpoint_path)
    if spec.get('sha256') and spec['sha256'] != digest:
        raise ValueError('Checkpoint hash mismatch')
    if spec.get('kind', 'unet') == 'unet':
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if ckpt['config'].get('debug_overfit') or ckpt['source'].get('mode') != 'prepared':
            raise ValueError('Expected a non-debug prepared-data checkpoint')
        if (ckpt['source'].get('manifest_sha256') != manifest_hash or
            ckpt['source'].get('data_kind') != data_kind):
            raise ValueError('Checkpoint data identity differs from evaluation manifest')
        model = UNet2D(**ckpt['model_config'])
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        input_mode = ckpt['config']['input_mode']
        metadata = {'epoch': ckpt['epoch'], 'training_config': ckpt['config']}
    elif spec.get('kind') == 'adapter':
        # Explicit local owner code: load(path, device) -> (nn.Module, metadata).
        module, function = spec['loader'].split(':')
        model, metadata = getattr(importlib.import_module(module), function)(checkpoint_path, device)
        if (metadata.get('manifest_sha256') != manifest_hash or
            metadata.get('data_kind') != data_kind or metadata.get('debug_overfit', True) or
            metadata.get('modality_order') != ['t1n', 't1c', 't2w'] or
            metadata.get('intensity_range') != [0, 1]):
            raise ValueError('Owner adapter must verify preprocessing and model intensity conventions')
        input_mode = metadata['input_mode']
    else:
        raise ValueError('Supported model kinds: unet, adapter')
    if input_mode not in ('all', 't2_only'):
        raise ValueError('Unsupported input_mode')
    return model.to(device).float().eval(), input_mode, dict(metadata, checkpoint_sha256=digest)


def paired_comparisons(rows, baseline):
    by_model = {}
    for row in rows:
        patients = by_model.setdefault(row['model'], {})
        if row['patient_id'] in patients:
            raise ValueError('Duplicate patient/model metric row')
        patients[row['patient_id']] = row
    reference = by_model[baseline]
    pairs, summaries = [], []
    for name, patients in by_model.items():
        if name == baseline:
            continue
        if set(patients) != set(reference):
            raise ValueError('Models have different patient cohorts')
        for metric in EVALUATION_METRICS:
            differences = []
            for patient, row in patients.items():
                other = reference[patient]
                coverage = ('slices', 'full_pixels', 'brain_pixels', 'ssim_windows',
                            'annotated_slices', 'whole_tumour_pixels', 'ed_pixels')
                if any(row[k] != other[k] for k in coverage):
                    raise ValueError('Models have different metric coverage')
                a, b = other[metric], row[metric]
                if a is None or b is None:
                    continue
                delta = b-a
                improvement = delta > 0 if metric.startswith(('psnr', 'ssim')) else delta < 0
                differences.append((delta, improvement))
                pairs.append(dict(baseline=baseline, model=name, patient_id=patient,
                                  metric=metric, baseline_value=a, model_value=b,
                                  difference=delta, improved=improvement))
            summaries.append(dict(baseline=baseline, model=name, metric=metric,
                eligible_pairs=len(differences), mean_difference=float(np.mean([d for d,_ in differences])) if differences else None,
                improved_count=sum(int(i) for _,i in differences),
                improved_fraction=sum(int(i) for _,i in differences)/len(differences) if differences else None))
    return pairs, summaries


def training_timing(spec):
    folder = Path(spec.get('training_report', Path(spec['checkpoint']).parent))
    log = folder/'training_log.csv'
    environment = read_json(folder/'environment.json') if (folder/'environment.json').is_file() else {}
    rows = list(csv.DictReader(log.open(encoding='utf-8'))) if log.is_file() else []
    times = [float(r['epoch_seconds']) for r in rows if r.get('epoch_seconds')]
    return {'logged_epochs': len(rows), 'summed_logged_epoch_seconds': sum(times) if len(times)==len(rows) and times else None,
            'total_session_seconds': None, 'hardware': environment,
            'log_sha256': sha256(log) if log.is_file() else None,
            'limitation': 'Logged epoch times exclude session setup and interruptions; hardware/budgets may differ.'}


def hardware(device):
    return {'platform': platform.platform(), 'processor': platform.processor(),
            'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type=='cuda' else None,
            'torch': str(torch.__version__), 'numpy': np.__version__,
            'cpu_threads': torch.get_num_threads(), 'precision': 'float32'}
