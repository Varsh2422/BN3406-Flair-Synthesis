"""Evaluate prepared slices with raw predictions, patient pooling and reproducible exports."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data import sha256
from src.engine import prepare_batch
from src.evaluation import EvaluationSlices, export_csv, hardware, load_generator, training_timing
from src.metrics import EvaluationMetrics, PatientMetrics, evaluation_summary
from src.utils import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path)
    source.add_argument('--model-spec', type=Path, help='JSON owner adapter or U-Net specification')
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--confirm-frozen-test', action='store_true')
    parser.add_argument('--max-patients', type=int, help='Validation pilot: first sorted patient IDs, all their timepoints')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument('--save-predictions', action='store_true')
    args = parser.parse_args(argv)
    if args.split == 'test' and (not args.confirm_frozen_test or args.max_patients):
        parser.error('Test requires --confirm-frozen-test and no pilot subset')
    if min(args.batch_size, args.cpu_threads, args.max_patients or 1) < 1:
        parser.error('Counts must be positive')
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    spec = json.loads(args.model_spec.read_text()) if args.model_spec else {'name': 'unet', 'checkpoint': str(args.checkpoint.resolve())}
    manifest_hash = sha256(args.manifest)
    with EvaluationSlices(args.manifest, args.split, args.data_root, args.annotations) as dataset:
        model, input_mode, metadata = load_generator(spec, manifest_hash, dataset.manifest['data_kind'], device)
        patients = sorted({r['patient_id'] for r in dataset.records})
        selected = set(patients[:args.max_patients] if args.max_patients else patients)
        records = [r for r in dataset.records if r['patient_id'] in selected]
        indices, position = [], 0
        by_patient = defaultdict(list)
        for record in dataset.records:
            if record['patient_id'] in selected:
                current = list(range(position, position+record['num_slices']))
                indices.extend(current)
                by_patient[record['patient_id']].extend(current)
            position += record['num_slices']
        loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=False, num_workers=0)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output/'status.json', {'status': 'running'})
        metrics = EvaluationMetrics(dataset.labels.get('whole_tumour', []), dataset.labels.get('ed', []))
        baseline = PatientMetrics()
        timing, prediction_index = [], []
        def sync():
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
        with torch.inference_mode():
            warm = next(iter(loader))
            x, _, _ = prepare_batch(warm, device, input_mode)
            for _ in range(3):
                model(x)
            sync()
            start_run = time.perf_counter()
            done = 0
            for batch in loader:
                x, y, mask = prepare_batch(batch, device, input_mode)
                sync()
                start = time.perf_counter()
                pred = model(x).float()
                sync()
                seconds = time.perf_counter()-start
                metrics.update(pred, y, mask, batch['patient_id'], batch['seg'].to(device))
                baseline.update(pred, y, mask, batch['patient_id'])
                timing.append({'batch': len(timing), 'slices': len(x), 'model_seconds': seconds})
                for i, case in enumerate(batch['case_id']):
                    name = f"predictions/{case}_{int(batch['slice_index'][i]):03d}.npy"
                    if args.save_predictions:
                        (args.output/'predictions').mkdir(exist_ok=True)
                        np.save(args.output/name, pred[i].cpu().numpy())
                    prediction_index.append({'model': spec['name'], 'patient_id': batch['patient_id'][i],
                        'case_id': case, 'slice_index': int(batch['slice_index'][i]),
                        'original_z': int(batch['original_z'][i]), 'path': name if args.save_predictions else None})
                done += len(x)
                if len(timing) % 10 == 0 or done == len(indices):
                    print(f'{done}/{len(indices)} slices; elapsed {time.perf_counter()-start_run:.1f}s', flush=True)
        rows = [dict(model=spec['name'], **row) for row in metrics.rows()]
        export_csv(args.output/'patient_metrics.csv', rows)
        export_csv(args.output/'summary_metrics.csv', [dict(model=spec['name'], **r) for r in evaluation_summary(rows)])
        write_json(args.output/'baseline_foreground_summary.json', baseline.summary())
        export_csv(args.output/'batch_timing.csv', timing)
        total = sum(r['model_seconds'] for r in timing)
        export_csv(args.output/'timing.csv', [{'model': spec['name'], 'model_seconds': total,
            'slices': len(indices), 'patients': len(selected), 'seconds_per_slice': total/len(indices),
            'seconds_per_patient': total/len(selected), 'batch_size': args.batch_size,
            'device': str(device), 'precision': 'float32', 'warmup_batches': 3}])
        export_csv(args.output/'prediction_index.csv', prediction_index)
        export_csv(args.output/'paired_comparisons.csv', [], ['baseline', 'model', 'patient_id', 'metric', 'difference'])
        write_json(args.output/'training_timing.json', training_timing(spec))
        source_files = [Path(__file__), *Path('src').rglob('*.py')]
        write_json(args.output/'run_metadata.json', {
            'model_spec': spec, 'split': args.split, 'pilot': bool(args.max_patients), 'data_kind': dataset.manifest['data_kind'],
            'manifest': str(args.manifest.resolve()), 'manifest_sha256': manifest_hash,
            'data_root': str(dataset.root), 'checkpoint': spec['checkpoint'], 'checkpoint_metadata': metadata,
            'hardware': hardware(device), 'git_commit': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'source_sha256': {str(p): sha256(p) for p in source_files},
            'preprocessing': dataset.manifest['preprocessing'], 'records': records,
            'excluded_patients_for_pilot': sorted(set(patients)-selected),
            'annotation_sha256': sha256(args.annotations) if args.annotations else None,
            'limitations': ['Cropped sampled slices, not full volumes', 'Geometry only as supplied in manifest',
                'This directory contains one model; use evaluate_models.py for paired comparisons',
                'Source/mask provenance is recorded in the annotation sidecar when supplied'],
            'protocol': 'Raw predictions; range=1; PSNR floor=1e-12; full SSIM replicated edge padding; baseline complete-brain-window SSIM unchanged; patient macro mean and sample SD'})
        # Select patients by baseline brain-MAE ranking, then fixed middle slice.
        # With verified annotations, choose the evaluated slice with largest whole-tumour area.
        ranked = sorted(rows, key=lambda r: (r['mae_brain'], r['patient_id']))
        choices = [('good', ranked[0]), ('typical', ranked[len(ranked)//2]), ('poor', ranked[-1])]
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        examples = []
        for label, row in choices:
            candidates = by_patient[row['patient_id']]
            index = candidates[len(candidates)//2]
            largest = 0
            if dataset.labels:
                for candidate in candidates:
                    sample = dataset[candidate]
                    area = sum(int((sample['seg']==v).sum()) for v in dataset.labels['whole_tumour'])
                    if area > largest:
                        largest, index = area, candidate
            sample = dataset[index]
            x = sample['x'][None].to(device)
            if input_mode == 't2_only':
                x[:, :2] = 0
            with torch.inference_mode():
                p = model(x)[0,0].cpu().numpy()
            y = sample['y'][0].numpy()
            images = [y, p, np.abs(p-y)]
            fig, axes = plt.subplots(1,3,figsize=(9,3))
            for ax, im, title in zip(axes, images, ['Real FLAIR','Raw prediction (display 0–1)','Absolute error (0–1)']):
                ax.imshow(im, cmap='magma' if title.startswith('Absolute') else 'gray', vmin=0, vmax=1)
                ax.set_title(title,fontsize=8); ax.axis('off')
            fig.suptitle(f"{label}: {sample['patient_id']} | {sample['case_id']} | z={sample['original_z']}",fontsize=8)
            fig.tight_layout(); fig.savefig(args.output/f'{label}.png',dpi=150); plt.close(fig)
            examples.append({'rank': label, 'patient_id': sample['patient_id'], 'case_id': sample['case_id'],
                'original_z': sample['original_z'], 'brain_mae': row['mae_brain'],
                'selection': 'largest verified tumour area' if largest else 'middle evaluated slice; no verified tumour available'})
        write_json(args.output/'qualitative_selection.json', examples)
        write_json(args.output/'status.json', {'status': 'complete', 'scope': 'pilot' if args.max_patients else args.split})
        print(json.dumps(baseline.summary(), indent=2))


if __name__ == '__main__':
    main()
