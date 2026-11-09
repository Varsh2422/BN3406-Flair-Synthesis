"""Run generators on one frozen cohort and export paired patient comparisons."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import main as evaluate_one
from src.data import sha256
from src.evaluation import EvaluationSlices, export_csv, load_generator, paired_comparisons
from src.metrics import EVALUATION_METRICS
from src.utils import write_json


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def validate_specs(specs, baseline, test=False):
    names = [s['name'] for s in specs]
    if len(names) < 2 or len(set(names)) != len(names) or baseline not in names:
        raise ValueError('Provide at least two uniquely named models and an included baseline')
    if test and any(s.get('frozen') is not True or not s.get('sha256') for s in specs):
        raise ValueError('Every test model requires frozen=true and its checkpoint SHA-256')


def compare_figures(args, specs, selections):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with EvaluationSlices(args.manifest, args.split, args.data_root, args.annotations) as ds:
        samples = []
        for chosen in selections:
            offset = 0
            for record in ds.records:
                if record['case_id'] == chosen['case_id']:
                    samples.append(ds[offset + record['original_z'].index(chosen['original_z'])])
                    break
                offset += record['num_slices']
            else:
                raise ValueError('Qualitative selection outside comparison cohort')
        predictions = []
        for spec in specs:
            model, mode, _ = load_generator(spec, sha256(args.manifest), ds.manifest['data_kind'], torch.device('cpu'))
            current = []
            with torch.inference_mode():
                for sample in samples:
                    x = sample['x'][None].clone()
                    if mode == 't2_only':
                        x[:, :2] = 0
                    current.append(model(x)[0, 0].numpy())
            predictions.append(current)
            del model
        for i, (chosen, sample) in enumerate(zip(selections, samples)):
            y = sample['y'][0].numpy()
            roi = np.isin(sample['seg'][0].numpy(), ds.labels.get('whole_tumour', []))
            yy, xx = np.where(roi)
            crop = (max(0, int(yy.min())-8), min(y.shape[0], int(yy.max())+9),
                    max(0, int(xx.min())-8), min(y.shape[1], int(xx.max())+9)) if len(yy) else None
            panels = [('Real FLAIR', y, False)]
            for spec, pred in zip(specs, predictions):
                panels.extend([(spec['name'], pred[i], False), (spec['name']+' error', np.abs(pred[i]-y), True)])
            fig, axes = plt.subplots(2 if crop else 1, len(panels), figsize=(3*len(panels), 6 if crop else 3), squeeze=False)
            for col, (title, values, error) in enumerate(panels):
                for row in range(len(axes)):
                    view = values if row == 0 else values[crop[0]:crop[1], crop[2]:crop[3]]
                    axes[row, col].imshow(view, cmap='magma' if error else 'gray', vmin=0, vmax=1)
                    axes[row, col].axis('off')
                    axes[row, col].set_title(title if row == 0 else 'Tumour close-up', fontsize=10)
            fig.suptitle(f"{chosen['rank']}: {sample['case_id']}, z={sample['original_z']}\nSame display/error limits 0–1; baseline brain-MAE ranking", fontsize=11)
            fig.tight_layout()
            fig.savefig(args.output/f"{chosen['rank']}_comparison.png", dpi=150)
            plt.close(fig)
            chosen['tumour_crop'] = crop
        write_json(args.output/'qualitative_selection.json', selections)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', required=True, type=Path, help='JSON list of generator specifications')
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', choices=['val','test'], default='val')
    parser.add_argument('--confirm-frozen-test', action='store_true')
    parser.add_argument('--max-patients', type=int)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--device', choices=['cpu','cuda','auto'], default='cpu')
    args = parser.parse_args(argv)
    if args.split == 'test' and (not args.confirm_frozen_test or args.max_patients):
        parser.error('Test requires frozen checkpoint confirmation and the complete cohort')
    specs = json.loads(args.models.read_text(encoding='utf-8'))
    validate_specs(specs, args.baseline, args.split == 'test')
    # Resolve paths relative to the specification, then verify ALL generators before inference.
    with EvaluationSlices(args.manifest, args.split, args.data_root, args.annotations) as dataset:
        for spec in specs:
            for key in ('checkpoint', 'training_report'):
                if key in spec:
                    spec[key] = str((args.models.resolve().parent / spec[key]).resolve())
            model, _, metadata = load_generator(spec, sha256(args.manifest), dataset.manifest['data_kind'], torch.device('cpu'))
            spec['sha256'] = metadata['checkpoint_sha256']
            del model
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'status.json', {'status':'running'})
    write_json(args.output/'models.json', specs)
    try:
        rows, summaries, times, indices = [], [], [], []
        reference_meta = None
        for spec in specs:
            spec_file = args.output/(spec['name']+'.json')
            write_json(spec_file, spec)
            folder = args.output/spec['name']
            command = ['--model-spec',str(spec_file),'--manifest',str(args.manifest),'--output',str(folder),
                       '--split',args.split,'--batch-size',str(args.batch_size),'--cpu-threads',str(args.cpu_threads),'--device',args.device]
            for flag, value in [('--data-root',args.data_root),('--annotations',args.annotations),('--max-patients',args.max_patients)]:
                if value is not None: command.extend([flag,str(value)])
            if args.confirm_frozen_test: command.append('--confirm-frozen-test')
            evaluate_one(command)
            meta = json.loads((folder/'run_metadata.json').read_text())
            identity = {k:meta[k] for k in ('records','manifest_sha256','annotation_sha256','split','protocol','hardware')}
            if reference_meta is not None and identity != reference_meta:
                raise ValueError('Models differ in cohort, annotation, hardware or evaluation protocol')
            reference_meta = identity
            for row in read_csv(folder/'patient_metrics.csv'):
                for key in row:
                    if key not in ('model','patient_id','ed_status','whole_tumour_status'):
                        row[key] = (float(row[key]) if key in EVALUATION_METRICS else int(row[key])) if row[key] else None
                rows.append(row)
            summaries.extend(read_csv(folder/'summary_metrics.csv'))
            times.extend(read_csv(folder/'timing.csv'))
            indices.extend(read_csv(folder/'prediction_index.csv'))
        pairs, paired_summary = paired_comparisons(rows,args.baseline)
        export_csv(args.output/'patient_metrics.csv',rows)
        export_csv(args.output/'summary_metrics.csv',summaries)
        export_csv(args.output/'paired_comparisons.csv',pairs)
        export_csv(args.output/'paired_summary.csv',paired_summary)
        export_csv(args.output/'timing.csv',times)
        export_csv(args.output/'prediction_index.csv',indices)
        selected = json.loads((args.output/args.baseline/'qualitative_selection.json').read_text())
        compare_figures(args,specs,selected)
        write_json(args.output/'comparison_metadata.json',{'baseline':args.baseline,'models':specs,'identity':reference_meta,
            'difference':'model minus baseline; negative MAE/MSE or positive PSNR/SSIM is improvement',
            'limitations':['Sampled/cropped slices, not full volumes','Inference timings are serial on matching settings; external workloads are not controlled',
                           'Qualitative inference runs separately on CPU and is excluded from throughput timing']})
        write_json(args.output/'status.json',{'status':'complete','scope':'pilot' if args.max_patients else args.split})
    except Exception as error:
        write_json(args.output/'status.json',{'status':'failed','error':str(error)})
        raise


if __name__ == '__main__':
    main()
