"""Verify and report one frozen, four-model held-out test comparison."""
from pathlib import Path
import sys,csv,json,shutil
import numpy as np
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from src.evaluation import paired_comparisons,export_csv
from src.metrics import EVALUATION_METRICS,evaluation_summary
from src.data import sha256
from src.utils import write_json
out=ROOT/'reports/held_out_test_20261111'
freeze=json.loads((out/'frozen_selection.json').read_text());assert freeze['headline_pix2pix']=='pix2pix'
models=[i['spec']['name'] for i in freeze['models']]
labels={'unet':'U-Net','pix2pix':'Main pix2pix','pix2pix_ssim':'Pix2pix + SSIM','pix2pix_lam10':'Pix2pix lambda10'}
metas=[];rows=[];source_hashes={};summaries=[];timings=[];selections=[]
for item in freeze['models']:
 name=item['spec']['name'];folder=out/name
 assert json.loads((folder/'status.json').read_text())=={'status':'complete','scope':'test'}
 meta=json.loads((folder/'run_metadata.json').read_text());metas.append(meta)
 assert meta['split']=='test' and not meta['pilot']
 assert meta['checkpoint_metadata']['checkpoint_sha256']==item['spec']['sha256']==sha256(item['spec']['checkpoint'])
 assert meta['checkpoint_metadata']['epoch']==item['epoch']
 assert meta['records']==metas[0]['records'] and meta['protocol']==metas[0]['protocol']
 assert json.loads(Path(meta['manifest']).read_text())==json.loads(Path(metas[0]['manifest']).read_text())
 if len(metas)>1:assert meta['source_sha256']==metas[0]['source_sha256']
 with (folder/'patient_metrics.csv').open() as f:current=list(csv.DictReader(f))
 for r in current:
  for k,v in r.items():
   if k not in ['model','patient_id','ed_status','whole_tumour_status']:
    r[k]=(float(v) if k in EVALUATION_METRICS else int(v)) if v else None
 assert len(current)==171 and sum(r['slices'] for r in current)==5670
 assert all(r['slices']==r['annotated_slices'] and r['missing_annotation_slices']==0 for r in current)
 assert {r['patient_id'] for r in current}=={r['patient_id'] for r in meta['records']}
 coverage={r['patient_id']:{k:v for k,v in r.items() if k not in EVALUATION_METRICS and k not in ['model','patient_id']} for r in current}
 if name=='unet':baseline_coverage=coverage
 else:assert coverage==baseline_coverage,'Patient pixel/window/annotation coverage differs across models'
 with (folder/'prediction_index.csv').open() as f:indices=list(csv.DictReader(f))
 assert len(indices)==5670 and len({r['case_id'] for r in indices})==189
 if name=='unet':identity=[(r['patient_id'],r['case_id'],r['slice_index'],r['original_z']) for r in indices]
 else:assert identity==[(r['patient_id'],r['case_id'],r['slice_index'],r['original_z']) for r in indices]
 rows.extend(current);source_hashes[str(folder/'patient_metrics.csv')]=sha256(folder/'patient_metrics.csv')
 summaries.extend(dict(model=name,**r) for r in evaluation_summary(current))
 with (folder/'timing.csv').open() as f:t=next(csv.DictReader(f))
 with (folder/'batch_timing.csv').open() as f:batches=list(csv.DictReader(f))
 seconds=[float(b['model_seconds']) for b in batches]
 t['maximum_batch_seconds']=max(seconds);t['median_batch_seconds']=float(np.median(seconds))
 t['possible_interruption']=max(seconds)>max(30,20*np.median(seconds))
 t['interpretation']='Model-only CPU float32, batch8, four threads, three warmups. Total/patient is an amortised rate, not individual latency. Separate serial passes; no repeated benchmark.'
 timings.append(t)
 training=json.loads((folder/'training_timing.json').read_text());write_json(out/f'{name}_training_timing.json',training)
export_csv(out/'combined_patient_metrics.csv',rows)
export_csv(out/'combined_summary_metrics.csv',summaries)
export_csv(out/'timing_comparison.csv',timings)
paired_tables={}
for baseline in ['unet','pix2pix']:
 pairs,summary=paired_comparisons(rows,baseline)
 paired_tables[baseline]=summary
 export_csv(out/f'paired_vs_{baseline}.csv',pairs);export_csv(out/f'paired_summary_vs_{baseline}.csv',summary)
# Compare held-out and validation means descriptively; these are different patients.
with (ROOT/'reports/pix2pix_loss_variants_validation_20261111/combined_summary_metrics.csv').open() as f:val={(r['model'],r['metric']):r for r in csv.DictReader(f)}
changes=[]
for r in summaries:
 old=val[r['model'],r['metric']]
 changes.append({'model':r['model'],'metric':r['metric'],'validation_mean':old['mean'],'test_mean':r['mean'],'test_minus_validation_mean':r['mean']-float(old['mean']) if r['mean'] is not None else None,'validation_patients':old['eligible_patients'],'test_patients':r['eligible_patients'],'interpretation':'Different cohorts, descriptive mean difference only; not paired or a significance test'})
export_csv(out/'validation_test_descriptive_comparison.csv',changes)
verify={'status':'passed','scope':'held-out test','models':4,'patients_per_model':171,'cases_per_model':189,'slices_per_model':5670,'same_records_and_protocol':True,'same_prediction_indices':True,'same_metric_pixel_window_coverage':True,'complete_annotations':True,'patient_csv_sha256':source_hashes,'frozen_selection_sha256':sha256(out/'frozen_selection.json'),'headline_pix2pix_preselected':'pix2pix','test_used_for_tuning':False,'independent_patient_checks':'pending','qualitative_review':'pending'}
write_json(out/'verification.json',verify)
stats={(r['model'],r['metric']):r for r in summaries}
metrics=['mae_full','psnr_full','ssim_full','mae_brain','psnr_brain','ssim_brain_windows','mae_whole_tumour','mae_ed']
lines=['# Frozen four-model held-out test evaluation','', 'Held-out test cohort: 171 patients, 189 cases, 5,670 retained axial slices per model, with 192 x 192 crops. This is sampled/cropped evaluation, not full-volume assessment.','', '## Frozen comparison','','Before any test inference, U-Net epoch30 was fixed as baseline, main pix2pix lambda100 epoch20 as headline alternative, and SSIM epoch10/lambda10 epoch20 as ablations. The selection came from validation results. See frozen_selection.json. Test outcomes do not change that selection.','', '## Patient mean and sample standard deviation','','| Metric | U-Net | Main pix2pix | + SSIM | lambda10 |','|---|---:|---:|---:|---:|']
for k in metrics:
 vals=[]
 for n in models:
  r=stats[n,k];vals.append(f"{r['mean']:.6f} +/- {r['sample_sd']:.6f} (n={r['eligible_patients']})" if r['mean'] is not None else 'N/A')
 lines.append('| '+k+' | '+' | '.join(vals)+' |')
lines+=['','Lower MAE and higher PSNR/SSIM indicate closer reference reconstruction. Foreground SSIM uses only complete brain windows; full-image SSIM uses replicated edges. Their absolute values are not interchangeable.','', '## Method','','The unchanged shared evaluate.py measured raw predictions without clipping or independent rescaling. Errors and eligible pixel/window counts were pooled within each patient across retained slices and timepoints, then patients received equal weight. Spread is sample SD. Missing/absent regions remain unavailable rather than zero.','', 'The original checkpoint manifests have equal parsed contents but distinct U-Net/pix2pix byte hashes. Each checkpoint retained its original manifest. Annotation sidecars reference identical raw-source-verified test masks and differ only in manifest identity. All source modalities, target and segmentation affines/shapes, intensity normalisation and input-derived brain masks were verified before inference. WT labels1/2/3; ED label2.','', '## How to use these results','','The prespecified headline comparison is U-Net vs main pix2pix. The two loss variants test whether the validation trade-offs extend to unseen patients. Report all planned comparisons, including unfavourable outcomes. Do not tune losses, thresholds, preprocessing or checkpoint choice using these test results.','', 'Paired summaries compare the same patients and include mean differences and fractions improved. Mean +/- SD alone does not establish consistency, statistical significance or clinical equivalence. The validation_test_descriptive_comparison.csv compares different cohorts and is not a paired test.','', '## Timing and figures','','Timing excludes data loading, metrics and saving, and follows three warmup batches. Timings are serial CPU float32 passes, batch8/fourthreads, without repeated benchmarking. Any possible interruption is flagged in timing_comparison.csv.','', 'Figures use low/middle/high U-Net patient brain-MAE ranks. This is a prespecified illustrative selection rule, not a ranking of each other model or disease severity. Each patient uses the retained slice with the largest reference tumour area and identical crops/ranges across methods. Cyan denotes reference whole tumour. Per-image MAE refers to the displayed slice, while headline tables pool the full retained patient data.','', '## Artifacts','','Each model folder contains patient metrics, mean/SD summary, prediction identities, timing, original checkpoint/manifest/source hashes and its own-ranked examples. The combined report adds paired comparisons, validation/test descriptive differences and matched qualitative images. All numerical verification and figure review must finish before status.json is marked complete.']
lines+=['','## Matched patient consistency','','Main pix2pix is compared with U-Net below. Differences are main minus U-Net; a negative MAE difference or positive PSNR/SSIM difference favours main pix2pix. Improved counts use strict improvement, so ties are not counted as improvements.','','| Metric | Mean paired difference | Patients improved with main pix2pix |','|---|---:|---:|']
for r in paired_tables['unet']:
 if r['model']=='pix2pix' and r['metric'] in metrics:
  lines.append(f"| {r['metric']} | {r['mean_difference']:+.6f} | {r['improved_count']}/{r['eligible_pairs']} ({100*r['improved_fraction']:.1f}%) |")
lines+=['','## Observed mean rankings','','These describe this frozen test cohort, not a new model-selection rule.']
for k in metrics:
 winner=min(models,key=lambda n:stats[n,k]['mean']) if k.startswith('mae_') else max(models,key=lambda n:stats[n,k]['mean'])
 lines.append(f"- {k}: {labels[winner]} has the best patient mean ({stats[winner,k]['mean']:.6f}).")
interrupted=[t['model'] for t in timings if t['possible_interruption']]
if interrupted:
 lines+=['','Timing exclusion: '+', '.join(interrupted)+' has an interrupted/outlying model-timed batch. Its raw timing is retained for audit but is unsuitable for throughput or model-speed comparisons. Image-quality metrics are not derived from timing and remain available.']
lines+=['','This is one trained checkpoint per configuration and one seed, not repeated training trials. U-Net versus pix2pix also differs in output activation and training precision; the results do not isolate adversarial loss as the sole cause. Region MAE measures intensity reconstruction inside reference annotations; it is not a downstream segmentation or clinical outcome.','', 'See [RUN_COMMANDS.md](RUN_COMMANDS.md) for shared CLI reproduction and external artifact requirements.']
(out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
print('Test metrics assembled; verification/figures pending.',flush=True)
for k in metrics:print(k,[(n,stats[n,k]['mean']) for n in models],flush=True)
