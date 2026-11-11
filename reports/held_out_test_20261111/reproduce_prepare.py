from pathlib import Path
import sys,json,subprocess
import torch
root=Path.cwd();sys.path.insert(0,str(root))
from src.data import sha256
from src.evaluation import load_generator
report=root/'reports/held_out_test_20261111';work=root/'outputs/held_out_test_work_20261111'
previous=['evaluation_validation_20261107','pix2pix_validation_20261110','pix2pix_ssim_validation_20261110','pix2pix_lam10_validation_20261110']
names=['unet','pix2pix','pix2pix_ssim','pix2pix_lam10'];expected=[30,20,10,20]
models=[];manifest=None
for name,prev,epoch in zip(names,previous,expected):
 meta=json.loads((root/'reports'/prev/'run_metadata.json').read_text())
 spec={'name':name,'kind':'unet','checkpoint':meta['checkpoint'],'sha256':meta['checkpoint_metadata']['checkpoint_sha256'],'frozen':True,'training_report':str(Path(meta['checkpoint']).parent)}
 assert sha256(spec['checkpoint'])==spec['sha256']
 m=json.loads(Path(meta['manifest']).read_text())
 if manifest is None:manifest=m
 assert m==manifest
 model,mode,info=load_generator(spec,meta['manifest_sha256'],'brats',torch.device('cpu'))
 assert info['epoch']==epoch and mode=='all';del model
 p=work/f'{name}_spec.json';p.write_text(json.dumps(spec,indent=2))
 models.append({'spec':spec,'spec_path':str(p),'manifest':meta['manifest'],'manifest_sha256':meta['manifest_sha256'],'epoch':epoch,'input_mode':mode,'validation_report':prev})
# Freeze selection and protocol before any test array inspection or inference.
freeze={'status':'frozen','date':'2026-11-11','user_authorization':'do the held out test evaluation on all four models','headline_pix2pix':'pix2pix','baseline':'unet','selection_basis':'Validation: main pix2pix has the best MAE/PSNR and WT/ED MAE among pix2pix runs. SSIM and lambda10 are ablations. Do not change headline model using test scores.','models':models,'protocol':'Reuse unchanged shared evaluator, raw predictions; patient-macro mean/sample SD; full MAE/PSNR/replicated-edge SSIM, brain MAE and supplementary PSNR/window SSIM, reference WT/ED MAE; data_range=1','device':'cpu','precision':'float32','batch_size':8,'cpu_threads':4,'test_tuning':False}
(report/'frozen_selection.json').write_text(json.dumps(freeze,indent=2));(report/'status.json').write_text(json.dumps({'status':'preparing','split':'test'}))
records=manifest['splits']['test'];patients={r['patient_id'] for r in records}
assert len(records)==189 and len(patients)==171 and sum(r['num_slices'] for r in records)==5670
for split in ['train','val']:assert not patients & {r['patient_id'] for r in manifest['splits'][split]}
missing=[r[k] for r in records for k in ['x','y','brain_mask'] if not (Path('C:/Users/yeobe/Downloads/prepared_30')/r[k]).is_file()]
assert not missing,missing
print('All four checkpoints frozen. Headline pix2pix=main lambda100. Test metadata:171 patients,189 cases,5670 slices; all567 prepared arrays present; no patient overlap.',flush=True)
subprocess.run([sys.executable,'scripts/prepare_evaluation_annotations.py','--manifest',models[1]['manifest'],'--data-root','C:/Users/yeobe/Downloads/prepared_30','--raw-root','C:/Users/yeobe/Downloads/BraTS2023/BraTS2023','--split','test','--confirm-frozen-test','--output',str(root/'outputs/annotations_test_20261111')],check=True)
print('TEST ANNOTATIONS COMPLETE',flush=True)
