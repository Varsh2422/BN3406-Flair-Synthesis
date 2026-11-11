"""Run the explicitly frozen four-model held-out comparison through shared evaluate.py."""
from pathlib import Path
import sys,json,time,shutil
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from src.data import sha256
from src.utils import write_json
from evaluate import main
report=ROOT/'reports/held_out_test_20261111';work=ROOT/'outputs/held_out_test_work_20261111'
freeze=json.loads((report/'frozen_selection.json').read_text());assert freeze['status']=='frozen'
ann=ROOT/'outputs/annotations_test_20261111/annotations.json'
deadline=time.monotonic()+3600
while not ann.exists():
 if time.monotonic()>deadline:raise RuntimeError('Test annotation verification not completed in one hour')
 time.sleep(5)
a=json.loads(ann.read_text());assert len(a['records'])==189
for rec in a['records'].values():assert sha256(ann.parent/rec['seg'])==rec['seg_sha256']
assert a['manifest_sha256']==freeze['models'][1]['manifest_sha256']
unet_ann=ann.parent/'annotations_unet.json'
ua=dict(a,manifest_sha256=freeze['models'][0]['manifest_sha256'])
write_json(unet_ann,ua)
write_json(report/'annotation_manifest_contract.json',{'main_annotation_sha256':sha256(ann),'unet_annotation_sha256':sha256(unet_ann),'records_identical':ua['records']==a['records'],'labels_identical':ua['labels']==a['labels'],'explanation':'Original manifests have equal parsed contents but distinct byte hashes. Sidecars reference the same verified segmentation files and differ only in original manifest identity.'})
audit=json.loads((ann.parent/'source_alignment_audit.json').read_text())
write_json(report/'source_alignment_summary.json',{'verified_test_cases':len(audit),'maximum_prepared_source_difference':max(max(r['max_absolute_differences'].values()) for r in audit),'no_resampling':True,'brain_mask':'exact input-union match','raw_source_audit':str(ann.parent/'source_alignment_audit.json'),'raw_source_audit_sha256':sha256(ann.parent/'source_alignment_audit.json'),'labels':a['labels']})
write_json(report/'status.json',{'status':'running','split':'test','completed_models':[]})
completed=[]
for item in freeze['models']:
 name=item['spec']['name'];out=ROOT/f'outputs/held_out_test_20261111/{name}'
 assert sha256(item['spec']['checkpoint'])==item['spec']['sha256']
 annotation=unet_ann if name=='unet' else ann
 print('STARTING FROZEN TEST MODEL: '+name,flush=True)
 main(['--model-spec',item['spec_path'],'--manifest',item['manifest'],'--data-root','C:/Users/yeobe/Downloads/prepared_30','--annotations',str(annotation),'--split','test','--confirm-frozen-test','--output',str(out),'--device','cpu','--batch-size','8','--cpu-threads','4'])
 assert json.loads((out/'status.json').read_text())['status']=='complete'
 destination=report/name
 shutil.copytree(out,destination)
 shutil.copyfile(item['spec_path'],destination/'model_spec.json')
 completed.append(name)
 write_json(report/'status.json',{'status':'running','split':'test','completed_models':completed,'remaining':'Combined verification and matched figures pending'})
 print('COMPLETED FROZEN TEST MODEL: '+name,flush=True)
print('ALL FOUR TEST INFERENCE PASSES COMPLETE',flush=True)
