"""Independent NumPy aggregation for one complete validation patient."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.evaluation import EvaluationSlices, load_generator
from src.utils import write_json

torch.set_num_threads(4)
report=ROOT/'reports/held_out_test_20261111'/sys.argv[1]
meta=json.loads((report/'run_metadata.json').read_text())
with (report/'patient_metrics.csv').open() as stream:
    row=next(csv.DictReader(stream))
spec=json.loads((report/'model_spec.json').read_text())
ann=ROOT/'outputs/annotations_test_20261111'/('annotations_unet.json' if sys.argv[1]=='unet' else 'annotations.json')
with EvaluationSlices(meta['manifest'],'test',meta['data_root'],ann) as ds:
    indices=[];pos=0
    for record in ds.records:
        if record['patient_id']==row['patient_id']:
            indices.extend(range(pos,pos+record['num_slices']))
        pos+=record['num_slices']
    model,_,_=load_generator(spec,meta['manifest_sha256'],meta['data_kind'],torch.device('cpu'))
    totals={region:[0.,0.,0] for region in ['full','brain','whole_tumour','ed']}
    with torch.inference_mode():
        for b in DataLoader(Subset(ds,indices),batch_size=8,shuffle=False):
            p=model(b['x']).numpy().astype('float64');y=b['y'].numpy().astype('float64')
            delta=p-y
            masks={'full':np.ones_like(y,dtype=bool),'brain':b['brain_mask'].numpy().astype(bool),
                'whole_tumour':np.isin(b['seg'].numpy(),[1,2,3]),'ed':b['seg'].numpy()==2}
            for region,mask in masks.items():
                v=delta[mask];totals[region][0]+=np.abs(v).sum();totals[region][1]+=(v*v).sum();totals[region][2]+=len(v)
    checks={}
    for region,(ae,se,n) in totals.items():
        key='mae_'+region
        actual=ae/n if n else None
        if actual is None:
            assert not row[key]
            checks[key]={'status':'absent region'}
            continue
        checks[key]={'exported':float(row[key]),'numpy':actual,'absolute_difference':abs(actual-float(row[key]))}
        assert abs(actual-float(row[key]))<1e-6
        assert n==int(row[region+'_pixels'])
    for region in ['full','brain']:
        _,se,n=totals[region]
        key='psnr_'+region;actual=-10*np.log10(max(se/n,1e-12))
        checks[key]={'exported':float(row[key]),'numpy':actual,'absolute_difference':abs(actual-float(row[key]))}
        assert abs(actual-float(row[key]))<1e-5
write_json(report/'independent_patient_check.json',{'patient_id':row['patient_id'],'slices':len(indices),
    'method':'Fresh CPU inference; independent float64 NumPy pixel sums for all retained slices/timepoints of first sorted patient. No EvaluationMetrics aggregation used.',
    'passed':True,'checks':checks})
print(json.dumps(checks,indent=2))
