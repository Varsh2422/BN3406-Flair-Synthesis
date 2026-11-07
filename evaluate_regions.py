"""Add verified ROI scores to a completed validation run without changing its full-image scores."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data import sha256
from src.engine import prepare_batch
from src.evaluation import EvaluationSlices, export_csv, load_generator, read_json
from src.metrics import evaluation_summary
from src.utils import write_json


def region_sums(prediction, target, seg, labels):
    roi=torch.zeros_like(seg,dtype=torch.bool)
    for label in labels: roi|=seg==label
    return float((prediction.double()-target.double()).abs()[roi].sum()),int(roi.sum())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--annotations',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    meta=read_json(args.run/'run_metadata.json')
    if read_json(args.run/'status.json')['status']!='complete' or meta['split']!='val' or meta['pilot']:
        parser.error('Requires a completed full validation run')
    device=torch.device(meta['hardware']['device'])
    torch.set_num_threads(meta['hardware']['cpu_threads'])
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.manual_seed(42)
    spec={'name':'unet','checkpoint':meta['checkpoint'],'sha256':meta['checkpoint_metadata']['checkpoint_sha256']}
    with EvaluationSlices(meta['manifest'],'val',meta['data_root'],args.annotations) as ds:
        if ds.records!=meta['records'] or sha256(meta['manifest'])!=meta['manifest_sha256']:
            raise ValueError('Evaluation cohort/manifest changed')
        model,mode,_=load_generator(spec,meta['manifest_sha256'],ds.manifest['data_kind'],device)
        args.output.mkdir(parents=True,exist_ok=False)
        write_json(args.output/'status.json',{'status':'running'})
        with (args.run/'patient_metrics.csv').open(encoding='utf-8') as file:
            rows=list(csv.DictReader(file))
        for row in rows:
            for key,value in list(row.items()):
                if key not in ('model','patient_id') and not key.endswith('_status'):
                    row[key]=float(value) if value else None
                    if row[key] is not None and key in ('slices','full_pixels','brain_pixels',
                            'full_ssim_windows','ssim_windows','annotated_slices','missing_annotation_slices',
                            'whole_tumour_pixels','ed_pixels'):
                        row[key]=int(row[key])
        totals=defaultdict(lambda:defaultdict(float))
        indices=[]; offset=0; best_slice={}
        for record in ds.records:
            case,patient=record['case_id'],record['patient_id']
            ann=ds.annotation['records'][case]
            path=args.annotations.parent/ann['seg']
            if sha256(path)!=ann['seg_sha256']: raise ValueError('Annotation contents changed')
            mask=np.load(path,mmap_mode='r',allow_pickle=False)
            if mask.shape[:2]!=(record['num_slices'],1): raise ValueError('Invalid annotation shape')
            if not np.isin(mask,ds.labels['allowed']).all(): raise ValueError('Undocumented labels')
            areas=np.isin(mask,ds.labels['whole_tumour']).sum(axis=(1,2,3))
            totals[patient]['annotated_slices']+=len(mask)
            for i,area in enumerate(areas):
                if area:
                    indices.append(offset+i)
                if patient not in best_slice or area>best_slice[patient][0]:
                    best_slice[patient]=(int(area),offset+i)
            mask._mmap.close(); offset+=record['num_slices']
        batch_size=read_json(args.run/'run_metadata.json').get('batch_size')
        if batch_size is None:
            with (args.run/'timing.csv').open(encoding='utf-8') as file:
                batch_size=int(next(csv.DictReader(file))['batch_size'])
        loader=DataLoader(Subset(ds,indices),batch_size=batch_size,shuffle=False,num_workers=0)
        elapsed=0; done=0
        def sync():
            if device.type=='cuda': torch.cuda.synchronize(device)
        with torch.inference_mode():
            if indices:
                warm=next(iter(loader)); x,_,_=prepare_batch(warm,device,mode)
                for _ in range(3): model(x)
                sync()
            for batch in loader:
                x,y,_=prepare_batch(batch,device,mode); seg=batch['seg'].to(device)
                sync(); start=time.perf_counter(); pred=model(x).float(); sync()
                elapsed+=time.perf_counter()-start
                if not torch.isfinite(pred).all(): raise ValueError('Non-finite predictions')
                for i,patient in enumerate(batch['patient_id']):
                    for name,labels in [('whole_tumour',ds.labels['whole_tumour']),('ed',ds.labels['ed'])]:
                        ae,n=region_sums(pred[i],y[i],seg[i],labels)
                        totals[patient][name+'_ae']+=ae; totals[patient][name+'_pixels']+=n
                done+=len(x)
                if done%80==0 or done==len(indices): print(f'ROI slices {done}/{len(indices)}',flush=True)
        for row in rows:
            s=totals[row['patient_id']]
            if s['annotated_slices']!=row['slices']: raise ValueError('Incomplete annotation coverage')
            row['annotated_slices']=int(s['annotated_slices']); row['missing_annotation_slices']=0
            for name in ('whole_tumour','ed'):
                n=s[name+'_pixels']; row[name+'_pixels']=int(n)
                row['mae_'+name]=s[name+'_ae']/n if n else None
                row[name+'_status']='present' if n else 'absent'
        export_csv(args.output/'patient_metrics.csv',rows)
        export_csv(args.output/'summary_metrics.csv',[dict(model='unet',**r) for r in evaluation_summary(rows)])
        write_json(args.output/'region_metadata.json',{'base_run':str(args.run.resolve()),
            'base_metadata_sha256':sha256(args.run/'run_metadata.json'),
            'annotation_sha256':sha256(args.annotations),'annotation_path':str(args.annotations.resolve()),
            'checkpoint_sha256':spec['sha256'],'labels':ds.labels,
            'source_sha256':{str(p):sha256(p) for p in [Path(__file__),*Path('src').rglob('*.py')]},
            'hardware':meta['hardware'],
            'evaluated_region_slices':len(indices),'all_retained_slices':len(ds),
            'additional_model_seconds':elapsed,'batch_size':batch_size,
            'scope':'ROI-only second pass. Slices with zero whole-tumour pixels contribute zero eligible pixels and need no prediction. Full/brain scores remain those from base run.'})
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ranked=sorted(rows,key=lambda r:(r['mae_brain'],r['patient_id']))
        selected=[('good',ranked[0]),('typical',ranked[len(ranked)//2]),('poor',ranked[-1])]
        examples=[]
        for rank,row in selected:
            area,index=best_slice[row['patient_id']]
            if not area:
                examples.append({'rank':rank,'patient_id':row['patient_id'],'status':'no tumour in evaluated slices'})
                continue
            sample=ds[index]; x=sample['x'][None].to(device)
            if mode=='t2_only': x[:,:2]=0
            with torch.inference_mode(): pred=model(x)[0,0].cpu().numpy()
            target=sample['y'][0].numpy(); roi=np.isin(sample['seg'][0].numpy(),ds.labels['whole_tumour'])
            yy,xx=np.where(roi); a,b=max(0,yy.min()-8),min(len(roi),yy.max()+9)
            c,d=max(0,xx.min()-8),min(roi.shape[1],xx.max()+9)
            fig,axes=plt.subplots(2,3,figsize=(9,6))
            for column,(im,title) in enumerate([(target,'Real FLAIR'),(pred,'Prediction'),(np.abs(pred-target),'Absolute error')]):
                for line in range(2):
                    display=im if line==0 else im[a:b,c:d]
                    axes[line,column].imshow(display,cmap='magma' if column==2 else 'gray',vmin=0,vmax=1)
                    axes[line,column].set_title(title+(' — tumour crop' if line else ''),fontsize=8)
                    axes[line,column].axis('off')
                axes[0,column].contour(roi,levels=[.5],colors=['cyan'],linewidths=.5)
            fig.suptitle(f"{rank}: {sample['patient_id']} | {sample['case_id']} | z={sample['original_z']}",fontsize=9)
            fig.tight_layout(); fig.savefig(args.output/f'{rank}_tumour.png',dpi=150); plt.close(fig)
            examples.append({'rank':rank,'patient_id':sample['patient_id'],'case_id':sample['case_id'],
                'original_z':sample['original_z'],'tumour_pixels':area,'crop':[int(a),int(b),int(c),int(d)]})
        write_json(args.output/'qualitative_selection.json',examples)
        write_json(args.output/'status.json',{'status':'complete','scope':'validation regional supplement'})


if __name__=='__main__': main()
