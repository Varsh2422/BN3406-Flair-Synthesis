"""Verify raw/prepared identity, then crop evaluation segmentations without interpolation."""
import argparse
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import sha256
from src.utils import write_json

SOURCE = 'https://www.synapse.org/Synapse%3Asyn51156910/discussion/threadId%3D10189'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--data-root',required=True,type=Path)
    parser.add_argument('--raw-root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--split', choices=['val','test'], default='val')
    parser.add_argument('--confirm-frozen-test', action='store_true')
    args=parser.parse_args()
    if args.split == 'test' and not args.confirm_frozen_test:
        parser.error('Test preparation requires --confirm-frozen-test after checkpoint selection')
    manifest=json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    sidecar={'manifest_sha256':sha256(args.manifest),
        'labels':{'allowed':[0,1,2,3],'whole_tumour':[1,2,3],'ed':[2],'source':SOURCE},'records':{}}
    audit=[]
    for record in manifest['splits'][args.split]:
        case=record['case_id']; z=record['original_z']
        arrays={k:np.load(args.data_root/record[k],mmap_mode='r',allow_pickle=False) for k in ('x','y','brain_mask')}
        brain,affine,shape=None,None,None
        report={'case_id':case,'max_absolute_differences':{},'raw_sha256':{}}
        for i,modality in enumerate(('t1n','t1c','t2w','t2f','seg')):
            path=args.raw_root/case/f'{case}-{modality}.nii.gz'
            image=nib.load(path); volume=image.get_fdata(dtype=np.float32)
            if shape is None:
                shape=volume.shape; affine=image.affine
            if shape!=volume.shape or not np.allclose(affine,image.affine,rtol=0,atol=1e-5):
                raise ValueError(f'Spatial mismatch: {case} {modality}')
            if not np.isfinite(volume).all(): raise ValueError(f'Nonfinite raw image: {path}')
            h,w=arrays['y'].shape[-2:]; a,b=(shape[0]-h)//2,(shape[1]-w)//2
            if min(a,b)<0 or max(z)>=shape[2] or min(z)<0: raise ValueError('Invalid crop/slices')
            report['raw_sha256'][modality]=sha256(path)
            if modality=='seg':
                if not np.isin(volume,[0,1,2,3]).all():
                    raise ValueError(f'Local labels differ from documented GLI labels: {case}')
                selected=volume[a:a+h,b:b+w,z].transpose(2,0,1)[:,None].astype('uint8')
                name=f'{case}_seg.npy'; np.save(args.output/name,selected)
                report['labels']=np.unique(volume).astype(int).tolist()
                sidecar['records'][case]={'seg':name,'original_z':z,
                    'alignment':'Raw modality/seg affines and shapes agree; per-volume normalization reproduces every prepared input/target within 1e-6; input-union brain mask matches exactly; identical center crop and original_z; no resampling.',
                    'original_shape':list(shape),'affine':affine.tolist(),
                    'orientation':list(nib.aff2axcodes(affine)),
                    'crop_start':[a,b],'crop_shape':[h,w],'seg_sha256':sha256(args.output/name)}
                continue
            foreground=volume!=0
            if i<3: brain=foreground.copy() if brain is None else brain|foreground
            lo,hi=np.percentile(volume[foreground],[.5,99.5])
            if hi<=lo: raise ValueError(f'Degenerate normalization: {path}')
            scaled=(np.clip(volume,lo,hi)-lo)/(hi-lo); scaled[~foreground]=0
            selected=scaled[a:a+h,b:b+w,z].transpose(2,0,1)
            expected=arrays['x'][:,i] if i<3 else arrays['y'][:,0]
            error=float(np.max(np.abs(selected-expected)))
            report['max_absolute_differences'][modality]=error
            if error>1e-6: raise ValueError(f'Prepared source/normalization mismatch: {case} {modality} {error}')
        if not np.array_equal(brain[a:a+h,b:b+w,z].transpose(2,0,1),arrays['brain_mask'][:,0]):
            raise ValueError(f'Input-derived brain mask mismatch: {case}')
        for array in arrays.values(): array._mmap.close()
        audit.append(report)
        if len(audit)%10==0: print(f'Verified {len(audit)}/{len(manifest["splits"][args.split])} cases',flush=True)
    # Publish usable sidecar only after every case passes.
    write_json(args.output/'source_alignment_audit.json',audit)
    write_json(args.output/'annotations.json',sidecar)
    print('Verified annotation sidecar:',args.output/'annotations.json',flush=True)


if __name__=='__main__': main()
