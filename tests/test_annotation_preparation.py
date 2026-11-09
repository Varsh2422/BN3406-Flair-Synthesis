"""Source alignment checks on artificial NIfTI files, never MRI performance."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('nibabel'), 'Optional NIfTI preparation dependency')
class AnnotationPreparationTests(unittest.TestCase):
    def test_exact_source_and_affine_mismatch(self):
        import nibabel as nib
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); raw=root/'raw'/'CASE'; raw.mkdir(parents=True)
            data=root/'data'; data.mkdir()
            channels=[]
            z=[1,3]
            xx,yy,zz=np.indices((40,40,4))
            foreground=(xx>5)&(xx<33)&(yy>7)&(yy<32)
            for i,mod in enumerate(('t1n','t1c','t2w','t2f')):
                v=np.where(foreground,1+(xx+2*yy+zz+i)%2,0).astype('float32')
                nib.save(nib.Nifti1Image(v,np.eye(4)),raw/f'CASE-{mod}.nii.gz')
                normalized=np.where(foreground,v-1,0)
                channels.append(normalized[4:36,4:36,z].transpose(2,0,1))
            seg=np.where(foreground,1+(xx+yy)%3,0).astype('uint8')
            nib.save(nib.Nifti1Image(seg,np.eye(4)),raw/'CASE-seg.nii.gz')
            arrays={'x':np.stack(channels[:3],axis=1),'y':channels[3][:,None],
                    'brain_mask':foreground[4:36,4:36,z].transpose(2,0,1)[:,None].astype('uint8')}
            record={'case_id':'CASE','patient_id':'PATIENT','num_slices':2,'original_z':z}
            for key,array in arrays.items():
                record[key]=key+'.npy'; np.save(data/record[key],array)
            manifest=root/'manifest.json'; manifest.write_text(json.dumps({'splits':{'val':[record]}}))
            cmd=[sys.executable,'scripts/prepare_evaluation_annotations.py','--manifest',str(manifest),
                 '--data-root',str(data),'--raw-root',str(root/'raw')]
            result=subprocess.run([*cmd,'--output',str(root/'good')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            np.testing.assert_array_equal(np.load(root/'good/CASE_seg.npy'),seg[4:36,4:36,z].transpose(2,0,1)[:,None])
            manifest.write_text(json.dumps({'splits':{'val':[], 'test':[record]}}))
            result=subprocess.run([*cmd,'--split','test','--output',str(root/'test_blocked')],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse((root/'test_blocked').exists())
            result=subprocess.run([*cmd,'--split','test','--confirm-frozen-test','--output',str(root/'test_fixture')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertTrue((root/'test_fixture/CASE_seg.npy').is_file())
            manifest.write_text(json.dumps({'splits':{'val':[record]}}))
            wrong=np.eye(4); wrong[0,3]=1
            nib.save(nib.Nifti1Image(seg,wrong),raw/'CASE-seg.nii.gz')
            result=subprocess.run([*cmd,'--output',str(root/'bad')],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Spatial mismatch',result.stderr)
            self.assertFalse((root/'bad/annotations.json').exists())


if __name__=='__main__': unittest.main()
