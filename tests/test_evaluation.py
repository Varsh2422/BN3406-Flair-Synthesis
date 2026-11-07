"""Evaluation definitions tested independently of MRI performance."""
import unittest
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import torch
from src.metrics import EvaluationMetrics, evaluation_summary, full_image_ssim_map, PatientMetrics
from src.data import PreparedSlices, sha256
from src.evaluation import paired_comparisons
from src.models import UNet2D
from scripts.make_fixture import make_fixture

torch.set_num_threads(2)


class EvaluationTests(unittest.TestCase):
    def calculate(self, p, t, mask=None, seg=None, ids=None):
        metric = EvaluationMetrics([1,2,3], [2])  # Arbitrary fixture labels, not BraTS claims.
        metric.update(p,t,torch.ones_like(t) if mask is None else mask,ids or ['A']*len(p),seg)
        return metric.rows()

    def test_identity_constant_error_and_absent_regions(self):
        t = torch.full((1,1,16,16),.25)
        r = self.calculate(t,t,seg=torch.zeros_like(t))[0]
        self.assertEqual(r['mae_full'],0)
        self.assertEqual(r['psnr_full'],120)
        self.assertAlmostEqual(r['ssim_full'],1)
        self.assertEqual(r['ed_status'],'absent')
        self.assertIsNone(r['mae_ed'])
        r = self.calculate(t+.25,t)[0]
        self.assertEqual(r['mae_full'],.25)
        self.assertAlmostEqual(r['psnr_full'],-10*np.log10(.25**2))
        self.assertEqual(r['ed_status'],'missing_annotation')

    def test_background_error_and_baseline_compatibility(self):
        torch.manual_seed(3)
        t=torch.rand(2,1,24,24); m=torch.zeros_like(t); m[:,:,5:19,5:19]=1
        p=t+(1-m)*.2
        r=self.calculate(p,t,m)[0]
        self.assertEqual(r['mae_brain'],0)
        self.assertGreater(r['mae_full'],0)
        old=PatientMetrics(); old.update(p,t,m,['A','A']); previous=old.rows()[0]
        for k in ('mae_brain','mse_brain','psnr_brain','ssim_brain_windows'):
            self.assertAlmostEqual(r[k],previous[k],places=6)

    def test_unequal_timepoint_counts_and_sample_sd(self):
        t=torch.zeros(4,1,16,16); p=torch.tensor([.1,.3,.3,.3])[:,None,None,None].expand_as(t)
        rows=self.calculate(p,t,ids=['A','B','B','B'])
        summary={r['metric']:r for r in evaluation_summary(rows)}
        self.assertAlmostEqual(summary['mae_full']['mean'],.2,places=6)
        self.assertAlmostEqual(summary['mae_full']['sample_sd'],np.std([.1,.3],ddof=1),places=6)
        self.assertEqual(rows[1]['slices'],3)

    def test_roi_coverage_invalid_inputs_and_outside_range(self):
        t=torch.zeros(2,1,16,16); p=t+2; seg=torch.zeros_like(t); seg[0,:,0:2,0:2]=2; seg[1]=-1
        r=self.calculate(p,t,seg=seg)[0]
        self.assertEqual(r['mae_ed'],2)
        self.assertEqual(r['ed_pixels'],4)
        self.assertEqual(r['ed_status'],'partial_annotation')
        self.assertEqual(r['out_of_range_fraction'],1)
        for bad in (p[:1], p*float('nan')):
            with self.assertRaises(ValueError): self.calculate(bad,t)

    def test_full_ssim_independent_numpy_edge_reference(self):
        rng=np.random.default_rng(4)
        p=rng.random((13,14)).astype('float32'); t=rng.random((13,14)).astype('float32')
        axis=np.arange(11)-5; g=np.exp(-axis**2/(2*1.5**2)); g/=g.sum(); w=np.outer(g,g)
        a=np.pad(p,5,mode='edge'); b=np.pad(t,5,mode='edge'); expected=np.zeros_like(p)
        for y in range(13):
            for x in range(14):
                ap=a[y:y+11,x:x+11]; bp=b[y:y+11,x:x+11]
                ma=(ap*w).sum(); mb=(bp*w).sum()
                va=(ap*ap*w).sum()-ma*ma; vb=(bp*bp*w).sum()-mb*mb
                cov=(ap*bp*w).sum()-ma*mb
                expected[y,x]=((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))
        actual=full_image_ssim_map(torch.from_numpy(p)[None,None],torch.from_numpy(t)[None,None])[0,0].numpy()
        # Float32 convolution/subtraction of moments differs slightly from
        # this float64 direct-window reference; absolute SSIM tolerance 1e-5.
        np.testing.assert_allclose(actual,expected,atol=1e-5)

    def test_paired_matching_and_mismatched_cohort(self):
        t=torch.zeros(2,1,16,16)
        a=[dict(model='a',**r) for r in self.calculate(t+.2,t,ids=['A','B'])]
        b=[dict(model='b',**r) for r in self.calculate(t+.1,t,ids=['A','B'])]
        pairs,summary=paired_comparisons(a+b,'a')
        mae=next(r for r in summary if r['metric']=='mae_full')
        self.assertEqual(mae['improved_count'],2)
        self.assertAlmostEqual(mae['mean_difference'],-.1,places=6)
        with self.assertRaises(ValueError): paired_comparisons(a+b[:1],'a')
        bad=copy.deepcopy(b); bad[0]['slices']=99
        with self.assertRaises(ValueError): paired_comparisons(a+bad,'a')

    def test_relocated_validation_only_and_noninteger_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp); manifest=make_fixture(tmp/'fixture')
            data=json.loads(manifest.read_text()); root=tmp/'relocated'; root.mkdir()
            for record in data['splits']['val']:
                for key in ('x','y','brain_mask'):
                    shutil.copyfile(manifest.parent/record[key],root/record[key])
            with PreparedSlices(manifest,'val',data_root=root,selected_split_only=True) as ds:
                self.assertEqual(tuple(ds[0]['x'].shape),(3,32,32))
            with self.assertRaises(FileNotFoundError): PreparedSlices(manifest,'val',data_root=root)
            record=data['splits']['val'][0]; record['seg']='invalid_seg.npy'
            np.save(root/record['seg'],np.full((4,1,32,32),.5,dtype='float32'))
            altered=tmp/'altered.json'; altered.write_text(json.dumps(data))
            with PreparedSlices(altered,'val',data_root=root,selected_split_only=True) as ds:
                with self.assertRaisesRegex(ValueError,'integer'): ds[0]

    def test_runner_repeatable_exports_and_test_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp); manifest=make_fixture(tmp/'fixture')
            model_config={'features':[2,4]}
            checkpoint=tmp/'model.pt'
            torch.manual_seed(11)
            torch.save({'epoch':1,'config':{'input_mode':'all','debug_overfit':False},
                'source':{'mode':'prepared','data_kind':'synthetic_fixture','manifest_sha256':sha256(manifest)},
                'model_config':model_config,'model_state_dict':UNet2D(**model_config).state_dict()},checkpoint)
            common=[sys.executable,'evaluate.py','--checkpoint',str(checkpoint),'--manifest',str(manifest),'--device','cpu']
            for name in ('one','two'):
                run=subprocess.run([*common,'--output',str(tmp/name)],capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stdout+run.stderr)
                self.assertEqual(json.loads((tmp/name/'status.json').read_text())['status'],'complete')
            self.assertEqual((tmp/'one/patient_metrics.csv').read_bytes(),(tmp/'two/patient_metrics.csv').read_bytes())
            record=json.loads(manifest.read_text())['splits']['val'][0]
            seg=np.zeros((4,1,32,32),dtype='uint8'); seg[:2,:,10:15,10:15]=2
            np.save(tmp/'seg.npy',seg)
            sidecar={'manifest_sha256':sha256(manifest),
                'labels':{'allowed':[0,1,2,3],'whole_tumour':[1,2,3],'ed':[2],'source':'ARTIFICIAL TEST LABELS'},
                'records':{record['case_id']:{'seg':'seg.npy','seg_sha256':sha256(tmp/'seg.npy'),
                    'original_z':record['original_z'],'alignment':'Artificial fixture, exact array axes'}}}
            (tmp/'annotations.json').write_text(json.dumps(sidecar))
            supplement=subprocess.run([sys.executable,'evaluate_regions.py','--run',str(tmp/'one'),
                '--annotations',str(tmp/'annotations.json'),'--output',str(tmp/'regional')],capture_output=True,text=True)
            self.assertEqual(supplement.returncode,0,supplement.stdout+supplement.stderr)
            self.assertEqual(json.loads((tmp/'regional/status.json').read_text())['status'],'complete')
            region_meta=json.loads((tmp/'regional/region_metadata.json').read_text())
            self.assertEqual(region_meta['evaluated_region_slices'],2)
            self.assertEqual(region_meta['all_retained_slices'],4)
            import csv
            with (tmp/'regional/patient_metrics.csv').open() as file:
                roi_row=next(csv.DictReader(file))
            with (tmp/'one/patient_metrics.csv').open() as file:
                base_row=next(csv.DictReader(file))
            for metric in ('mae_full','mse_full','psnr_full','ssim_full','mae_brain',
                           'mse_brain','psnr_brain','ssim_brain_windows','out_of_range_fraction'):
                self.assertEqual(roi_row[metric],base_row[metric],metric)
            self.assertEqual(int(roi_row['ed_pixels']),50)
            self.assertEqual(int(roi_row['annotated_slices']),4)
            gated=subprocess.run([*common,'--output',str(tmp/'test'),'--split','test'],capture_output=True,text=True)
            self.assertNotEqual(gated.returncode,0)
            self.assertFalse((tmp/'test').exists())


if __name__=='__main__': unittest.main()
