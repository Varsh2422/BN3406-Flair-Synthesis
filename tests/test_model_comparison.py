"""Synthetic integration checks, not MRI model comparisons."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

import torch

from evaluate_models import main, validate_specs
from scripts.make_fixture import make_fixture
from src.data import sha256
from src.models import UNet2D


class ComparisonTests(unittest.TestCase):
    def test_spec_identity_and_freeze_requirements(self):
        with self.assertRaises(ValueError):
            validate_specs([{'name':'a'},{'name':'a'}], 'a')
        with self.assertRaises(ValueError):
            validate_specs([{'name':'a'},{'name':'b'}], 'a', test=True)
        with self.assertRaises(SystemExit):
            main(['--models','missing.json','--baseline','a','--manifest','missing.json',
                  '--output','unused','--split','test'])

    def test_matching_generators_end_to_end_and_hash_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest=make_fixture(root/'fixture')
            config={'features':[2,4]}
            torch.manual_seed(9)
            checkpoint=root/'model.pt'
            torch.save({'epoch':1,'config':{'input_mode':'all','debug_overfit':False},
                'source':{'mode':'prepared','data_kind':'synthetic_fixture','manifest_sha256':sha256(manifest)},
                'model_config':config,'model_state_dict':UNet2D(**config).state_dict()},checkpoint)
            specs=[{'name':name,'checkpoint':'model.pt'} for name in ('baseline','identical')]
            (root/'fixture_owner.py').write_text('''
import torch
from src.models import UNet2D
def load(path, device):
    c = torch.load(path, weights_only=True, map_location='cpu')
    m = UNet2D(**c['model_config'])
    m.load_state_dict(c['model_state_dict'])
    return m, dict(manifest_sha256=c['source']['manifest_sha256'],
        data_kind='synthetic_fixture', debug_overfit=False,
        modality_order=['t1n','t1c','t2w'], intensity_range=[0,1], input_mode='all')
''')
            specs[1].update(kind='adapter', loader='fixture_owner:load')
            spec_file=root/'models.json'; spec_file.write_text(json.dumps(specs))
            out=root/'comparison'
            common=['--models',str(spec_file),'--baseline','baseline','--manifest',str(manifest),'--cpu-threads','2']
            with patch.object(sys, 'path', [str(root), *sys.path]):
                main([*common,'--output',str(out)])
            self.assertEqual(json.loads((out/'status.json').read_text())['status'],'complete')
            with (out/'paired_comparisons.csv').open() as f:
                pairs=list(csv.DictReader(f))
            self.assertTrue(pairs)
            self.assertTrue(all(float(r['difference'])==0 for r in pairs))
            self.assertTrue((out/'typical_comparison.png').is_file())
            self.assertEqual(len(json.loads((out/'models.json').read_text())),2)
            specs[1]['sha256']='0'*64
            spec_file.write_text(json.dumps(specs))
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                main([*common,'--output',str(root/'bad')])
            self.assertFalse((root/'bad').exists())


if __name__=='__main__': unittest.main()
