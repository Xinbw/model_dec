import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from app.worker import _attack_indices, _attack_reason_code, _dataset, _input_path, _test_status, JobError, main

class WorkerValidationTests(unittest.TestCase):
    def test_gradient_failure_codes_are_specific_and_safe(self):
        self.assertEqual(_attack_reason_code({'reason':'ValueError: zero input gradient on smoke sample','status':'failed'}),'input_gradient_zero')
        self.assertEqual(_attack_reason_code({'reason':'ValueError: input gradients are missing or non-finite','status':'failed'}),'input_gradient_missing_or_nonfinite')
        self.assertEqual(_attack_reason_code({'reason':'private path /work/input/model','status':'failed'}),'attack_failed')

    def test_attack_indices_checked_and_preserved(self):
        self.assertEqual(_attack_indices([3, 0], 4).tolist(), [3, 0])
        for invalid in ([], [0, 0], [-1], [4], [True], [1.0], '1'):
            with self.subTest(invalid=invalid), self.assertRaises(JobError):
                _attack_indices(invalid, 4)
        self.assertEqual(_attack_indices(None,3).tolist(),[0,1,2])
    def test_input_path_limits(self):
        with TemporaryDirectory() as d:
            root=Path(d); (root/'a').write_text('a')
            self.assertEqual(_input_path(root,'a'),root/'a')
            with self.assertRaises(JobError): _input_path(root,'../a')
            with self.assertRaises(JobError): _input_path(root,'/etc/passwd')
    def test_no_completed_if_requested_test_failed(self):
        self.assertEqual(_test_status([{'status':'completed'},{'status':'not_supported'}]),'partial')
        self.assertEqual(_test_status([{'status':'completed'},{'status':'failed'}]),'partial')
        self.assertEqual(_test_status([{'status':'not_supported'}]),'not_supported')
        self.assertEqual(_test_status([{'status':'completed'}]),'completed')
    def test_manifest_identity_tracks_image_contents(self):
        import csv
        import numpy as np
        from PIL import Image
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/'images').mkdir()
            pic=root/'images'/'test.png'
            Image.fromarray(np.zeros((4,4,3),dtype=np.uint8)).save(pic)
            (root/'manifest.csv').write_text('id,path,label\nsample,test.png,0\n')
            spec={'kind':'manifest','manifest':'manifest.csv','root':'images'}
            old = _dataset(root,spec,1)[-1]
            Image.fromarray(np.full((4,4,3),255,dtype=np.uint8)).save(pic)
            new = _dataset(root,spec,1)[-1]
            self.assertNotEqual(old,new)

    def test_report_keeps_compare_fingerprint_without_sample_leak(self):
        import json
        from app.report import write_reports
        payload = {'status':'completed','schema_version':'1.0',
            'model': {'name':'m','input_shape':[3,32,32], 'preprocessing': {'kind':'normalize','mean':[.1,.2,.3],'std':[1.,1.,1.],'image_size':[32,32],'resize_mode':'Pillow-BILINEAR'}},
            'dataset': {'dataset_sha256':'d'*64,'indices_sha256':'i'*64,'dataset_identity_schema':'image-manifest-v1','sample_count':2},
            'class_mapping': {'mapping_sha256':'m'*64},
            'tests':[{'test_name':'corruption','status':'completed','corruption_name':'gaussian_noise','severity':1,'parameters':{'sigma':.04},'transform_library':'numpy/Pillow','transform_version':'numpy=1;Pillow=1;engine_sha256=e','seed':42,'sample_ids':['secret']}]}
        with TemporaryDirectory() as d:
            paths=write_reports(payload,d)
            result=json.loads(Path(paths['json']).read_text())
            self.assertEqual(result['model']['preprocessing']['mean'],[.1,.2,.3])
            self.assertEqual(result['dataset']['dataset_sha256'],'d'*64)
            self.assertIn('transform_version', result['tests'][0])
            self.assertNotIn('sample_ids',result['tests'][0])

    def test_host_entrypoint_rejects_unsandboxed(self):
        import os
        prev=os.environ.pop('AI_TRUST_ISOLATED_WORKER',None)
        try: self.assertEqual(main(['/work/input/job.json','/work/output']),2)
        finally:
            if prev is not None: os.environ['AI_TRUST_ISOLATED_WORKER']=prev
