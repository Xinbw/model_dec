"""Optional CPU integration checks using only locally generated synthetic assets.

These directly call internal functions with trusted random test models; they do
NOT test the Docker security boundary, downloaded data or production behavior.
"""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAS_RUNTIME = all(importlib.util.find_spec(x) is not None for x in
                  ('torch', 'torchvision', 'safetensors', 'art'))

@unittest.skipUnless(HAS_RUNTIME, 'optional PyTorch/ART CPU environment unavailable')
class CpuIntegrationTest(unittest.TestCase):
    def test_synthetic_worker_evaluation_and_report(self):
        import numpy as np
        import torch
        from PIL import Image
        from torchvision.models import resnet18
        from safetensors.torch import save_file
        from app.worker import evaluate_job
        from app.report import write_reports

        torch.set_num_threads(1)
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for name in ('images','model','out'): (root/name).mkdir()
            model=resnet18(weights=None,num_classes=10).eval()
            weights=root/'model'/'random.safetensors'
            save_file(model.state_dict(),str(weights))
            images=np.random.default_rng(3).integers(0,256,size=(2,32,32,3),dtype=np.uint8)
            x=torch.from_numpy(images.transpose(0,3,1,2).copy()).float()/255
            with torch.no_grad(): labels=model(x).argmax(1).tolist()
            rows=[]
            for i,(arr,label) in enumerate(zip(images,labels)):
                Image.fromarray(arr).save(root/'images'/f'{i}.png')
                rows.append({'id':str(i),'path':f'{i}.png','label':label})
            (root/'manifest.json').write_text(json.dumps(rows),encoding='utf-8')
            job={'schema_version':'1.0',
              'model':{'factory':'torchvision_resnet18','model_version':'synthetic-v1',
                       'weights':'model/random.safetensors','weights_format':'safetensors',
                       'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
                       'num_classes':10,'input_shape':[3,32,32], 'output_type':'logits',
                       'logits_verified':True,'logits_source':'synthetic resnet18 pre-softmax',
                       'determinism':'deterministic','production_mode':'eval',
                       'preprocessing':{'kind':'identity'},'preprocessing_confirmed':True},
              'dataset':{'kind':'manifest','dataset_version':'synthetic-v1','root':'images',
                         'manifest':'manifest.json','local_perturbation_labels_confirmed':True},
              'mapping':{'class_mapping_confirmed':True,'confirmed_by':'synthetic-test',
                         'confirmed_at':'2026-11-30T20:00:00+08:00',
                         'model_version':'synthetic-v1','dataset_version':'synthetic-v1',
                         'mapping_snapshot':[{'model_index':i,'dataset_label':i,'class_name':f'c{i}'}
                                             for i in range(10)]},
              'run':{'batch_size':2,'seed':42,'device':'cpu'},
              'tests':{'clean':True,
                       'corruptions':[{'kind':n,'severity':1} for n in
                                      ('gaussian_noise','gaussian_blur','brightness')],
                       'attacks':['fgsm','pgd'],
                       'attack_config':{'epsilon':8/255,'step_size':2/255,'iterations':10}}}
            result=evaluate_job(job,input_root=root)
            self.assertEqual(result['status'],'completed')
            self.assertEqual(len(result['tests']),6)
            self.assertTrue(all(item['status']=='completed' for item in result['tests']))
            # Independent direct inference and sklearn recomputation on the same
            # synthetic inputs, labels, and class order.
            from sklearn.metrics import accuracy_score, confusion_matrix
            with torch.no_grad(): direct=model(x).argmax(1).tolist()
            normal=result['tests'][0]['metrics']
            self.assertEqual(normal['clean_accuracy']['numerator'], sum(a == b for a,b in zip(labels,direct)))
            self.assertAlmostEqual(normal['clean_accuracy']['value'],float(accuracy_score(labels,direct)),places=12)
            self.assertEqual(normal['confusion_matrix']['matrix'],confusion_matrix(labels,direct,labels=list(range(10))).tolist())
            self.assertTrue(result['dataset']['dataset_sha256'])
            reports=write_reports(result,root/'out')
            self.assertTrue(all(Path(p).is_file() for p in reports.values()))
            report=json.loads((root/'out'/'result.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'],'completed')

    @unittest.skipUnless(importlib.util.find_spec('autoattack') is not None,
                         'official AutoAttack not installed')
    def test_original_autoattack_components_on_trusted_tiny_model(self):
        import torch
        from app.attacks import run_attack, _autoattack_commit
        commit=_autoattack_commit()
        if not commit or len(commit)!=40:
            self.skipTest('no verifiable original AutoAttack git provenance')
        torch.set_num_threads(1)
        torch.manual_seed(7)
        model=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(48,10)).eval()
        x=torch.rand(2,3,4,4)
        with torch.no_grad(): y=model(x).argmax(1)
        result=run_attack(model,x,y,method='autoattack_standard',num_classes=10,
            logits_source='synthetic linear pre-softmax',deterministic_declared=True,
            config={'autoattack_commit':commit,'batch_size':2,'seed':42})
        self.assertEqual(result['status'],'completed',result.get('reason'))
        self.assertEqual(set(result['components']),{'apgd-ce','apgd-t','fab-t','square'})
        self.assertTrue(all(c['status'] in {'completed','not_executed'}
                            for c in result['components'].values()))
        # Independently call the pinned original implementation on identical
        # model/input/seed and compare aggregate predictions and denominators.
        from autoattack import AutoAttack
        from app.attacks import evaluate_attack_outcomes, validate_candidates
        original=AutoAttack(model,norm='Linf',eps=8/255,seed=42,
                            verbose=False,version='standard',device='cpu')
        adversarial=original.run_standard_evaluation(x.clone(),y.clone(),bs=2)
        valid,_=validate_candidates(x,adversarial,8/255)
        with torch.no_grad():
            clean=model(x).argmax(1).numpy()
            pred=model(adversarial).argmax(1).numpy()
        reference=evaluate_attack_outcomes(y.numpy(),clean,pred,valid)
        self.assertEqual(reference['status'],'completed')
        self.assertEqual(result['counts'],reference['counts'])
        self.assertEqual(result['metrics'],reference['metrics'])

if __name__ == '__main__':
    unittest.main()
