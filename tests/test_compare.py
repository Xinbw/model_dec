import copy
import unittest
from app.compare import compare_reports


def report(n=8):
    return {
        'schema_version':'1.0',
        'dataset': {'name':'manifest','dataset_version':'v1','dataset_identity_schema':'image-manifest-v1','dataset_sha256':'a'*64,'indices_sha256':'b'*64,'sample_count':10},
        'class_mapping':{'class_mapping_confirmed':True,'mapping_sha256':'c'*64},
        'model':{'name':'model_one','model_sha256':'e'*64,'input_shape':[3,32,32], 'preprocessing':{'kind':'identity','mean':None,'std':None,'image_size':[32,32],'resize_mode':'Pillow-BILINEAR'}},
        'run':{'dependency_versions':[{'name':'torch','version':'2.15.0'},{'name':'Pillow','version':'11'},{'name':'numpy','version':'2'}]},
        'tests':[{'test_name':'normal','status':'completed','sample_count':10,'indices_sha256':'b'*64,
                  'metrics':{'clean_accuracy':{'status':'completed','numerator':n,'denominator':10,'value':n/10,'metric_semantics':'clean_correct / all_samples'}}}]
    }


class CompareTest(unittest.TestCase):
    def test_verified_different_model_paired(self):
        a,b=report(8),report(9); b['model']['name']='other'; b['model']['model_sha256']='f'*64
        x=compare_reports(a,b); m=x['cases'][0]['metrics'][0]
        self.assertEqual(m['comparison'],'paired'); self.assertAlmostEqual(m['delta_right_minus_left'],.1)

    def test_missing_and_mismatch_disable_delta(self):
        a,b=report(),report(); del b['dataset']['dataset_sha256']
        m=compare_reports(a,b)['cases'][0]['metrics'][0]
        self.assertEqual(m['comparison'],'side_by_side'); self.assertNotIn('delta_right_minus_left',m)
        b=report(); b['dataset']['indices_sha256']='d'*64
        self.assertNotIn('delta_right_minus_left',compare_reports(a,b)['cases'][0]['metrics'][0])

    def test_preprocess_mismatch_disables_delta(self):
        a,b=report(),report(); b['model']['preprocessing']['resize_mode']='different'
        self.assertEqual(compare_reports(a,b)['cases'][0]['comparison'],'side_by_side')

    def test_wrong_semantics_and_denominator_never_delta(self):
        a,b=report(),report(); b['tests'][0]['metrics']['clean_accuracy']['metric_semantics']='different'
        self.assertNotIn('delta_right_minus_left',compare_reports(a,b)['cases'][0]['metrics'][0])
        b=report(); b['tests'][0]['metrics']['clean_accuracy'].update(denominator=20,numerator=16,value=.8)
        self.assertNotIn('delta_right_minus_left',compare_reports(a,b)['cases'][0]['metrics'][0])

    def test_partial_and_duplicate_never_paired(self):
        a,b=report(),report(); b['tests'][0]['status']='partial'
        self.assertEqual(compare_reports(a,b)['cases'][0]['comparison'],'side_by_side')
        b=report(); b['tests'].append(copy.deepcopy(b['tests'][0]))
        self.assertEqual(compare_reports(a,b)['cases'][0]['comparison'],'side_by_side')

    def test_attack_missing_settings_never_delta(self):
        a,b=report(),report()
        for x in (a,b):
            x['tests'][0]['test_name']='pgd'; x['tests'][0]['settings']={'epsilon':8/255}
        self.assertEqual(compare_reports(a,b)['cases'][0]['comparison'],'side_by_side')

    def test_corruption_requires_exact_implementation(self):
        a,b=report(),report()
        for x in (a,b):
            x['tests'][0].update(test_name='corruption', corruption_name='brightness',severity=3,
                parameter_source='local_numpy_pillow',parameters={'value_add':.15},seed=42,
                rng_policy='sha256',transform_library='numpy/Pillow',transform_version='v1')
        b['tests'][0]['parameters']['value_add']=.14
        self.assertNotIn('delta_right_minus_left',compare_reports(a,b)['cases'][0]['metrics'][0])


if __name__ == '__main__': unittest.main()
