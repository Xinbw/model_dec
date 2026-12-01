import unittest
import numpy as np
from app.engine import local_corruption, stable_hash, determinism_check, paired_corruption_metrics

class EngineTests(unittest.TestCase):
    def test_transform_seed_stable_and_shuffle_consistent(self):
        x=np.full((2, 8, 8, 3), .5, dtype=np.float32)
        a, meta=local_corruption(x,kind='gaussian_noise',severity=1,seed=42,sample_ids=['a','b'])
        b,_=local_corruption(x[::-1],kind='gaussian_noise',severity=1,seed=42,sample_ids=['b','a'])
        np.testing.assert_array_equal(a,b[::-1]); self.assertEqual(meta['data_kind'],'user_local_transform')
    def test_bad_inputs_fail(self):
        with self.assertRaises(ValueError): local_corruption(np.ones((1,4,4,3))*2,kind='brightness',severity=1,seed=1,sample_ids=['a'])
        with self.assertRaises(ValueError): local_corruption(np.ones((1,4,4,3)),kind='brightness',severity=2,seed=1,sample_ids=['a'])
    def test_all_transforms_shapes(self):
        x=np.full((1,8,8,3), .5, dtype=np.float32)
        for kind in ('gaussian_noise','gaussian_blur','brightness'):
            y,m=local_corruption(x,kind=kind,severity=3,seed=42,sample_ids=['x'])
            self.assertEqual(y.shape,x.shape); self.assertTrue(np.all((y>=0)&(y<=1))); self.assertNotIn('CIFAR-10-C',m['data_kind'])
    def test_aa_fail_closed_without_declaration(self):
        self.assertEqual(determinism_check(None,None,declared=False,output_type='logits',source='x')['status'],'not_supported')
    def test_hash_key_order(self):
        self.assertEqual(stable_hash({'b':2,'a':1}),stable_hash({'a':1,'b':2}))

    def test_paired_corruption_counts_and_zero_denominator(self):
        m=paired_corruption_metrics([0,1,1,0],[0,1,0,0],[1,1,1,0])
        self.assertEqual((m['clean_correct_to_error']['numerator'],m['clean_correct_to_error']['denominator']),(1,4))
        self.assertEqual((m['clean_correct_to_error_given_correct']['numerator'],m['clean_correct_to_error_given_correct']['denominator']),(1,3))
        self.assertEqual(m['paired_accuracy_drop']['numerator'],0) # one lost, one recovered
        m=paired_corruption_metrics([0],[1],[1])
        self.assertEqual(m['clean_correct_to_error_given_correct']['status'],'not_computable')
        self.assertIsNone(m['clean_correct_to_error_given_correct']['value'])
