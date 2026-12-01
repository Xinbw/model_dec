import json
from pathlib import Path
import tempfile
import unittest

from app.report import summarize_classification, write_reports


class MetricsTest(unittest.TestCase):
    def test_denominators_and_clean_wrong_not_robust(self):
        r = summarize_classification([0, 1, 2, 1], [0, 1, 2, 0], [1, 1, 2, 1], [0, 1, 2])
        self.assertEqual(r['clean_accuracy']['value'], .75)
        self.assertEqual(r['attack_success_rate']['numerator'], 1)
        self.assertEqual(r['attack_success_rate']['denominator'], 3)
        self.assertAlmostEqual(r['attack_success_rate']['value'], 1/3)
        self.assertEqual(r['robust_accuracy']['value'], .5)
        self.assertEqual(r['adversarial_accuracy']['value'], .75)
        self.assertEqual(r['confusion_matrix']['matrix'], [[1,0,0],[1,1,0],[0,0,1]])

    def test_skipped_wrong_is_preserved_and_not_robust(self):
        r = summarize_classification([0, 1], [0, 0], [1, None], [0, 1])
        self.assertEqual(r['attack_success_rate']['value'], 1.0)
        self.assertEqual(r['robust_accuracy']['value'], 0.0)
        self.assertEqual(r['adversarial_accuracy']['value'], 0.0)
        self.assertIn('skipped_original_errors_preserve_clean', r['attack_policy'])

    def test_unresolved_never_counted_as_robust(self):
        r = summarize_classification([0, 1], [0, 1], [1, None], [0, 1])
        self.assertEqual(r['robust_accuracy']['status'], 'partial')
        self.assertIsNone(r['robust_accuracy']['value'])
        self.assertEqual(r['unevaluated_count'], 1)
        self.assertIsNone(r['attack_success_rate']['value'])
        self.assertEqual(r['per_class'][1]['attack_success_rate']['status'], 'partial')

    def test_invalid_attack_never_counted_as_robust(self):
        r = summarize_classification([0, 1], [0, 1], [1, 1], [0, 1], invalid_mask=[True, False])
        self.assertEqual(r['invalid_count'], 1)
        self.assertEqual(r['robust_accuracy']['status'], 'partial')
        self.assertIsNone(r['robust_accuracy']['value'])

    def test_zero_denominator_not_computable(self):
        r = summarize_classification([0, 1], [1, 0], [None, None], [0, 1])
        self.assertEqual(r['attack_success_rate']['status'], 'not_computable')
        self.assertIsNone(r['attack_success_rate']['value'])
        self.assertEqual(r['attack_success_rate']['denominator'], 0)
        self.assertEqual(r['robust_accuracy']['value'], 0)

    def test_bad_shape_labels_mask_raise(self):
        with self.assertRaises(ValueError):
            summarize_classification([0], [0, 1])
        with self.assertRaises(ValueError):
            summarize_classification([0], [2], labels=[0, 1])
        with self.assertRaises(ValueError):
            summarize_classification([0], [0], [None], evaluated_mask=[True])
        with self.assertRaises(ValueError):
            summarize_classification([0], [0], [1], labels=[0, 1], evaluated_mask=[False])


class ReportTest(unittest.TestCase):
    def test_default_report_suppresses_raw_and_escapes_html(self):
        payload = {
            'title': '<script>alert(1)</script>',
            'model': {'name': '<img src=x onerror=alert(1)>', 'file_path': '/sensitive/model'},
            'tests': [{'test_name': 'FGSM', 'status': 'completed',
                       'metrics': summarize_classification([0,1],[0,1],[1,1], [0,1]),
                       'predictions': [0,1], 'samples': ['private-image']}],
            'raw_inputs': ['sensitive'],
            'notes': 'sensitive free text',
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = write_reports(payload, tmp)
            raw = Path(p['json']).read_text(encoding='utf-8')
            html = Path(p['html']).read_text(encoding='utf-8')
            data = json.loads(raw)
            self.assertNotIn('raw_inputs', data)
            self.assertNotIn('predictions', data['tests'][0])
            self.assertNotIn('samples', data['tests'][0])
            self.assertNotIn('file_path', data['model'])
            self.assertNotIn('private-image', raw + html)
            self.assertNotIn('<script>', html)
            self.assertIn('&lt;script&gt;', html)
            self.assertIn('&lt;img', html)
            self.assertIn('attack_success_rate', raw)

    def test_attack_diagnostics_and_class_counts_survive_export(self):
        payload = {'attacks': [{'method': 'autoattack_standard', 'status': 'completed',
            'settings': {'epsilon': 8 / 255, 'iterations': 10, 'autoattack_commit': 'abc'},
            'counts': {'total': 3, 'clean_correct': 2, 'successful_attacks': 1},
            'diagnostics': {'candidate_validation': {'budget_invalid': 0, 'max_linf': 0.01},
                            'per_class': {'0': {'counts': {'clean_correct': 1}}}},
            'components': {'apgd-ce': {'status': 'completed', 'candidates': 2},
                           'apgd-t': {'status': 'completed', 'candidates': 1},
                           'fab-t': {'status': 'completed', 'candidates': 1},
                           'square': {'status': 'not_executed_no_candidates', 'candidates': 0}},
            'reason': 'sensitive detail /private/path'}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write_reports(payload, tmp)
            data = json.loads(Path(p['json']).read_text(encoding='utf-8'))
            run = data['attacks'][0]
            self.assertEqual(run['settings']['iterations'], 10)
            self.assertEqual(run['counts']['successful_attacks'], 1)
            self.assertEqual(run['diagnostics']['candidate_validation']['budget_invalid'], 0)
            self.assertEqual(run['diagnostics']['per_class']['0']['counts']['clean_correct'], 1)
            self.assertEqual(run['components']['square']['status'], 'not_executed_no_candidates')
            self.assertNotIn('reason', run)

    def test_opt_in_includes_sensitive_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_reports({'samples':['example']}, tmp, allow_sensitive=True)
            r = json.loads(Path(p['json']).read_text(encoding='utf-8'))
            self.assertTrue(r['output_control']['sample_exported'])
            self.assertEqual(r['samples'], ['example'])

    def test_strict_json_rejects_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_reports({'metrics': {'value': float('nan')}}, tmp)


if __name__ == '__main__':
    unittest.main()
