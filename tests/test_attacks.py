"""Tests of threat-model accounting and fail-closed behavior."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.attacks import evaluate_attack_outcomes, run_attack, validate_candidates


class AttackAccountingTests(unittest.TestCase):
    def test_correct_denominators_and_clean_incorrect_recovery(self):
        result = evaluate_attack_outcomes(
            np.array([0, 1, 1, 0]), np.array([0, 0, 1, 0]),
            np.array([1, 1, 1, 0]), np.array([True] * 4),
        )
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['counts']['clean_correct'], 3)
        self.assertEqual(result['counts']['successful_attacks'], 1)
        self.assertEqual(result['metrics']['attack_success_rate']['value'], 1 / 3)
        self.assertEqual(result['metrics']['empirical_robust_accuracy']['value'], 0.5)
        self.assertEqual(result['metrics']['post_attack_accuracy']['value'], 0.75)

    def test_zero_clean_correct_cannot_compute_success_rate(self):
        result = evaluate_attack_outcomes(np.array([0, 1]), np.array([1, 0]),
                                          np.array([1, 0]), np.array([True, True]))
        success = result['metrics']['attack_success_rate']
        self.assertIsNone(success['value'])
        self.assertEqual(success['status'], 'not_computable')
        self.assertEqual(success['denominator'], 0)
        self.assertEqual(result['metrics']['empirical_robust_accuracy']['value'], 0)

    def test_unresolved_is_not_credited_as_robust(self):
        result = evaluate_attack_outcomes(np.array([0, 1]), np.array([0, 1]),
                                          np.array([0, 1]), np.array([True, False]))
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['counts']['unresolved'], 1)
        self.assertNotIn('empirical_robust_accuracy', result['metrics'])

    def test_candidate_validity_checks_both_pixels_and_perturbation(self):
        images = np.full((4, 1, 2, 2), 0.5, dtype=np.float32)
        perturbed = images.copy()
        perturbed[1, 0, 0, 0] = 0.7
        perturbed[2, 0, 0, 0] = np.nan
        perturbed[3, 0, 0, 0] = 1.2
        valid, info = validate_candidates(images, perturbed, epsilon=0.1)
        self.assertEqual(valid.tolist(), [True, False, False, False])
        self.assertEqual(info['finite_invalid'], 1)
        self.assertEqual(info['pixel_range_invalid'], 2)
        self.assertEqual(info['budget_invalid'], 3)

    def test_missing_logits_does_not_run_attack(self):
        result = run_attack(None, np.zeros((1, 1, 2, 2)), np.array([0]),
                            method='fgsm', num_classes=2, logits_source='')
        self.assertEqual(result['status'], 'not_supported')

    def test_standard_requires_deterministic_declaration(self):
        result = run_attack(None, np.zeros((1, 1, 2, 2)), np.array([0]),
                            method='autoattack_standard', num_classes=10,
                            logits_source='audited_adapter', deterministic_declared=False)
        self.assertEqual(result['status'], 'not_supported')

    def test_bad_input_is_not_reported_safe(self):
        result = run_attack(None, np.full((1, 1, 2, 2), 2.0), np.array([0]),
                            method='fgsm', num_classes=2, logits_source='adapter')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['metrics'], {})

    @unittest.skipIf(importlib.util.find_spec('torch') is not None,
                     'specifically exercises no-torch environment')
    def test_missing_dependency_is_not_supported(self):
        result = run_attack(None, np.zeros((1, 1, 2, 2)), np.array([0]),
                            method='fgsm', num_classes=2, logits_source='adapter')
        self.assertEqual(result['status'], 'not_supported')
        self.assertIn('torch', result['reason'])
        self.assertEqual(result['metrics'], {})


if __name__ == '__main__':
    unittest.main()
