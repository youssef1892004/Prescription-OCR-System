import os
import sys
import unittest
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dataset_integrity import build_clean_bd_manifests, compute_repaired_evaluation_report
from egyptian_benchmark_workflow import (
    generate_egyptian_benchmark_manifest,
    validate_egyptian_benchmark_manifest,
)


class TestDatasetIntegrityAndBenchmark(unittest.TestCase):
    def test_01_clean_bd_manifests_have_zero_cross_split_leakage_and_preserve_originals(self):
        summary = build_clean_bd_manifests()
        self.assertEqual(summary["cross_split_sha256_overlap_after_cleaning"], 0)
        self.assertGreaterEqual(summary["quarantined_contradictory_label_hashes"], 1)

        m_dir = os.path.join(ROOT, "technical_audit", "remediation", "manifests")
        tr = pd.read_csv(os.path.join(m_dir, "bd_clean_train.csv"))
        va = pd.read_csv(os.path.join(m_dir, "bd_clean_val.csv"))
        te = pd.read_csv(os.path.join(m_dir, "bd_clean_test.csv"))

        self.assertEqual(len(set(tr["sha256"]) & set(va["sha256"])), 0)
        self.assertEqual(len(set(tr["sha256"]) & set(te["sha256"])), 0)
        self.assertEqual(len(set(va["sha256"]) & set(te["sha256"])), 0)

        # Verify original dataset files remain 100% untouched (4,680 total)
        bd_root = os.path.join(ROOT, "Doctor’s Handwritten Prescription BD dataset")
        self.assertEqual(len(os.listdir(os.path.join(bd_root, "Training", "training_words"))), 3120)
        self.assertEqual(len(os.listdir(os.path.join(bd_root, "Validation", "validation_words"))), 780)
        self.assertEqual(len(os.listdir(os.path.join(bd_root, "Testing", "testing_words"))), 780)

    def test_02_repaired_evaluation_separates_tasks_and_computes_risk_coverage(self):
        rep = compute_repaired_evaluation_report()
        self.assertIn("crnn_ctc_baseline_clean_test", rep)
        self.assertIn("trocr_bd_finetuned_clean_test", rep)
        self.assertGreater(
            rep["task8_9_egyptian_db_matching_and_abstention"]["task8_safe_abstention_rate_on_unsupported_foreign_drugs_pct"],
            80.0,
        )
        self.assertEqual(len(rep["task10_risk_coverage_sweep_against_egyptian_db"]), 7)

    def test_03_egyptian_benchmark_manifest_valid_and_contains_zero_invented_labels(self):
        manifest = generate_egyptian_benchmark_manifest()
        self.assertTrue(validate_egyptian_benchmark_manifest(manifest))
        self.assertEqual(manifest["summary"]["total_candidate_prescriptions"], 88)
        self.assertEqual(manifest["summary"]["completed_dual_verified_prescriptions"], 0)
        self.assertFalse(manifest["governance_rules"]["accuracy_claims_permitted"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
