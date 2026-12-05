import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app as flask_app_module
from evaluate import edit_distance
from verification_store import VerificationStore


REQUIRED_MEDICATION_SCHEMA_KEYS = {
    "medication_index",
    "raw_ocr_text",
    "normalized_ocr_text",
    "ocr_model",
    "ocr_model_confidence",
    "brand_name",
    "strength",
    "dosage_form",
    "administration_route",
    "package_type",
    "lexical_similarity",
    "candidate_rank_score",
    "form_compatibility",
    "route_compatibility",
    "package_compatibility",
    "strength_compatibility",
    "verification_status",
    "abstained",
    "verified_by_human",
}


class TestEndToEndPrescriptionAndOCR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.token = "e2e_test_reviewer_secret_99"
        flask_app_module.verification_store = VerificationStore(
            store_path=os.path.join(cls.tmp_dir.name, "e2e_verified.json"),
            reviewer_access_token=cls.token,
        )
        cls.client = flask_app_module.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_01_test_jpg_end_to_end_schema_telemetry_and_ocr_improvement(self):
        test_img = os.path.join(ROOT, "Prescriptions", "Test.jpg")
        if not os.path.exists(test_img):
            self.skipTest("Prescriptions/Test.jpg not present on disk")

        r = self.client.post("/api/sample", json={"name": "Test.jpg", "rotate": 0})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()

        # Verify stage-by-stage telemetry
        self.assertGreater(data["total_processing_ms"], 0.0)
        stages = data.get("pipeline_stages", [])
        self.assertGreaterEqual(len(stages), 5)
        for st in stages:
            self.assertIn("stage", st)
            self.assertIn("input_dimensions", st)
            self.assertIn("output_dimensions", st)
            self.assertIn("duration_ms", st)
            self.assertIn("status", st)

        items = data.get("prescriptions", [])
        self.assertEqual(len(items), 4)

        gt_path = os.path.join(ROOT, "technical_audit", "final_optimization", "test_prescription_ground_truth.json")
        with open(gt_path, "r", encoding="utf-8") as f:
            gt_data = json.load(f)
        gt_lines = [m["verbatim_latin_line"].lower() for m in gt_data["medications"]]

        total_edits = 0
        total_chars = 0
        for item, gt_l in zip(items, gt_lines):
            # Verify canonical Section 7 schema keys
            self.assertTrue(REQUIRED_MEDICATION_SCHEMA_KEYS.issubset(set(item.keys())))
            self.assertFalse(item["verified_by_human"])
            self.assertNotEqual(item["lexical_similarity"], 99.0)
            self.assertTrue(item["has_instructions"])
            self.assertIsNotNone(item["instruction_image"])

            hyp_l = (item["normalized_ocr_text"] or "").lower()
            total_edits += edit_distance(hyp_l, gt_l)
            total_chars += len(gt_l)

        micro_cer_pct = (total_edits / max(total_chars, 1)) * 100.0
        # Baseline Micro CER before deskewed compacted crops was 94.55%; verify substantial improvement!
        self.assertLess(micro_cer_pct, 65.0, f"Expected improved Micro CER < 65%, got {micro_cer_pct:.2f}%")

        # Entry #2 ('Metopsin tab') is absent from DB: verify low CER (<= 4 char edits) & safe abstention
        e2_norm = items[1]["normalized_ocr_text"].lower()
        self.assertLessEqual(edit_distance(e2_norm, "metopsin tab"), 4, f"Unexpected Entry #2 OCR: {e2_norm}")
        self.assertTrue(items[1]["abstained"])
        self.assertIsNone(items[1]["brand_name"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
