import os
import sys
import unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ocr_models import (
    DEFAULT_PRODUCTION_MODEL_ID,
    MODEL_PROFILES,
    ModelCheckpointError,
    UnifiedOCREngine,
)


class TestModelUnification(unittest.TestCase):
    def test_01_unknown_model_id_raises_explicit_error(self):
        with self.assertRaises(ModelCheckpointError):
            UnifiedOCREngine(model_id="nonexistent_model_profile")

    def test_02_missing_local_checkpoints_fail_explicitly_without_silent_fallback(self):
        with self.assertRaises(ModelCheckpointError):
            UnifiedOCREngine(model_id="crnn_ctc_baseline", checkpoint_override="missing_weights_xyz.pth")
        with self.assertRaises(ModelCheckpointError):
            UnifiedOCREngine(model_id="trocr_bd_finetuned", checkpoint_override="missing_trocr_folder_xyz")

    def test_03_crnn_and_trocr_engines_load_and_return_genuine_probabilities(self):
        blank_crop = np.full((64, 200, 3), 255, dtype=np.uint8)
        crnn_eng = UnifiedOCREngine(model_id="crnn_ctc_baseline")
        self.assertEqual(crnn_eng.metadata()["status"], "READY")
        res_c = crnn_eng.infer_crop(blank_crop)
        self.assertEqual(res_c.model_id, "crnn_ctc_baseline")
        self.assertIsNotNone(res_c.mean_token_probability)
        self.assertGreaterEqual(res_c.mean_token_probability, 0.0)
        self.assertLessEqual(res_c.mean_token_probability, 1.0)

        trocr_eng = UnifiedOCREngine(model_id=DEFAULT_PRODUCTION_MODEL_ID)
        self.assertEqual(trocr_eng.metadata()["model_id"], "trocr_base_handwritten")
        res_t = trocr_eng.infer_crop(blank_crop)
        self.assertEqual(res_t.model_id, "trocr_base_handwritten")
        self.assertIsNotNone(res_t.mean_token_probability)
        self.assertGreaterEqual(res_t.mean_token_probability, 0.0)
        self.assertLessEqual(res_t.mean_token_probability, 1.0)

    def test_04_bd_finetuned_checkpoint_remains_available_for_experimentation(self):
        ft_dir = os.path.join(ROOT, "trocr_prescription_finetuned")
        if os.path.exists(ft_dir):
            ft_eng = UnifiedOCREngine(model_id="trocr_bd_finetuned")
            self.assertEqual(ft_eng.metadata()["checkpoint"], "trocr_prescription_finetuned")
            self.assertEqual(ft_eng.metadata()["status"], "READY")


if __name__ == "__main__":
    unittest.main(verbosity=2)
