import os
import sys
import unittest
import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from handwriting_extractor import HandwritingExtractor
from medication_segmenter import MedicationSegmenter
from privacy_guard import ImageValidationError


class TestImageProcessingStability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extractor = HandwritingExtractor()
        cls.segmenter = MedicationSegmenter()
        cls.rx_dir = os.path.join(ROOT, "Prescriptions")

    def test_01_invalid_and_empty_images_raise_controlled_error(self):
        for bad in (None, np.array([]), np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((100, 100, 2), dtype=np.uint8)):
            with self.assertRaises(ImageValidationError):
                self.extractor.validate_cv_image(bad)

    def test_02_grayscale_and_rgba_inputs_supported(self):
        gray = np.full((120, 200), 240, dtype=np.uint8)
        rgba = np.full((120, 200, 4), 240, dtype=np.uint8)
        self.assertEqual(self.extractor.validate_cv_image(gray).shape, (120, 200, 3))
        self.assertEqual(self.extractor.validate_cv_image(rgba).shape, (120, 200, 3))

    def test_03_degenerate_inverted_roi_never_crashes_segmenter(self):
        """Regression for P0-1: inverted ROI (roi_y1 >= roi_y2) must NEVER crash cv2.dilate."""
        img = np.full((400, 300, 3), 255, dtype=np.uint8)
        mask = np.zeros((400, 300), dtype=np.uint8)
        # Deliberately pass inverted / out-of-bounds ROIs
        for bad_roi in ((20, 350, 280, 100), (0, 0, 0, 0), (-50, 399, 500, 400)):
            indicators = self.segmenter.find_entry_indicators(mask, bad_roi)
            self.assertEqual(indicators, [])
            entries = self.segmenter.segment_medication_entries(img, mask, bad_roi)
            self.assertEqual(entries, [])

    def test_04_wa0040_no_longer_crashes_opencv(self):
        """Regression for P0-1 on real image Prescriptions/IMG-20261104-WA0040.jpg."""
        fp = os.path.join(self.rx_dir, "IMG-20261104-WA0040.jpg")
        if not os.path.exists(fp):
            self.skipTest("IMG-20261104-WA0040.jpg not present")
        img = cv2.imread(fp)
        img, _ = self.extractor.detect_orientation(img)
        has_blue, _ = self.extractor.has_blue_ink(img)
        mask = self.extractor.extract_blue_ink_mask(img) if has_blue else self.extractor.extract_grayscale_fallback(img)
        solid_mask, _ = self.extractor.build_solid_ink_mask(img, mask) if has_blue else (mask, None)
        roi, div_x = self.extractor.detect_writing_roi(img, solid_mask)
        self.assertGreater(roi[3] - roi[1], 30, f"Invalid ROI height: {roi}")
        entries = self.segmenter.segment_medication_entries(img, solid_mask, roi, div_x)
        self.assertIsInstance(entries, list)

    def test_05_cool_lighting_prescriptions_no_95pct_blue_washout(self):
        """Regression for P0-4: WA0036, WA0038, WA0031 previously had 86-97% blue ratio and 0 detections."""
        for fname in ("IMG-20261104-WA0036.jpg", "IMG-20261104-WA0038.jpg", "IMG-20261102-WA0031.jpg"):
            fp = os.path.join(self.rx_dir, fname)
            if not os.path.exists(fp):
                continue
            img = cv2.imread(fp)
            has_blue, ratio = self.extractor.has_blue_ink(img)
            self.assertLess(ratio, 0.25, f"{fname} still has blue washout ratio={ratio}")
            raw_m = self.extractor.extract_blue_ink_mask(img) if has_blue else self.extractor.extract_grayscale_fallback(img)
            solid_m = self.extractor.build_solid_ink_mask(img, raw_m)[0] if has_blue else raw_m
            roi, div_x = self.extractor.detect_writing_roi(img, solid_m)
            entries = self.segmenter.segment_medication_entries(img, solid_m, roi, div_x)
            self.assertGreaterEqual(len(entries), 2, f"{fname} failed to segment entries after white-balance fix")

    def test_06_sideways_prescription_wa0081_orientation_detected(self):
        """Regression for sideways 90-deg prescription IMG-20261103-WA0081.jpg."""
        fp = os.path.join(self.rx_dir, "IMG-20261103-WA0081.jpg")
        if not os.path.exists(fp):
            self.skipTest("IMG-20261103-WA0081.jpg not present")
        img = cv2.imread(fp)
        corrected, info = self.extractor.detect_orientation(img, auto_correct=True)
        self.assertNotEqual(info["orientation_status"], "UPRIGHT")
        self.assertTrue(len(info["warnings"]) >= 1)
        if info["applied_rotation_deg"] in (90, 270):
            self.assertGreater(corrected.shape[0], corrected.shape[1])

    def test_07_benchmark_test_jpg_segments_all_4_entries_cleanly(self):
        """Regression check that Test.jpg still detects all 4 Rx-anchored entries + paired instructions."""
        fp = os.path.join(self.rx_dir, "Test.jpg")
        if not os.path.exists(fp):
            self.skipTest("Test.jpg not present")
        img = cv2.imread(fp)
        h, w = img.shape[:2]
        scale = 1400 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        has_blue, ratio = self.extractor.has_blue_ink(img)
        self.assertTrue(has_blue)
        raw_m = self.extractor.extract_blue_ink_mask(img)
        solid_m, _ = self.extractor.build_solid_ink_mask(img, raw_m)
        roi, div_x = self.extractor.detect_writing_roi(img, solid_m)
        entries = self.segmenter.segment_medication_entries(img, solid_m, roi, div_x)
        self.assertEqual(len(entries), 4)
        self.assertTrue(all(e["has_instructions"] for e in entries))


if __name__ == "__main__":
    unittest.main(verbosity=2)
