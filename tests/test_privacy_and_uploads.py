import io
import os
import sys
import unittest
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from privacy_guard import (
    ImageValidationError,
    audit_prescriptions_directory_non_destructive,
    redact_sensitive_margins_copy,
    safe_temporary_image_file,
    sanitize_log_identifier,
    validate_uploaded_image_bytes,
)


class TestPrivacyAndUploadSecurity(unittest.TestCase):
    def _make_png_bytes(self, w=120, h=80, mode="RGB"):
        img = Image.new(mode, (w, h), color=240)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_01_empty_and_corrupt_uploads_rejected(self):
        with self.assertRaises(ImageValidationError):
            validate_uploaded_image_bytes(b"")
        with self.assertRaises(ImageValidationError):
            validate_uploaded_image_bytes(b"not_an_image_payload_12345")
        # Fake JPEG header with corrupt body
        with self.assertRaises(ImageValidationError):
            validate_uploaded_image_bytes(b"\xff\xd8\xff\xe0corrupt_body")

    def test_02_dimension_and_size_bounds_enforced(self):
        tiny = self._make_png_bytes(16, 16)
        with self.assertRaises(ImageValidationError):
            validate_uploaded_image_bytes(tiny)

        valid = self._make_png_bytes(200, 120)
        with self.assertRaises(ImageValidationError):
            validate_uploaded_image_bytes(valid, max_bytes=50)

        bgr, meta = validate_uploaded_image_bytes(valid, filename=r"C:\Users\Patient_Ahmed_Ali\rx.png")
        self.assertEqual(bgr.shape, (120, 200, 3))
        self.assertNotIn("Ahmed", meta["sanitized_id"])
        self.assertNotIn("Users", meta["sanitized_id"])

    def test_03_log_identifier_sanitizes_paths_and_pii(self):
        s = sanitize_log_identifier("/home/clinic/Patient_Mohamed_Hassan_0109999999.jpg")
        self.assertTrue(s.startswith("rx_"))
        self.assertTrue(s.endswith(".jpg"))
        self.assertNotIn("Mohamed", s)
        self.assertNotIn("0109", s)

    def test_04_safe_temporary_file_cleaned_up_on_error(self):
        captured_path = None
        try:
            with safe_temporary_image_file(".png") as tmp_path:
                captured_path = tmp_path
                self.assertTrue(os.path.exists(tmp_path))
                raise RuntimeError("Simulated processing failure")
        except RuntimeError:
            pass
        self.assertIsNotNone(captured_path)
        self.assertFalse(os.path.exists(captured_path))

    def test_05_non_destructive_redaction_preserves_original_array(self):
        orig = np.full((300, 400, 3), 255, dtype=np.uint8)
        orig[20:40, 50:200] = 10  # simulated patient header ink
        snapshot = orig.copy()
        redacted = redact_sensitive_margins_copy(orig)
        self.assertTrue(np.array_equal(orig, snapshot), "Original array must NEVER be mutated!")
        self.assertFalse(np.array_equal(redacted[:60, :], orig[:60, :]))

    def test_06_prescriptions_audit_detects_invalid_dot_outside_without_modifying(self):
        rx_dir = os.path.join(ROOT, "Prescriptions")
        if os.path.exists(rx_dir):
            rep = audit_prescriptions_directory_non_destructive(rx_dir)
            self.assertEqual(rep["valid_images"], 88)
            self.assertIn(".outside", rep["invalid_files"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
