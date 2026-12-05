import io
import os
import sys
import tempfile
import unittest
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app as flask_app_module
from ocr_models import DEFAULT_PRODUCTION_MODEL_ID
from verification_store import VerificationStore


class TestAPIAndHumanVerification(unittest.TestCase):
    TEST_TOKEN = "demo_test_secret_token_2026"

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.test_store_path = os.path.join(cls.tmp_dir.name, "test_verified.json")
        flask_app_module.verification_store = VerificationStore(store_path=cls.test_store_path)
        flask_app_module.verification_store = VerificationStore(
            store_path=cls.test_store_path,
            reviewer_access_token=cls.TEST_TOKEN,
        )
        cls.client = flask_app_module.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_01_stats_exposes_explicit_unified_model(self):
    def test_01_stats_exposes_explicit_unified_model_and_zero_default_privilege(self):
        r = self.client.get("/api/stats")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["primary_model_id"], DEFAULT_PRODUCTION_MODEL_ID)
        self.assertTrue(data["crnn_available"])
        self.assertEqual(data["threshold_calibration"], "PROVISIONAL_UNCALIBRATED")
        self.assertTrue(data["verification_auth_required"])
        self.assertFalse(data["default_pharmacist_privilege"])
        # Active token must NEVER be leaked in /api/stats
        self.assertNotIn(self.TEST_TOKEN, str(data))

    def test_02_streamlit_uses_same_unified_model_configuration(self):
        with open(os.path.join(ROOT, "streamlit_app.py"), "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("DEFAULT_PRODUCTION_MODEL_ID", src)
        self.assertIn("FullPrescriptionProcessor", src)

    def test_03_invalid_uploads_and_invalid_rotation_return_clean_400_json(self):
        # Empty upload
        r1 = self.client.post("/api/upload", data={"image": (io.BytesIO(b""), "empty.jpg")})
        self.assertEqual(r1.status_code, 400)
        self.assertIn("error", r1.get_json())

        # Corrupt bytes
        r2 = self.client.post("/api/upload", data={"image": (io.BytesIO(b"not_a_jpeg"), "bad.jpg")})
        self.assertEqual(r2.status_code, 400)
        self.assertIn("error", r2.get_json())

        # Invalid non-integer rotate parameter (previously crashed with HTTP 500 ValueError!)
        img = Image.new("RGB", (120, 80), color=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        r3 = self.client.post("/api/upload", data={"image": (buf, "ok.png"), "rotate": "invalid_int"})
        self.assertEqual(r3.status_code, 400)
        self.assertIn("error", r3.get_json())

    def test_04_unauthorized_sample_access_blocked(self):
        # Path traversal blocked
        r1 = self.client.post("/api/sample", json={"name": "../app.py"})
        self.assertEqual(r1.status_code, 403)

        # Unapproved raw patient WhatsApp photo blocked from public sample endpoint
        r2 = self.client.post("/api/sample", json={"name": "IMG-20261104-WA0036.jpg"})
        self.assertEqual(r2.status_code, 403)

        # Public samples list contains ONLY approved benchmark sample(s)
        r3 = self.client.get("/api/samples")
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.get_json()["samples"], ["Test.jpg"])

    def test_05_human_verification_save_and_retrieve_end_to_end(self):
    def test_05_unauthenticated_and_invalid_token_verification_rejected(self):
        """Security: Unauthenticated requests cannot mark prescriptions verified or spoof pharmacist role."""
        spoof_payload = {
            "prescription_id": "Test.jpg",
            "reviewer_role": "licensed_clinical_pharmacist",
            "entries": {
                "Entry #1": {
                    "corrected_transcription": "Arythrex 200 mg Cap",
                    "selected_drug_name": "Arythrex 200 Mg",
                }
            },
        }
        # Missing token -> 401
        r_no_tok = self.client.post("/api/verify", json=spoof_payload)
        self.assertEqual(r_no_tok.status_code, 401)
        self.assertTrue(r_no_tok.get_json().get("auth_required"))

        # Wrong token -> 403
        r_bad_tok = self.client.post(
            "/api/verify",
            json=spoof_payload,
            headers={"X-Reviewer-Auth-Token": "wrong_secret_attempt"},
        )
        self.assertEqual(r_bad_tok.status_code, 403)

        # Confirm nothing was saved
        r_get = self.client.get("/api/verify?prescription_id=Test.jpg")
        self.assertEqual(r_get.status_code, 404)

    def test_06_authenticated_human_verification_immutability_and_role_enforcement(self):
        """Authenticated demo review stores separate corrections, locks initial snapshot, and never fabricates licensure."""
        payload = {
            "prescription_id": "Test.jpg",
            "reviewer_role": "clinical_pharmacist",
            "reviewer_role": "spoofed_chief_pharmacist",  # Must be ignored by server!
            "entries": {
                "Entry #1": {
                    "corrected_transcription": "Arythrex 200 mg Cap",
                    "selected_drug_name": "Arythrex 200 Mg",
                    "selected_record_id": "EDA-00800",
                    "selected_record_id": "EDA-00852",
                    "mark_as_unknown": False,
                    "model_prediction_snapshot": {
                        "raw_ocr_text": "Arythrex law of #",
                        "lexical_similarity": 69.6,
                        "verification_status": "LOW_CONFIDENCE",
                        "raw_ocr_text": "Arythrex 200 Cap",
                        "lexical_similarity": 100.0,
                        "verification_status": "MATCH_CANDIDATE",
                    },
                },
                "Entry #2": {
                    "corrected_transcription": "Metopsin tab",
                    "selected_drug_name": "UNKNOWN",
                    "mark_as_unknown": True,
                    "model_prediction_snapshot": {
                        "raw_ocr_text": "Metapsin",
                        "lexical_similarity": 76.5,
                        "verification_status": "LOW_CONFIDENCE",
                        "raw_ocr_text": "Metopsin tab",
                        "lexical_similarity": 73.7,
                        "verification_status": "NOT_IN_DATABASE",
                    },
                },
            },
        }
        r_save = self.client.post("/api/verify", json=payload)
        r_save = self.client.post(
            "/api/verify",
            json=payload,
            headers={"X-Reviewer-Auth-Token": self.TEST_TOKEN},
        )
        self.assertEqual(r_save.status_code, 200)
        saved_json = r_save.get_json()
        self.assertEqual(saved_json["saved_entries"], 2)
        self.assertEqual(saved_json["server_assigned_role"], "LOCAL_DEMO_REVIEWER")
        self.assertFalse(saved_json["pharmacist_licensure_verified"])

        # Retrieve via GET /api/verify
        # Attempt second update trying to mutate initial_model_prediction_snapshot
        second_payload = {
            "prescription_id": "Test.jpg",
            "entries": {
                "Entry #1": {
                    "corrected_transcription": "Arythrex 200 mg Capsule (confirmed)",
                    "selected_drug_name": "Arythrex 200 Mg",
                    "selected_record_id": "EDA-00852",
                    "model_prediction_snapshot": {
                        "raw_ocr_text": "TAMPERED_SNAPSHOT_ATTEMPT",
                        "verification_status": "TAMPERED",
                    },
                }
            },
        }
        r_save2 = self.client.post(
            "/api/verify",
            json=second_payload,
            headers={"X-Reviewer-Auth-Token": self.TEST_TOKEN},
        )
        self.assertEqual(r_save2.status_code, 200)

        r_get = self.client.get("/api/verify?prescription_id=Test.jpg")
        self.assertEqual(r_get.status_code, 200)
        rec = r_get.get_json()["record"]
        e1 = rec["entries"]["Entry #1"]
        e2 = rec["entries"]["Entry #2"]

        self.assertEqual(e1["verification_decision"], "HUMAN_VERIFIED")
        self.assertEqual(e1["selected_drug_name"], "Arythrex 200 Mg")
        self.assertEqual(e1["reviewer_role"], "LOCAL_DEMO_REVIEWER")
        self.assertFalse(e1["pharmacist_licensure_verified"])
        self.assertFalse(e1["eligible_for_training"])
        self.assertEqual(e1["model_prediction_snapshot"]["verification_status"], "LOW_CONFIDENCE")
        self.assertEqual(e1["corrected_transcription"], "Arythrex 200 mg Capsule (confirmed)")
        # Original model prediction snapshot MUST remain immutable!
        self.assertEqual(e1["initial_model_prediction_snapshot"]["raw_ocr_text"], "Arythrex 200 Cap")
        self.assertEqual(len(e1["revision_history"]), 2)
        self.assertIn("first_verified_at_utc", e1)

        self.assertEqual(e2["verification_decision"], "MARKED_UNKNOWN")
        self.assertEqual(e2["selected_drug_name"], "UNKNOWN")

    def test_06_frontend_and_report_distinguish_unverified_predictions(self):
    def test_07_search_endpoint_enforces_route_and_form_conflicts(self):
        for bad_q in ("Azopt ear drops", "Alerid eye drops", "Aloxi IV infusion", "Alimta IM injection"):
            r = self.client.post("/api/search", json={"query": bad_q})
            self.assertEqual(r.status_code, 200)
            top = r.get_json()["matches"][0]
            self.assertFalse(top["is_compatible"], f"Failed conflict rejection on /api/search for {bad_q}")
            self.assertTrue(top["abstained"])
            self.assertIsNone(top["candidate_drug_identity"])

    def test_08_frontend_and_report_distinguish_unverified_predictions(self):
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        html = r_home.get_data(as_text=True)
        self.assertIn("غير موثق بشرياً (مقترح آلي فقط)", html)
        self.assertIn("تشابه نصي", html)
        self.assertIn("saveVerifyBtn", html)
        self.assertIn("loadVerifyBtn", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
