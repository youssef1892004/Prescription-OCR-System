import base64
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app as flask_app_module
from verification_store import VerificationStore

BASELINE_CRNN_SHA256 = "ee789f63fb170f440287eeb997af0a9c84a132e6b281ac3e548d37e745a001ee"
BASELINE_TROCR_SHA256 = "d51a52830c5d2575ad02d8b1b27f30bf72bf4cc9419deeaa01d95276bbb2a3cf"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_all_validations():
    rem_dir = os.path.join(ROOT, "technical_audit", "remediation")
    os.makedirs(rem_dir, exist_ok=True)

    # 1. Run full unittest discovery suite
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=os.path.join(ROOT, "tests"), pattern="test_*.py")
    stream = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=2)
    test_result = runner.run(suite)

    # 2. Verify Checkpoint & Dataset Immutability
    crnn_sha = sha256_file(os.path.join(ROOT, "best_crnn.pth"))
    trocr_sha = sha256_file(os.path.join(ROOT, "trocr_prescription_finetuned", "model.safetensors"))
    bd_root = os.path.join(ROOT, "Doctor’s Handwritten Prescription BD dataset")
    bd_counts = {
        sp: len(os.listdir(os.path.join(bd_root, sp, f"{sp.lower()}_words")))
        for sp in ("Training", "Validation", "Testing")
    }

    immutability = {
        "best_crnn_pth_unchanged": crnn_sha == BASELINE_CRNN_SHA256,
        "best_crnn_sha256": crnn_sha,
        "trocr_finetuned_unchanged": trocr_sha == BASELINE_TROCR_SHA256,
        "trocr_finetuned_sha256": trocr_sha,
        "bd_dataset_counts_unchanged": bd_counts == {"Training": 3120, "Validation": 780, "Testing": 780},
        "bd_dataset_counts": bd_counts,
        "prescriptions_total_entries_unchanged": len(os.listdir(os.path.join(ROOT, "Prescriptions"))) == 89,
    }

    # 3. End-to-End Application Workflow Validation (Isolated Verification Store)
    e2e_checks = {}
    with tempfile.TemporaryDirectory() as tmp_d:
        flask_app_module.verification_store = VerificationStore(os.path.join(tmp_d, "e2e_ver.json"))
        demo_tok = "phase9_runner_secret_tok"
        flask_app_module.verification_store = VerificationStore(
            os.path.join(tmp_d, "e2e_ver.json"),
            reviewer_access_token=demo_tok,
        )
        client = flask_app_module.app.test_client()

        # E2E A: Approved redacted sample Test.jpg -> Verify -> Retrieve
        r_samp = client.post("/api/sample", json={"name": "Test.jpg", "rotate": 0})
        samp_json = r_samp.get_json()
        entries = samp_json.get("prescriptions", [])

        # Save sanitized header-redacted screenshot evidence (patient header is blurred/masked!)
        if samp_json.get("annotated_image"):
            b64_img = samp_json["annotated_image"].split(",", 1)[1]
            with open(os.path.join(rem_dir, "sanitized_test_jpg_annotated.jpg"), "wb") as img_f:
                img_f.write(base64.b64decode(b64_img))

        any_99 = any(
            (e["path_a"]["lexical_similarity"] == 99.0 or e["path_b"]["lexical_similarity"] == 99.0)
            for e in entries
        )
        any_exact_unverified = any(
            (e["path_a"]["is_exact"] or e["path_b"]["is_exact"])
            for e in entries
        )

        # Save human verification for Entry #1 and UNKNOWN for Entry #2
        r_ver = client.post("/api/verify", json={
        r_ver = client.post(
            "/api/verify",
            headers={"X-Reviewer-Auth-Token": demo_tok},
            json={
            "prescription_id": samp_json["prescription_id"],
            "entries": {
                "Entry #1": {
                    "corrected_transcription": "Arythrex 200 mg Cap",
                    "selected_drug_name": "Arythrex 200 Mg",
                    "selected_record_id": "EDA-00800",
                    "mark_as_unknown": False,
                    "model_prediction_snapshot": entries[0]["ocr_recognition"] if entries else {},
                },
                "Entry #2": {
                    "corrected_transcription": "Metopsin tab",
                    "selected_drug_name": "UNKNOWN",
                    "mark_as_unknown": True,
                },
            },
        })
        r_ret = client.get(f"/api/verify?prescription_id={samp_json['prescription_id']}")

        e2e_checks["Test_jpg_full_workflow"] = {
            "http_status": r_samp.status_code,
            "detected_entries": samp_json.get("total_detected"),
            "no_artificial_99_score": not any_99,
            "no_unverified_is_exact": not any_exact_unverified,
            "entry_summaries": [
                {
                    "id": e["id"],
                    "raw_ocr": e["ocr_recognition"]["raw_ocr_text"],
                    "token_prob": e["ocr_recognition"]["ocr_model_confidence"],
                    "top_candidate": e[e["recommended_path"]]["matched_trade_name"],
                    "lexical_similarity": e[e["recommended_path"]]["lexical_similarity"],
                    "verification_status": e["safety_evaluation"]["verification_status"],
                    "abstained": e["safety_evaluation"]["abstained"],
                }
                for e in entries
            ],
            "human_verification_save_status": r_ver.status_code,
            "human_verification_retrieve_status": r_ret.status_code,
            "human_verification_retrieved_entries": len(r_ret.get_json().get("record", {}).get("entries", {})),
        }

        # E2E B: Real prescription edge cases via POST /api/upload (without logging PII!)
        for case_key, fname in [
            ("cool_lighting_WA0036", "IMG-20261104-WA0036.jpg"),
            ("previously_crashing_WA0040", "IMG-20261104-WA0040.jpg"),
            ("sideways_90deg_WA0081", "IMG-20261103-WA0081.jpg"),
        ]:
            fpath = os.path.join(ROOT, "Prescriptions", fname)
            with open(fpath, "rb") as f:
                raw_b = f.read()
            resp = client.post("/api/upload", data={"image": (io.BytesIO(raw_b), fname)})
            rj = resp.get_json()
            e2e_checks[case_key] = {
                "http_status": resp.status_code,
                "sanitized_prescription_id": rj.get("prescription_id"),
                "pii_filename_hidden": fname not in str(rj.get("prescription_id", "")),
                "detected_entries": rj.get("total_detected"),
                "blue_ratio_pct": rj.get("blue_ratio"),
                "orientation_status": rj.get("orientation", {}).get("orientation_status"),
                "warnings_count": len(rj.get("warnings", [])),
            }

    summary_payload = {
        "unittest_summary": {
            "tests_run": test_result.testsRun,
            "failures": len(test_result.failures),
            "errors": len(test_result.errors),
            "all_passed": test_result.wasSuccessful(),
        },
        "immutability_verification": immutability,
        "end_to_end_workflows": e2e_checks,
    }

    out_json = os.path.join(rem_dir, "regression_test_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    with open(os.path.join(rem_dir, "unittest_log.txt"), "w", encoding="utf-8") as f:
        f.write(stream.getvalue())

    print("Tests Run:", test_result.testsRun, "All Passed:", test_result.wasSuccessful())
    print("Immutability:", json.dumps(immutability, indent=2))
    print("E2E Summary:", json.dumps(e2e_checks, ensure_ascii=False, indent=2))
    if not test_result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    run_all_validations()
