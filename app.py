import os
from flask import Flask, jsonify, render_template, request

from ocr_models import DEFAULT_PRODUCTION_MODEL_ID, ModelCheckpointError
from prescription_pipeline import FullPrescriptionProcessor
from privacy_guard import (
    APPROVED_DEMO_SAMPLES,
    ImageValidationError,
    MAX_UPLOAD_BYTES,
    sanitize_log_identifier,
    validate_uploaded_image_bytes,
)
from verification_store import VerificationStore
from verification_store import VerificationAuthError, VerificationStore

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + (512 * 1024)

VERIFICATION_PATH = os.environ.get("RX_VERIFICATION_STORE", "verified_transcriptions.json")
verification_store = VerificationStore(store_path=VERIFICATION_PATH)

# Default to trocr_base_v2 (microsoft/trocr-base-handwritten) for full multi-word Egyptian prescriptions
_auto_default = "trocr_base_v2"
ACTIVE_MODEL_ID = os.environ.get("RX_OCR_MODEL_ID", _auto_default)
print(f"Starting Prescription OCR Server (model_id='{ACTIVE_MODEL_ID}')...")
if verification_store.token_source == "EPHEMERAL_CONSOLE_TOKEN":
    print(
        f"[Reviewer Security] Ephemeral local demo reviewer token generated for this session: "
        f"{verification_store.active_demo_token}\n"
        f"                    (Set RX_REVIEWER_ACCESS_TOKEN in environment to use a persistent token.)"
    )
pipeline = FullPrescriptionProcessor(
    primary_model_id=ACTIVE_MODEL_ID,
    eda_csv="Final_Drug_DB.csv",
    enable_crnn_baseline=os.path.isfile("best_crnn.pth"),
    crnn_weights="best_crnn.pth",
)


@app.errorhandler(413)
def handle_large_payload(_err):
    return jsonify({"error": "حجم الملف المرفوع يتجاوز الحد الأقصى المسموح (10 MB)."}), 413


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_prescription():
    """Validates uploaded image bytes, executes Dual-Path OCR, and applies clinical compatibility checks."""
    """Validates uploaded image bytes, executes Multi-Path OCR, and applies clinical compatibility checks."""
    if "image" not in request.files:
        return jsonify({"error": "لم يتم إرسال ملف الصورة"}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "اسم الملف فارغ"}), 400

    try:
        raw_rot = request.form.get("rotate", "0") or "0"
        rotate_deg = int(raw_rot)
    except ValueError:
        return jsonify({"error": "قيمة زاوية التدوير غير صالحة؛ يجب أن تكون رقماً صحيحاً (0, 90, 180, 270)."}), 400

    enable_blue = request.form.get("enable_blue_ink", "true").lower() != "false"
    enable_suppression = request.form.get("enable_printed_suppression", "true").lower() != "false"

    try:
        raw_bytes = file.read()
        bgr_img, img_meta = validate_uploaded_image_bytes(raw_bytes, filename=file.filename)
        result = pipeline.process_prescription(
            bgr_img,
            enable_blue_ink=enable_blue,
            enable_printed_suppression=enable_suppression,
            rotate_deg=rotate_deg,
            redact_headers_in_output=False,
        )
        result["prescription_id"] = img_meta["sanitized_id"]
        result["filename"] = img_meta["sanitized_id"]
        saved_ver = verification_store.get_prescription_verification(img_meta["sanitized_id"])
        result["saved_verification"] = saved_ver
        return jsonify(result)
    except ImageValidationError as val_err:
        return jsonify({"error": str(val_err)}), 400
    except Exception:
        # Never leak raw filesystem paths or internal stack traces to client responses
        return jsonify({"error": "حدث خطأ داخلي أثناء معالجة الصورة."}), 500


@app.route("/api/samples", methods=["GET"])
def list_samples():
    """Returns ONLY privacy-approved demo benchmark samples (blocks raw patient directory enumeration)."""
    available = [
        name for name in sorted(APPROVED_DEMO_SAMPLES)
        if os.path.isfile(os.path.join("Prescriptions", name))
    ]
    return jsonify({"samples": available})


@app.route("/api/sample", methods=["POST"])
def run_sample():
    """Runs the pipeline on an approved demo sample with automatic patient-header redaction."""
    data = request.get_json(silent=True) or {}
    requested = str(data.get("name", "Test.jpg")).strip()
    base_name = os.path.basename(requested)

    if requested != base_name or base_name not in APPROVED_DEMO_SAMPLES:
        return jsonify({"error": "غير مصرح بالوصول إلى هذا الملف؛ يُسمح فقط بالعينة المرجعية المعتمدة."}), 403

    try:
        rotate_deg = int(data.get("rotate", 0) or 0)
    except ValueError:
        return jsonify({"error": "قيمة زاوية التدوير غير صالحة."}), 400

    sample_path = os.path.join("Prescriptions", base_name)
    if not os.path.isfile(sample_path):
        return jsonify({"error": "العينة التجريبية غير متوفرة حالياً."}), 404

    try:
        result = pipeline.process_prescription(
            sample_path,
            rotate_deg=rotate_deg,
            redact_headers_in_output=True,
        )
        result["prescription_id"] = base_name
        result["filename"] = base_name
        result["saved_verification"] = verification_store.get_prescription_verification(base_name)
        return jsonify(result)
    except ImageValidationError as val_err:
        return jsonify({"error": str(val_err)}), 400
    except Exception:
        return jsonify({"error": "فشل تحليل العينة التجريبية."}), 500


@app.route("/api/search", methods=["POST"])
def search_drug():
    """Direct search endpoint against Final_Drug_DB with full compatibility & abstention metadata."""
    """Direct search endpoint against Final_Drug_DB with full form/route/package/strength compatibility."""
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    if not query:
        return jsonify({"matches": []})

    matches = pipeline.eda_matcher.search(query, top_k=6)
    return jsonify({"matches": matches})


@app.route("/api/verify", methods=["POST", "GET"])
def handle_verification():
    """
    POST: Saves human-verified corrections distinguishable from model predictions.
    POST: Requires valid X-Reviewer-Auth-Token / auth_token; rejects unauthenticated or spoofed roles.
          Preserves original model prediction snapshot immutably and stores human review separately.
    GET:  Retrieves saved human verification record for ?prescription_id=...
    """
    if request.method == "GET":
        rx_id = request.args.get("prescription_id", "").strip()
        if not rx_id:
            return jsonify({"error": "معرف الروشتة (prescription_id) مطلوب."}), 400
        rec = verification_store.get_prescription_verification(rx_id)
        if rec is None:
            return jsonify({"found": False, "prescription_id": sanitize_log_identifier(rx_id), "record": None}), 404
        return jsonify({"found": True, "record": rec})

    data = request.get_json(silent=True) or {}
    header_tok = request.headers.get("X-Reviewer-Auth-Token", "").strip()
    body_tok = str(data.get("auth_token", "") or "").strip()
    provided_token = header_tok or body_tok

    rx_id = str(data.get("prescription_id") or data.get("filename") or "prescription").strip()
    entries = data.get("entries", {})
    reviewer_role = str(data.get("reviewer_role", "pharmacist_reviewer"))

    try:
        saved = verification_store.save_prescription_verification(
            prescription_id=rx_id,
            entries=entries,
            reviewer_role=reviewer_role,
            auth_token=provided_token,
            client_supplied_role_ignored=data.get("reviewer_role"),
        )
        return jsonify({
            "status": "success",
            "prescription_id": saved["prescription_id"],
            "server_assigned_role": saved["server_assigned_role"],
            "pharmacist_licensure_verified": saved["pharmacist_licensure_verified"],
            "saved_entries": len(saved["entries"]),
            "record": saved,
        })
    except VerificationAuthError as auth_err:
        return jsonify({"error": str(auth_err), "auth_required": True}), auth_err.status_code
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400


@app.route("/api/stats", methods=["GET"])
def get_stats():
    """Returns explicit model configuration, database count, and device info."""
    """Returns explicit model configuration, database count, security policy, and device info."""
    info = pipeline.model_info()
    return jsonify({
        "status": "ready",
        "total_eda_drugs": info["database_records"],
        "device": info["primary_model"]["device"],
        "primary_model_id": info["primary_model"]["model_id"],
        "primary_checkpoint": info["primary_model"]["checkpoint"],
        "crnn_available": pipeline.crnn_loaded,
        "threshold_calibration": info["threshold_calibration"],
        "verification_auth_required": True,
        "default_pharmacist_privilege": False,
        "reviewer_token_mode": verification_store.token_source,
        "model_config": info,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\nPrescription OCR Web Application running at http://127.0.0.1:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
