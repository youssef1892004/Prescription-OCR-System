import base64
import io
import os
from PIL import Image
import streamlit as st

from ocr_models import DEFAULT_PRODUCTION_MODEL_ID, MODEL_PROFILES
from prescription_pipeline import FullPrescriptionProcessor
from privacy_guard import ImageValidationError, validate_uploaded_image_bytes
from verification_store import VerificationStore
from verification_store import VerificationAuthError, VerificationStore

st.set_page_config(
    page_title="Medical Prescription OCR — Decision-Support & Audit",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

store = VerificationStore()
if "verification_store" not in st.session_state:
    st.session_state["verification_store"] = VerificationStore()
store: VerificationStore = st.session_state["verification_store"]


@st.cache_resource
def get_unified_pipeline(model_id: str) -> FullPrescriptionProcessor:
    """
    Loads the exact same FullPrescriptionProcessor & UnifiedOCREngine used by Flask app.py.
    """
    return FullPrescriptionProcessor(
        primary_model_id=model_id,
        eda_csv="Final_Drug_DB.csv",
        enable_crnn_baseline=True,
        crnn_weights="best_crnn.pth",
    )


def b64_to_pil(data_url: str):
    if not data_url or "," not in data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw))


# Sidebar: Explicit Model & Preprocessing Controls
st.sidebar.title("⚙️ OCR & Safety Configuration")
model_options = ["trocr_base_handwritten", "trocr_bd_finetuned"]
default_idx = model_options.index(DEFAULT_PRODUCTION_MODEL_ID) if DEFAULT_PRODUCTION_MODEL_ID in model_options else 0
selected_model_id = st.sidebar.selectbox(
    "Active OCR Model Profile (Unified)",
    options=model_options,
    index=default_idx,
    help="Matches Flask app.py default ('trocr_base_handwritten'). Explicit selection; no silent fallback.",
)
enable_blue_ink = st.sidebar.toggle("Enable Blue-Ink Extraction (Path B)", value=True)
enable_printed_suppression = st.sidebar.toggle("Suppress Printed Template & Watermarks", value=True)
manual_rotate = st.sidebar.selectbox("Manual Orientation Override", options=[0, 90, 180, 270], index=0)

pipeline = get_unified_pipeline(selected_model_id)
m_info = pipeline.model_info()

st.sidebar.markdown("---")
st.sidebar.caption(
    f"**Active Model:** `{m_info['primary_model']['model_id']}`\n\n"
    f"**Checkpoint:** `{m_info['primary_model']['checkpoint']}`\n\n"
    f"**Baseline:** `crnn_ctc_baseline` (`best_crnn.pth`)\n\n"
    f"**Drug Records:** `{m_info['database_records']:,}`\n\n"
    f"**Thresholds:** `{m_info['threshold_calibration']}`"
)

st.title("🩺 Handwritten Prescription OCR — Clinical Decision Support")
st.warning(
    "**Clinical Decision-Support Prototype Only:** Lexical similarity is NOT clinical probability. "
    "All suggestions require review and confirmation by a licensed pharmacist against the original image."
    "Dosage form, route, packaging, and strength are validated separately. All outputs require review by a qualified pharmacist."
)

col_u1, col_u2 = st.columns([2, 1])
with col_u1:
    uploaded_file = st.file_uploader("Upload prescription image (JPEG / PNG)", type=["jpg", "jpeg", "png"])
with col_u2:
    st.write("Approved redacted benchmark sample:")
    use_sample = st.button("Load 'Test.jpg' (Header Redacted)")

result = None
rx_id = None

if use_sample:
    sample_path = os.path.join("Prescriptions", "Test.jpg")
    if os.path.isfile(sample_path):
        result = pipeline.process_prescription(
            sample_path,
            enable_blue_ink=enable_blue_ink,
            enable_printed_suppression=enable_printed_suppression,
            rotate_deg=manual_rotate,
            redact_headers_in_output=True,
        )
        rx_id = "Test.jpg"
    else:
        st.error("Benchmark sample Test.jpg not found.")
elif uploaded_file is not None:
    try:
        bgr, meta = validate_uploaded_image_bytes(uploaded_file.read(), filename=uploaded_file.name)
        result = pipeline.process_prescription(
            bgr,
            enable_blue_ink=enable_blue_ink,
            enable_printed_suppression=enable_printed_suppression,
            rotate_deg=manual_rotate,
            redact_headers_in_output=False,
        )
        rx_id = meta["sanitized_id"]
    except ImageValidationError as err:
        st.error(f"Upload Validation Error: {err}")

if result is not None:
    st.info(
        f"**Prescription ID:** `{rx_id}` | **Mode:** {result['mode']} | "
        f"**Detected Entries:** {result['total_detected']} | "
        f"**Orientation:** `{result['orientation']['orientation_status']}`"
        f"**Processing Time:** `{result['total_processing_ms']} ms`"
    )
    for w_msg in result.get("warnings", []):
        st.warning(w_msg)

    with st.expander("🔬 Visual Preprocessing & Segmentation Stages", expanded=False):
    with st.expander("🔬 Visual Preprocessing, Segmentation & Stage Telemetry", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.caption("1. Input / Header-Sanitized View")
            st.image(b64_to_pil(result["original_image"]), use_container_width=True)
        with c2:
            st.caption("2. Printed-Suppressed Ink Layer")
            st.caption("2. Feathered Blue-Ink Layer")
            st.image(b64_to_pil(result["suppressed_image"]), use_container_width=True)
        with c3:
            st.caption("3. Detected Medication & Instruction Boxes")
            st.image(b64_to_pil(result["annotated_image"]), use_container_width=True)
        st.json(result.get("pipeline_stages", []))

    st.subheader("📋 Extracted Medication Candidates & Human Verification")
    st.subheader("📋 Extracted Medication Candidates & Authenticated Demo Review")
    verification_payload = {}

    for item in result.get("prescriptions", []):
        eid = item["id"]
        rec_key = item["recommended_path"]
        primary = item[rec_key]
        safety = item["safety_evaluation"]

        st.markdown(f"#### Entry #{eid} — Safety State: `{safety['verification_status']}` ({safety['status_label_ar']})")
        col_a, col_b, col_c = st.columns([1, 1.2, 1.3])
        col_a, col_b, col_c = st.columns([1, 1.3, 1.2])

        with col_a:
            st.markdown("**A. OCR Recognition**")
            st.image(b64_to_pil(primary["crop_image"]), use_container_width=True)
            st.write(f"Raw OCR: `{primary['raw_ocr_text']}`")
            st.write(f"Token Prob: `{primary['ocr_model_confidence']}`")
            if item.get("instruction_image"):
                st.caption("Paired Arabic Dosage Crop:")
                st.image(b64_to_pil(item["instruction_image"]), use_container_width=True)

        with col_b:
            st.markdown("**B. Medication Candidates**")
            st.markdown("**B. Pharmaceutical Compatibility**")
            st.write(f"**Top Candidate:** {primary['matched_trade_name']} (`{primary.get('record_id') or 'N/A'}`)")
            st.write(f"**Form / Strength:** {primary['drug_form']} | {primary['strength']}")
            st.write(
                f"**DB Form / Route / Pkg / Strength:** "
                f"`{primary.get('dosage_form') or '-'}` | `{primary.get('administration_route') or '-'}` | "
                f"`{primary.get('package_type') or '-'}` | `{primary.get('strength') or '-'}`"
            )
            st.write(f"**Lexical Similarity:** `{primary['lexical_similarity']}%` *(Not clinical probability)*")
            st.write(
                f"**Compatibility:** Form=`{primary['dosage_form_compatibility']}` | "
                f"Strength=`{primary['strength_compatibility']}`"
                f"**Checks:** Form=`{primary['form_compatibility']}` | Route=`{primary['route_compatibility']}` | "
                f"Pkg=`{primary['package_compatibility']}` | Strength=`{primary['strength_compatibility']}`"
            )
            st.caption(safety["note"])

        with col_c:
            st.markdown("**C. Human Reviewer Verification**")
            st.markdown("**C. Authenticated Reviewer Correction**")
            corr_txt = st.text_input(f"Corrected Transcription (#{eid})", key=f"corr_{eid}")
            cand_choices = ["(Select or leave blank)", "UNKNOWN"] + [
                primary["matched_trade_name"]
            ] + [a["trade_name"] for a in primary.get("alternatives", [])]
            sel_cand = st.selectbox(f"Verified Drug Identity (#{eid})", options=cand_choices, key=f"sel_{eid}")
            sel_cand = st.selectbox(f"Reviewed Drug Identity (#{eid})", options=cand_choices, key=f"sel_{eid}")
            if corr_txt.strip() or sel_cand != "(Select or leave blank)":
                verification_payload[f"Entry #{eid}"] = {
                    "corrected_transcription": corr_txt.strip(),
                    "selected_drug_name": "" if sel_cand == "(Select or leave blank)" else sel_cand,
                    "mark_as_unknown": sel_cand == "UNKNOWN",
                    "model_prediction_snapshot": {
                        "raw_ocr_text": primary["raw_ocr_text"],
                        "top_candidate": primary["matched_trade_name"],
                        "lexical_similarity": primary["lexical_similarity"],
                        "verification_status": safety["verification_status"],
                    },
                }
        st.markdown("---")

    if st.button("💾 Save Human Verification Record"):
    reviewer_tok = st.text_input(
        "Reviewer Access Token (required — authenticates as LOCAL_DEMO_REVIEWER, not a licensed pharmacist signature)",
        type="password",
    )
    if st.button("💾 Save Authenticated Review Record"):
        try:
            saved = store.save_prescription_verification(rx_id, verification_payload)
            st.success(f"Saved human verification for `{saved['prescription_id']}` ({len(saved['entries'])} entries).")
        except ValueError as ve:
            st.error(str(ve))
            saved = store.save_prescription_verification(rx_id, verification_payload, auth_token=reviewer_tok)
            st.success(
                f"Saved review for `{saved['prescription_id']}` under role `{saved['server_assigned_role']}` "
                f"({len(saved['entries'])} entries)."
            )
        except (VerificationAuthError, ValueError) as err:
            st.error(str(err))
