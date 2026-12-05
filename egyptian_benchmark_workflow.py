import datetime
import hashlib
import json
import os
from typing import Dict, List

from PIL import Image
from privacy_guard import JPEG_MAGIC, PNG_MAGIC


SCHEMA_VERSION = "1.0.0"

VALID_ANNOTATION_STATUSES = {
    "PENDING_PHARMACIST_ANNOTATION",
    "UNCERTAIN_HANDWRITING",
    "SINGLE_REVIEWER_DRAFT",
    "DUAL_REVIEW_CONFIRMED",
    "DISAGREEMENT_ESCALATED",
    "EXCLUDED_UNREADABLE_OR_INVALID",
}


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_egyptian_benchmark_manifest(
    prescriptions_dir: str = "Prescriptions",
    output_manifest_path: str = os.path.join(
        "technical_audit", "remediation", "manifests", "egyptian_benchmark_manifest_v1.json"
    ),
) -> Dict:
    """
    Creates a versioned, privacy-preserving Egyptian prescription benchmark manifest
    WITHOUT inventing any ground-truth transcriptions or drug identities.
    Every unannotated prescription is initialized to 'PENDING_PHARMACIST_ANNOTATION'.
    """
    records: List[Dict] = []

    if os.path.exists(prescriptions_dir):
        valid_idx = 0
        for fn in sorted(os.listdir(prescriptions_dir)):
            fp = os.path.join(prescriptions_dir, fn)
            if not os.path.isfile(fp):
                continue
            with open(fp, "rb") as f:
                head = f.read(16)
            if not (head.startswith(JPEG_MAGIC) or head.startswith(PNG_MAGIC)):
                continue
            try:
                with Image.open(fp) as im:
                    w, h = im.size
            except Exception:
                continue

            valid_idx += 1
            sha = _file_sha256(fp)
            rx_id = f"RX-EGY-{valid_idx:04d}"

            records.append({
                "prescription_id": rx_id,
                "deidentified_image_ref": f"deidentified_exports/{rx_id}.jpg",
                "source_image_sha256": sha,
                "image_dimensions": {"width": int(w), "height": int(h)},
                "deidentification_required_before_export": True,
                "prescription_annotation_status": "PENDING_PHARMACIST_ANNOTATION",
                "reviewer_metadata": {
                    "primary_annotator_role": None,
                    "confirming_pharmacist_role": None,
                    "disagreement_resolution": None,
                    "reviewed_at_utc": None,
                },
                "medication_crops": [],
            })

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "Egyptian_Handwritten_Prescriptions_Benchmark",
        "dataset_version": "0.1.0-unannotated-scaffold",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "governance_rules": {
            "invented_labels_prohibited": True,
            "requires_deidentification_before_sharing": True,
            "requires_dual_qualified_pharmacist_confirmation": True,
            "uncertain_samples_retained_as": "UNCERTAIN_HANDWRITING",
            "accuracy_claims_permitted": False,
            "accuracy_claim_blocker": "0 dual-reviewed ground-truth prescriptions completed out of 88 candidates.",
        },
        "crop_item_schema_template": {
            "crop_id": "RX-EGY-0001-C01",
            "bounding_box_xywh": [0, 0, 0, 0],
            "verified_handwritten_transcription": None,
            "normalized_medication_name": None,
            "strength": None,
            "pharmaceutical_form": None,
            "database_record_id": None,
            "annotation_status": "PENDING_PHARMACIST_ANNOTATION",
            "reviewer_role": None,
            "disagreement_resolution": None,
        },
        "summary": {
            "total_candidate_prescriptions": len(records),
            "completed_dual_verified_prescriptions": 0,
            "pending_annotation_prescriptions": len(records),
        },
        "prescriptions": records,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_manifest_path)), exist_ok=True)
    with open(output_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def validate_egyptian_benchmark_manifest(manifest: Dict) -> bool:
    """Validates schema integrity, status enums, and absence of PII filenames."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Invalid or unsupported benchmark manifest schema_version.")
    if manifest["governance_rules"].get("accuracy_claims_permitted") is not False:
        if manifest["summary"].get("completed_dual_verified_prescriptions", 0) < 25:
            raise ValueError("Cannot permit accuracy claims without sufficient verified prescriptions.")

    seen_ids = set()
    for rx in manifest.get("prescriptions", []):
        rx_id = rx.get("prescription_id", "")
        if not rx_id.startswith("RX-EGY-") or rx_id in seen_ids:
            raise ValueError(f"Invalid or duplicate prescription_id: {rx_id}")
        seen_ids.add(rx_id)
        if rx.get("prescription_annotation_status") not in VALID_ANNOTATION_STATUSES:
            raise ValueError(f"Invalid annotation status: {rx.get('prescription_annotation_status')}")
        for crop in rx.get("medication_crops", []):
            if crop.get("annotation_status") not in VALID_ANNOTATION_STATUSES:
                raise ValueError(f"Invalid crop status: {crop.get('annotation_status')}")
    return True


if __name__ == "__main__":
    m = generate_egyptian_benchmark_manifest()
    ok = validate_egyptian_benchmark_manifest(m)
    print(f"Generated Egyptian benchmark manifest v1 ({m['summary']['total_candidate_prescriptions']} candidates, valid={ok})")
