import copy
import datetime
import hmac
import json
import os
import secrets
from typing import Dict, Optional

from privacy_guard import sanitize_log_identifier


DEFAULT_VERIFICATION_STORE_PATH = "verified_transcriptions.json"


class VerificationAuthError(PermissionError):
    """Raised when a verification request lacks a valid reviewer token or attempts privilege spoofing."""

    def __init__(self, message: str, status_code: int = 401):
        super().__init__(message)
        self.status_code = status_code


class VerificationStore:
    """
    Stores and retrieves human-verified prescription entries while strictly
    separating model predictions from human reviewer decisions and flagging
    records as ineligible for automatic model retraining without separate consent.
    Authenticated, audit-logged human review store for the local academic demonstration.

    Security & Clinical Governance Invariants:
    - Does NOT grant pharmacist privileges by default.
    - Rejects unauthenticated or invalid-token verification attempts (VerificationAuthError).
    - Never derives reviewer authority or status from client-supplied display names or role strings.
    - Authenticates local demonstration reviewers as 'LOCAL_DEMO_REVIEWER' (never fabricates
      professional pharmacy licensure).
    - Locks 'initial_model_prediction_snapshot' as write-once immutable on first record creation,
      storing human corrections separately with full UTC revision history.
    """

    def __init__(self, store_path: str = DEFAULT_VERIFICATION_STORE_PATH):
    SERVER_ASSIGNED_ROLE = "LOCAL_DEMO_REVIEWER"
    LICENSURE_DISCLAIMER = (
        "Local academic demonstration reviewer token verified; NOT a licensed pharmacist electronic signature."
    )

    def __init__(
        self,
        store_path: str = DEFAULT_VERIFICATION_STORE_PATH,
        reviewer_access_token: Optional[str] = None,
    ):
        self.store_path = store_path
        env_tok = os.environ.get("RX_REVIEWER_ACCESS_TOKEN", "").strip()
        if reviewer_access_token is not None:
            self._access_token = str(reviewer_access_token).strip()
            self.token_source = "EXPLICIT_CONFIG"
        elif env_tok:
            self._access_token = env_tok
            self.token_source = "ENV_RX_REVIEWER_ACCESS_TOKEN"
        else:
            # Generate an ephemeral per-process token for local console demonstration;
            # never exposed via public HTTP endpoints or HTML templates.
            self._access_token = secrets.token_urlsafe(18)
            self.token_source = "EPHEMERAL_CONSOLE_TOKEN"

    @property
    def active_demo_token(self) -> str:
        """For local server startup console display and authorized test fixtures only."""
        return self._access_token

    def verify_reviewer_token(self, provided_token: Optional[str]) -> str:
        if not provided_token or not isinstance(provided_token, str) or not provided_token.strip():
            raise VerificationAuthError(
                "مصادقة المراجع مطلوبة (Missing reviewer access token)؛ لا يُسمح بتوثيق الروشتة بدون رمز صلاحية صالح.",
                status_code=401,
            )
        if not self._access_token or len(self._access_token) < 8:
            raise VerificationAuthError(
                "لم يتم تهيئة رمز صلاحية المراجع على الخادم.",
                status_code=403,
            )
        if not hmac.compare_digest(provided_token.strip().encode("utf-8"), self._access_token.encode("utf-8")):
            raise VerificationAuthError(
                "رمز صلاحية المراجع غير صحيح (Invalid reviewer access token).",
                status_code=403,
            )
        return self.SERVER_ASSIGNED_ROLE

    def _read_all(self) -> Dict:
        if not os.path.exists(self.store_path):
            return {}
        try:
            with open(self.store_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_all(self, data: Dict) -> None:
        parent = os.path.dirname(os.path.abspath(self.store_path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def save_prescription_verification(
        self,
        prescription_id: str,
        entries: Dict[str, Dict],
        reviewer_role: str = "pharmacist_reviewer",
        auth_token: Optional[str] = None,
        client_supplied_role_ignored: Optional[str] = None,
    ) -> Dict:
        # 1. Authenticate token strictly before inspecting or persisting any entries
        assigned_role = self.verify_reviewer_token(auth_token)

        if not entries or not isinstance(entries, dict):
            raise ValueError("لا توجد بنود تدقيق صالحة للحفظ.")

        safe_rx_id = sanitize_log_identifier(prescription_id)
        now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
        all_records = self._read_all()
        existing_rx = all_records.get(safe_rx_id, {})
        existing_entries = existing_rx.get("entries", {}) if isinstance(existing_rx, dict) else {}

        normalized_entries = {}
        normalized_entries = copy.deepcopy(existing_entries)
        updated_count = 0

        for entry_key, payload in entries.items():
            if not isinstance(payload, dict):
                payload = {"corrected_transcription": str(payload)}
                raise ValueError(f"تنسيق غير صالح للبند ({entry_key}).")

            corrected_text = str(payload.get("corrected_transcription", "")).strip()
            selected_drug = str(payload.get("selected_drug_name", "")).strip()
            selected_rec_id = payload.get("selected_record_id")
            reviewer_note = str(payload.get("reviewer_note", "")).strip()[:300]
            mark_unknown = bool(payload.get("mark_as_unknown", False)) or (selected_drug.upper() == "UNKNOWN")

            if not corrected_text and not selected_drug and not mark_unknown:
                continue

            decision = "MARKED_UNKNOWN" if mark_unknown else "HUMAN_VERIFIED"
            normalized_entries[str(entry_key)] = {
                "record_type": "HUMAN_VERIFICATION",
            key_str = str(entry_key)
            prev_entry = existing_entries.get(key_str)

            # Immutable original model prediction snapshot: locked on first creation, never overwritten!
            if prev_entry and "initial_model_prediction_snapshot" in prev_entry:
                immutable_snapshot = copy.deepcopy(prev_entry["initial_model_prediction_snapshot"])
                first_verified_utc = prev_entry.get("first_verified_at_utc", now_utc)
                history = list(prev_entry.get("revision_history", []))
            else:
                raw_snap = payload.get("model_prediction_snapshot", {})
                immutable_snapshot = copy.deepcopy(raw_snap) if isinstance(raw_snap, dict) else {}
                first_verified_utc = now_utc
                history = []

            decision = "MARKED_UNKNOWN" if mark_unknown else "HUMAN_REVIEWED_DEMO"
            resolved_drug = "UNKNOWN" if mark_unknown else (selected_drug or corrected_text)
            resolved_rec_id = None if mark_unknown else selected_rec_id

            human_review_obj = {
                "verification_decision": decision,
                "corrected_transcription": corrected_text,
                "selected_drug_name": "UNKNOWN" if mark_unknown else (selected_drug or corrected_text),
                "selected_record_id": None if mark_unknown else selected_rec_id,
                "reviewer_role": str(reviewer_role or "pharmacist_reviewer")[:40],
                "selected_drug_name": resolved_drug,
                "selected_record_id": resolved_rec_id,
                "reviewer_note": reviewer_note,
                "server_assigned_role": assigned_role,
                "pharmacist_licensure_verified": False,
                "verified_at_utc": now_utc,
                "model_prediction_snapshot": payload.get("model_prediction_snapshot", {}),
            }
            history.append(human_review_obj)

            normalized_entries[key_str] = {
                "record_type": "AUTHENTICATED_DEMO_REVIEW",
                "verification_decision": decision,
                "verified_by_human": True,
                "pharmacist_licensure_verified": False,
                # Backward-compatible top-level read fields
                "corrected_transcription": corrected_text,
                "selected_drug_name": resolved_drug,
                "selected_record_id": resolved_rec_id,
                "reviewer_role": assigned_role,
                "first_verified_at_utc": first_verified_utc,
                "verified_at_utc": now_utc,
                # Strictly separated immutable model prediction vs human correction
                "initial_model_prediction_snapshot": immutable_snapshot,
                "model_prediction_snapshot": immutable_snapshot,
                "human_review": human_review_obj,
                "revision_history": history,
                "eligible_for_training": False,
                "governance_note": "Decision-support audit log only; NOT approved for automatic model training.",
                "governance_note": self.LICENSURE_DISCLAIMER,
            }
            updated_count += 1

        if not normalized_entries:
        if updated_count == 0:
            raise ValueError("يرجى إدخال تصحيح نصي أو اختيار مرشح أو تحديد 'غير معروف' لبند واحد على الأقل.")

        record = {
            "prescription_id": safe_rx_id,
            "created_at_utc": existing_rx.get("created_at_utc", now_utc),
            "updated_at_utc": now_utc,
            "server_assigned_role": assigned_role,
            "pharmacist_licensure_verified": False,
            "entries": normalized_entries,
        }
        all_records[safe_rx_id] = record
        self._write_all(all_records)
        return record

    def get_prescription_verification(self, prescription_id: str) -> Optional[Dict]:
        safe_rx_id = sanitize_log_identifier(prescription_id)
        all_records = self._read_all()
        return all_records.get(safe_rx_id)
