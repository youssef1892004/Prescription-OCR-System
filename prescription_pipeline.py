import base64
import os
import time
from typing import Dict, List, Optional
import cv2
import numpy as np
from PIL import Image

from egyptian_drug_matcher import EgyptianDrugMatcher
from handwriting_extractor import HandwritingExtractor
from medication_segmenter import MedicationSegmenter
from ocr_models import (
    DEFAULT_PRODUCTION_MODEL_ID,
    ModelCheckpointError,
    UnifiedOCREngine,
)
from pharmaceutical_parser import parse_prescription_query
from privacy_guard import (
    ImageValidationError,
    redact_sensitive_margins_copy,
)


class FullPrescriptionProcessor:
    """
    Unified, safety-hardened End-to-End Prescription OCR & Decision-Support Pipeline.
    Shared identically by Flask (`app.py`), Streamlit (`streamlit_app.py`), and CLI tools.
    """

    def __init__(
        self,
        primary_model_id: str = DEFAULT_PRODUCTION_MODEL_ID,
        primary_checkpoint_override: Optional[str] = None,
        eda_csv: str = "Final_Drug_DB.csv",
        enable_crnn_baseline: bool = True,
        crnn_weights: str = "best_crnn.pth",
    ):
        self.eda_matcher = EgyptianDrugMatcher(csv_path=eda_csv)

        self.ocr_engine = UnifiedOCREngine(
            model_id=primary_model_id,
            checkpoint_override=primary_checkpoint_override,
        )
        self.trocr_variant = f"{self.ocr_engine.model_id} ({self.ocr_engine.checkpoint})"
        self.device = self.ocr_engine.device

        self.crnn_engine: Optional[UnifiedOCREngine] = None
        self.crnn_loaded = False
        if enable_crnn_baseline:
            if not os.path.exists(crnn_weights):
                raise ModelCheckpointError(
                    f"CRNN baseline enabled, but checkpoint '{crnn_weights}' is missing."
                )
            self.crnn_engine = UnifiedOCREngine(
                model_id="crnn_ctc_baseline",
                checkpoint_override=crnn_weights,
                device=str(self.device),
            )
            self.crnn_loaded = True

        self.extractor = HandwritingExtractor()
        self.segmenter = MedicationSegmenter()

    def model_info(self) -> Dict:
        return {
            "primary_model": self.ocr_engine.metadata(),
            "crnn_baseline": self.crnn_engine.metadata() if self.crnn_engine else None,
            "database_records": len(self.eda_matcher.drugs),
            "threshold_calibration": self.eda_matcher.THRESHOLD_CALIBRATION_STATUS,
        }

    @staticmethod
    def to_base64(cv_img: Optional[np.ndarray]) -> Optional[str]:
        if cv_img is None or cv_img.size == 0:
            return None
        ok, buf = cv2.imencode(".jpg", cv_img)
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

    @staticmethod
    def _rotate_image(img_bgr: np.ndarray, rotate_deg: int) -> np.ndarray:
        deg = int(rotate_deg) % 360
        if deg == 90:
            return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
        if deg == 180:
            return cv2.rotate(img_bgr, cv2.ROTATE_180)
        if deg == 270:
            return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if deg == 0:
            return img_bgr
        raise ImageValidationError(f"زاوية التدوير غير مدعومة ({rotate_deg})؛ المسموح: 0, 90, 180, 270.")

    def _format_path_result(
        self,
        ocr_res,
        matches: List[Dict],
        display_crop_img: np.ndarray,
        compacted_ocr_crop: Optional[np.ndarray] = None,
    ) -> Dict:
        best = matches[0]
        raw_alts = best.get("reference_candidates") if best.get("abstained") and best.get("reference_candidates") else matches[1:]
        alternatives = [
            {
                "record_id": alt.get("record_id"),
                "trade_name": alt["trade_name"],
                "drug_form": alt["drug_form"],
                "dosage_form": alt.get("dosage_form"),
                "administration_route": alt.get("administration_route"),
                "package_type": alt.get("package_type"),
                "strength": alt.get("strength", "غير محدد"),
                "lexical_similarity": float(alt.get("lexical_similarity", 0.0)),
                "confidence": float(alt.get("lexical_similarity", 0.0)),
                "form_compatibility": alt.get("form_compatibility"),
                "dosage_form_compatibility": alt.get("form_compatibility"),
                "route_compatibility": alt.get("route_compatibility"),
                "package_compatibility": alt.get("package_compatibility"),
                "strength_compatibility": alt.get("strength_compatibility"),
                "is_compatible": bool(alt.get("is_compatible", False)),
                "verification_status": alt.get("verification_status"),
                "status": alt["status"],
            }
            for alt in raw_alts
            if alt.get("record_id") is not None
        ][:3]

        return {
            "ocr_model_id": ocr_res.model_id,
            "decoding_mode": ocr_res.decoding_mode,
            "raw_ocr_text": ocr_res.raw_text,
            "ocr_text": ocr_res.normalized_text,
            "normalized_ocr_text": ocr_res.normalized_text,
            "ocr_model_confidence": ocr_res.mean_token_probability,
            "ocr_min_token_confidence": ocr_res.min_token_probability,
            "ocr_warnings": ocr_res.warnings,
            "record_id": best.get("record_id"),
            "matched_trade_name": best["trade_name"],
            "brand_name": best.get("brand_name"),
            "candidate_drug_identity": best.get("candidate_drug_identity"),
            "base_brand": best.get("base_brand"),
            "drug_form": best["drug_form"],
            "dosage_form": best.get("dosage_form"),
            "administration_route": best.get("administration_route"),
            "package_type": best.get("package_type"),
            "strength": best.get("strength", "غير محدد"),
            "extracted_brand": best.get("extracted_brand"),
            "extracted_strength": best.get("extracted_strength"),
            "extracted_form": best.get("extracted_form"),
            "extracted_route": best.get("extracted_route"),
            "extracted_package": best.get("extracted_package"),
            "available_strengths": best.get("available_strengths", []),
            "lexical_similarity": float(best.get("lexical_similarity", 0.0)),
            "candidate_rank_score": float(best.get("candidate_rank_score", 0.0)),
            "confidence": float(best.get("lexical_similarity", 0.0)),
            "form_compatibility": best.get("form_compatibility"),
            "dosage_form_compatibility": best.get("form_compatibility"),
            "route_compatibility": best.get("route_compatibility"),
            "package_compatibility": best.get("package_compatibility"),
            "strength_compatibility": best.get("strength_compatibility"),
            "is_compatible": bool(best.get("is_compatible", False)),
            "abstained": bool(best.get("abstained", True)),
            "verification_status": best.get("verification_status"),
            "status": best["status"],
            "is_exact": False,
            "verified_by_human": False,
            "is_human_verified": False,
            "note": best.get("note", ""),
            "alternatives": alternatives,
            "crop_image": self.to_base64(display_crop_img),
            "compacted_ocr_crop": self.to_base64(compacted_ocr_crop) if compacted_ocr_crop is not None else None,
        }

    def process_prescription(
        self,
        image_input,
        enable_blue_ink: bool = True,
        enable_printed_suppression: bool = True,
        rotate_deg: int = 0,
        auto_orient: bool = True,
        redact_headers_in_output: bool = False,
        trocr_beams: int = 3,
    ) -> Dict:
        """
        Executes validated, stage-instrumented, multi-path OCR & strict pharmaceutical compatibility checks.
        """
        t_pipeline_start = time.perf_counter()
        stages: List[Dict] = []

        # Stage 1: Image Validation
        t0 = time.perf_counter()
        if isinstance(image_input, str):
            if not os.path.isfile(image_input):
                raise ImageValidationError("ملف الصورة المطلوب غير موجود.")
            img_bgr = cv2.imread(image_input)
        elif isinstance(image_input, Image.Image):
            img_bgr = cv2.cvtColor(np.array(image_input.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            img_bgr = image_input
        else:
            raise ImageValidationError("نوع مدخل الصورة غير مدعوم.")

        img_bgr = self.extractor.validate_cv_image(img_bgr)
        h_in, w_in = img_bgr.shape[:2]
        stages.append({
            "stage": "image_validation",
            "input_dimensions": [int(w_in), int(h_in)],
            "output_dimensions": [int(w_in), int(h_in)],
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": "OK",
            "diagnostic_note": "3-channel uint8 BGR array validated.",
        })

        pipeline_warnings: List[str] = []

        # Stage 2: Orientation Correction
        t0 = time.perf_counter()
        if rotate_deg:
            img_bgr = self._rotate_image(img_bgr, int(rotate_deg))
            orientation_info = {
                "applied_rotation_deg": int(rotate_deg) % 360,
                "orientation_status": "MANUAL_ROTATION",
                "warnings": [],
            }
        elif auto_orient:
            img_bgr, orientation_info = self.extractor.detect_orientation(img_bgr, auto_correct=True)
            pipeline_warnings.extend(orientation_info.get("warnings", []))
        else:
            orientation_info = {"applied_rotation_deg": 0, "orientation_status": "UNCHECKED", "warnings": []}

        h, w = img_bgr.shape[:2]
        max_dim = 1400
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = img_bgr.shape[:2]

        stages.append({
            "stage": "orientation_and_scaling",
            "input_dimensions": [int(w_in), int(h_in)],
            "output_dimensions": [int(w), int(h)],
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": "OK" if orientation_info["orientation_status"] == "UPRIGHT" else "ADJUSTED",
            "diagnostic_note": f"orientation={orientation_info['orientation_status']}",
        })

        # Stage 3 & 4: Preprocessing & Handwriting Extraction
        t0 = time.perf_counter()
        has_blue, blue_ratio = self.extractor.has_blue_ink(img_bgr)
        _, gray_enhanced = self.extractor.normalize_illumination(img_bgr)

        use_blue_path = bool(enable_blue_ink and has_blue)
        extraction_status = "OK"
        if use_blue_path:
            raw_blue_mask = self.extractor.extract_blue_ink_mask(img_bgr)
            handwriting_mask, _ = self.extractor.build_solid_ink_mask(img_bgr, raw_blue_mask)
            if np.count_nonzero(handwriting_mask) < 50:
                use_blue_path = False
                extraction_status = "FALLBACK_GRAYSCALE"
                handwriting_mask = self.extractor.extract_grayscale_fallback(img_bgr)
                suppressed_img = gray_enhanced
                mode_name = "التدرج الرمادي المحسّن (تحويل تلقائي آمن)"
                pipeline_warnings.append("نسبة الحبر الأزرق ضئيلة؛ تم التحويل التلقائي إلى مسار التدرج الرمادي.")
            else:
                suppressed_img = (
                    self.extractor.suppress_printed_text(img_bgr, raw_blue_mask)
                    if enable_printed_suppression
                    else img_bgr
                )
                mode_name = "عزل الحبر الأزرق المتدرج وحجب المطبوعات (متوازن الإضاءة)"
        else:
            extraction_status = "GRAYSCALE_PATH"
            handwriting_mask = self.extractor.extract_grayscale_fallback(img_bgr)
            suppressed_img = gray_enhanced
            mode_name = "التدرج الرمادي المحسّن"
            if enable_blue_ink and not has_blue:
                pipeline_warnings.append("لم يتم رصد حبر قلم أزرق كافٍ؛ تم تفعيل مسار الحبر الداكن/الرمادي تلقائياً.")

        stages.append({
            "stage": "preprocessing_and_handwriting_extraction",
            "input_dimensions": [int(w), int(h)],
            "output_dimensions": [int(w), int(h)],
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": extraction_status,
            "diagnostic_note": f"has_blue_ink={has_blue}, blue_ratio_pct={round(blue_ratio * 100, 2)}",
        })

        # Stage 5: ROI & Medication Segmentation
        t0 = time.perf_counter()
        writing_roi, divider_x = self.extractor.detect_writing_roi(img_bgr, handwriting_mask)
        entries = self.segmenter.segment_medication_entries(img_bgr, handwriting_mask, writing_roi, divider_x)
        if not entries:
            pipeline_warnings.append("لم يتم اكتشاف أسطر دوائية واضحة داخل منطقة الكتابة.")

        stages.append({
            "stage": "medication_segmentation",
            "input_dimensions": [int(writing_roi[2] - writing_roi[0]), int(writing_roi[3] - writing_roi[1])],
            "output_dimensions": {"entries_detected": len(entries)},
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": "OK" if entries else "EMPTY",
            "diagnostic_note": f"mode={entries[0]['segmentation_mode'] if entries else 'NONE'}, entries={len(entries)}",
        })

        display_base = (
            redact_sensitive_margins_copy(img_bgr, header_y2=writing_roi[1])
            if redact_headers_in_output
            else img_bgr.copy()
        )
        annotated_img = display_base.copy()
        rx_x1, rx_y1, rx_x2, rx_y2 = writing_roi
        cv2.rectangle(annotated_img, (rx_x1, rx_y1), (rx_x2, rx_y2), (255, 140, 0), 2)
        if divider_x < w:
            cv2.line(annotated_img, (divider_x, 0), (divider_x, h), (0, 165, 255), 2)

        # Stage 6..9: Multi-Path OCR Inference, Parsing, DB Matching & Compatibility Evaluation
        t_ocr_total = 0.0
        t_match_total = 0.0
        results: List[Dict] = []

        for e in entries:
            eid = e["entry_id"]
            drug_box = e["drug_box"]
            band_box = e.get("band_box", drug_box)

            # Original uncompacted handwriting crops (preserved for pharmacist visual verification)
            orig_crop_gray = self.segmenter.crop_padded(gray_enhanced, drug_box)
            orig_crop_blue = self.segmenter.crop_padded(suppressed_img, drug_box)

            # Deskewed + horizontally whitespace-compacted line crops (prevents 12:1 ViT aspect crushing)
            comp_gray, comp_meta_a = self.segmenter.extract_compacted_line_crop(gray_enhanced, handwriting_mask, band_box)
            comp_blue, comp_meta_b = (
                self.segmenter.extract_compacted_line_crop(
                    suppressed_img, handwriting_mask, band_box, skew_deg=comp_meta_a.get("skew_deg")
                )
                if use_blue_path
                else (comp_gray, comp_meta_a)
            )

            t_o = time.perf_counter()
            ocr_res_a = self.ocr_engine.infer_crop(comp_gray, num_beams=trocr_beams, apply_line_aspect_pad=True)
            ocr_res_b = (
                self.ocr_engine.infer_crop(comp_blue, num_beams=trocr_beams, apply_line_aspect_pad=True)
                if use_blue_path
                else ocr_res_a
            )
            crnn_res = (
                self.crnn_engine.infer_crop(comp_blue if use_blue_path else comp_gray)
                if (self.crnn_loaded and self.crnn_engine is not None)
                else None
            )
            t_ocr_total += (time.perf_counter() - t_o)

            t_m = time.perf_counter()
            matches_a = self.eda_matcher.search(
                ocr_res_a.normalized_text,
                top_k=3,
                ocr_token_probability=ocr_res_a.mean_token_probability,
            )
            path_a_data = self._format_path_result(ocr_res_a, matches_a, orig_crop_gray, compacted_ocr_crop=comp_gray)

            if use_blue_path:
                matches_b = self.eda_matcher.search(
                    ocr_res_b.normalized_text,
                    top_k=3,
                    ocr_token_probability=ocr_res_b.mean_token_probability,
                )
                path_b_data = self._format_path_result(ocr_res_b, matches_b, orig_crop_blue, compacted_ocr_crop=comp_blue)
            else:
                path_b_data = path_a_data

            crnn_summary = None
            if crnn_res is not None:
                crnn_matches = self.eda_matcher.search(
                    crnn_res.normalized_text,
                    top_k=1,
                    ocr_token_probability=crnn_res.mean_token_probability,
                )
                crnn_top = crnn_matches[0]
                crnn_summary = {
                    "model_id": crnn_res.model_id,
                    "ocr_text": crnn_res.normalized_text,
                    "ocr_model_confidence": crnn_res.mean_token_probability,
                    "matched_trade_name": crnn_top["trade_name"],
                    "lexical_similarity": float(crnn_top.get("lexical_similarity", 0.0)),
                    "verification_status": crnn_top.get("verification_status"),
                }
            t_match_total += (time.perf_counter() - t_m)

            # Evaluate genuine agreement across preprocessing paths & models (never assumed!)
            parsed_a = parse_prescription_query(path_a_data["normalized_ocr_text"])
            parsed_b = parse_prescription_query(path_b_data["normalized_ocr_text"])
            paths_agree = bool(parsed_a.brand_query and parsed_a.brand_query == parsed_b.brand_query)
            crnn_agrees = bool(
                crnn_summary
                and parsed_b.brand_query
                and crnn_summary["ocr_text"].strip().lower() == parsed_b.brand_query
            )

            score_a = path_a_data["candidate_rank_score"] * (path_a_data["ocr_model_confidence"] or 0.5)
            score_b = path_b_data["candidate_rank_score"] * (path_b_data["ocr_model_confidence"] or 0.5)
            if not use_blue_path:
                recommended_key = "path_a"
            elif path_a_data["is_compatible"] and not path_b_data["is_compatible"]:
                recommended_key = "path_a"
            elif (not path_a_data["abstained"]) and (score_a > score_b + 3.0):
                recommended_key = "path_a"
            else:
                recommended_key = "path_b"

            primary = path_b_data if recommended_key == "path_b" else path_a_data
            secondary = path_a_data if recommended_key == "path_b" else path_b_data
            parsed_primary = parsed_b if recommended_key == "path_b" else parsed_a

            # Preserve disagreement explicitly: if the two paths propose DIFFERENT compatible medications,
            # force human review rather than silently picking one!
            disagreement_forced_review = False
            if (
                use_blue_path
                and primary.get("candidate_drug_identity")
                and secondary.get("candidate_drug_identity")
                and primary["candidate_drug_identity"] != secondary["candidate_drug_identity"]
            ):
                disagreement_forced_review = True
                primary["verification_status"] = "AMBIGUOUS"
                primary["abstained"] = True
                primary["is_compatible"] = False
                primary["brand_name"] = None
                primary["candidate_drug_identity"] = None
                primary["note"] = (
                    f"تعارض بين مساري المعالجة (Path A vs Path B)؛ تم تعليق التحديد التلقائي ويلزم مراجعة الصيدلي."
                )

            dx, dy, dw, dh = drug_box
            box_color = (30, 136, 229) if not primary["abstained"] else (0, 140, 255)
            cv2.rectangle(annotated_img, (dx, dy), (dx + dw, dy + dh), box_color, 2)
            cv2.putText(
                annotated_img,
                f"#{eid} [{primary['verification_status']}]",
                (dx + 2, max(22, dy - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2,
            )

            if e["rx_box"]:
                sx, sy, sw, sh = e["rx_box"]
                cv2.rectangle(annotated_img, (sx, sy), (sx + sw, sy + sh), (180, 0, 180), 2)

            inst_b64 = None
            if e["has_instructions"] and e["instruction_box"]:
                ix, iy, iw, ih = e["instruction_box"]
                cv2.rectangle(annotated_img, (ix, iy), (ix + iw, iy + ih), (0, 140, 255), 2)
                inst_crop = self.segmenter.crop_padded(display_base, e["instruction_box"])
                inst_b64 = self.to_base64(inst_crop)

            results.append({
                # Section 7 Canonical Per-Medication Schema
                "id": eid,
                "medication_index": eid,
                "raw_ocr_text": primary["raw_ocr_text"],
                "normalized_ocr_text": primary["normalized_ocr_text"],
                "ocr_model": primary["ocr_model_id"],
                "ocr_model_confidence": primary["ocr_model_confidence"],
                "brand_name": primary["brand_name"],
                "extracted_brand_query": parsed_primary.brand_query or None,
                "strength": primary["extracted_strength"] or (primary["strength"] if not primary["abstained"] else None),
                "dosage_form": primary["extracted_form"] or (primary["dosage_form"] if not primary["abstained"] else None),
                "administration_route": primary["extracted_route"] or (primary["administration_route"] if not primary["abstained"] else None),
                "package_type": primary["extracted_package"] or (primary["package_type"] if not primary["abstained"] else None),
                "lexical_similarity": primary["lexical_similarity"],
                "candidate_rank_score": primary["candidate_rank_score"],
                "form_compatibility": primary["form_compatibility"],
                "route_compatibility": primary["route_compatibility"],
                "package_compatibility": primary["package_compatibility"],
                "strength_compatibility": primary["strength_compatibility"],
                "verification_status": primary["verification_status"],
                "abstained": primary["abstained"],
                "verified_by_human": False,
                "is_human_verified": False,
                # Extended segmentation, agreement & UI details
                "segmentation_mode": e.get("segmentation_mode", "RX_ANCHORED"),
                "deskew_angle_deg": comp_meta_b.get("skew_deg", 0.0),
                "segmented_token_clusters": comp_meta_b.get("token_count", 1),
                "drug_box": [int(v) for v in drug_box],
                "recommended_path": recommended_key,
                "model_agreement": {
                    "paths_agree_on_brand": paths_agree,
                    "crnn_agrees_with_primary": crnn_agrees,
                    "disagreement_forced_review": disagreement_forced_review,
                },
                "ocr_recognition": {
                    "model_id": primary["ocr_model_id"],
                    "decoding_mode": primary["decoding_mode"],
                    "raw_ocr_text": primary["raw_ocr_text"],
                    "normalized_ocr_text": primary["normalized_ocr_text"],
                    "ocr_model_confidence": primary["ocr_model_confidence"],
                    "warnings": primary["ocr_warnings"],
                },
                "safety_evaluation": {
                    "verification_status": primary["verification_status"],
                    "status_label_ar": primary["status"],
                    "abstained": primary["abstained"],
                    "is_compatible": primary["is_compatible"],
                    "form_compatibility": primary["form_compatibility"],
                    "dosage_form_compatibility": primary["form_compatibility"],
                    "route_compatibility": primary["route_compatibility"],
                    "package_compatibility": primary["package_compatibility"],
                    "strength_compatibility": primary["strength_compatibility"],
                    "verified_by_human": False,
                    "is_human_verified": False,
                    "note": primary["note"],
                },
                "path_b": path_b_data,
                "path_a": path_a_data,
                "crnn_baseline": crnn_summary,
                "has_instructions": bool(e["has_instructions"]),
                "arabic_instruction_status": (
                    "IMAGE_CROP_EXTRACTED_REQUIRES_PHARMACIST_READING"
                    if e["has_instructions"]
                    else "NO_PAIRED_INSTRUCTION_DETECTED"
                ),
                "instruction_image": inst_b64,
            })

        stages.append({
            "stage": "ocr_inference",
            "input_dimensions": {"entries": len(entries)},
            "output_dimensions": {"transcribed_entries": len(results)},
            "duration_ms": round(t_ocr_total * 1000.0, 2),
            "status": "OK",
            "diagnostic_note": f"primary_model={self.ocr_engine.model_id}, crnn_enabled={self.crnn_loaded}",
        })
        stages.append({
            "stage": "parsing_matching_and_safety_evaluation",
            "input_dimensions": {"queries": len(results)},
            "output_dimensions": {
                "compatible_candidates": sum(1 for r in results if not r["abstained"]),
                "abstained_or_review": sum(1 for r in results if r["abstained"]),
            },
            "duration_ms": round(t_match_total * 1000.0, 2),
            "status": "OK",
            "diagnostic_note": f"db_records={len(self.eda_matcher.drugs)}",
        })

        total_ms = round((time.perf_counter() - t_pipeline_start) * 1000.0, 2)

        return {
            "total_detected": len(results),
            "total_processing_ms": total_ms,
            "pipeline_stages": stages,
            "mode": mode_name,
            "has_blue_ink": bool(has_blue),
            "blue_ratio": float(round(blue_ratio * 100, 2)),
            "orientation": orientation_info,
            "warnings": pipeline_warnings,
            "writing_roi": [int(v) for v in writing_roi],
            "divider_x": int(divider_x),
            "model_config": self.model_info(),
            "trocr_model": self.trocr_variant,
            "crnn_available": self.crnn_loaded,
            "original_image": self.to_base64(display_base),
            "annotated_image": self.to_base64(annotated_img),
            "blue_mask_image": self.to_base64(handwriting_mask),
            "suppressed_image": self.to_base64(
                redact_sensitive_margins_copy(suppressed_img, header_y2=writing_roi[1])
                if redact_headers_in_output
                else suppressed_img
            ),
            "prescriptions": results,
        }
