import os
import re
from typing import Dict, List, Optional
import pandas as pd
from rapidfuzz import fuzz

from pharmaceutical_parser import (
    COMPATIBLE,
    CONFLICT,
    PARTIAL,
    UNSPECIFIED_IN_DB,
    UNSPECIFIED_IN_QUERY,
    compare_forms,
    compare_packages,
    compare_routes,
    compare_strengths,
    extract_subtype_tokens,
    normalize_db_record,
    parse_prescription_query,
    parse_strength_from_text,
    strip_attribute_tokens_for_brand_key,
)


# Explicit verification states required for clinical decision support
STATUS_MATCH_CANDIDATE = "MATCH_CANDIDATE"
STATUS_AMBIGUOUS = "AMBIGUOUS"
STATUS_LOW_CONFIDENCE = "LOW_CONFIDENCE"
STATUS_FORM_CONFLICT = "FORM_CONFLICT"
STATUS_ROUTE_CONFLICT = "ROUTE_CONFLICT"
STATUS_PACKAGE_CONFLICT = "PACKAGE_CONFLICT"
STATUS_STRENGTH_CONFLICT = "STRENGTH_CONFLICT"
STATUS_NOT_IN_DATABASE = "NOT_IN_DATABASE"
STATUS_REQUIRES_HUMAN_REVIEW = "REQUIRES_HUMAN_REVIEW"

CONFLICT_STATUSES = {
    STATUS_FORM_CONFLICT,
    STATUS_ROUTE_CONFLICT,
    STATUS_PACKAGE_CONFLICT,
    STATUS_STRENGTH_CONFLICT,
}

ARABIC_STATUS_LABELS = {
    STATUS_MATCH_CANDIDATE: "مرشح محتمل (يتطلب تأكيد صيدلي)",
    STATUS_AMBIGUOUS: "متقارب/غامض (يتطلب مراجعة بشرية)",
    STATUS_LOW_CONFIDENCE: "تشابه منخفض (تم الامتناع عن التحديد)",
    STATUS_FORM_CONFLICT: "تعارض في الشكل الصيدلي (غير متوافق)",
    STATUS_ROUTE_CONFLICT: "تعارض في طريقة الإعطاء (غير متوافق)",
    STATUS_PACKAGE_CONFLICT: "تعارض في العبوة الدوائية (أمبول/فيال)",
    STATUS_STRENGTH_CONFLICT: "تعارض في التركيز الدوائي (غير متوافق)",
    STATUS_NOT_IN_DATABASE: "غير موجود بقاعدة البيانات المحلية",
    STATUS_REQUIRES_HUMAN_REVIEW: "بيانات غير مكتملة بقاعدة البيانات — يتطلب مراجعة صيدلي",
}


class EgyptianDrugMatcher:
    """
    Safety-hardened lexical & pharmaceutical compatibility engine over Final_Drug_DB.csv.

    Design invariants:
    - Zero first-word prefix overrides, zero additive bonuses, zero 99% artificial clamping.
    - Strict separation between dosage form, administration route, packaging/container, and strength.
    - Eye drops != ear drops != oral drops != nasal drops; injection != infusion; IM != IV != SC;
      ampoule != vial; tablet != capsule; syrup != suspension.
    - Never assumes compatibility when a requested attribute is missing or conflicting in the DB.
    """

    THRESHOLD_CALIBRATION_STATUS = "PROVISIONAL_UNCALIBRATED"

    def __init__(
        self,
        csv_path: str = "Final_Drug_DB.csv",
        min_candidate_similarity: float = 65.0,
        primary_candidate_similarity: float = 84.0,
        ambiguity_margin: float = 4.5,
        min_ocr_token_probability: float = 0.50,
    ):
        self.csv_path = csv_path
        self.min_candidate_similarity = float(min_candidate_similarity)
        self.primary_candidate_similarity = float(primary_candidate_similarity)
        self.ambiguity_margin = float(ambiguity_margin)
        self.min_ocr_token_probability = float(min_ocr_token_probability)

        self.drugs: List[Dict] = []
        self.brand_forms_map: Dict[str, set] = {}
        self.brand_routes_map: Dict[str, set] = {}
        self.brand_strengths_map: Dict[str, set] = {}
        self.load_database()

    def load_database(self):
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Database file not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path, encoding="utf-8")
        seen = set()
        raw_records = []

        for _, row in df.iterrows():
            trade = str(row.get("Trade Name", "")).strip()
            form = str(row.get("Drug Form", "")).strip()
            if not trade or trade.lower() == "nan":
                continue

            clean_trade_disp = re.sub(r"[\*]+", "", trade).strip()
            key = (clean_trade_disp.lower(), form.lower())
            if key in seen:
                continue
            seen.add(key)

            norm_rec = normalize_db_record(clean_trade_disp, form)
            strength_spec, base_wo_strength = parse_strength_from_text(clean_trade_disp, allow_unitless_trailing=False)

            is_123 = bool(re.search(r"1\s*,\s*2\s*,\s*3", base_wo_strength))
            if is_123:
                base_norm = re.sub(r"\s*,\s*", ",", base_wo_strength).strip()
            else:
                base_norm = re.sub(r"[\(\)\-\/]+", " ", base_wo_strength).strip()
            base_norm_clean = strip_attribute_tokens_for_brand_key(" ".join(base_norm.split()))
            base_key = base_norm_clean.lower() if base_norm_clean else clean_trade_disp.lower()

            strength_str = strength_spec.raw if strength_spec else "غير محدد"

            self.brand_strengths_map.setdefault(base_key, set())
            if strength_spec:
                self.brand_strengths_map[base_key].add(strength_str)

            self.brand_forms_map.setdefault(base_key, set())
            for cf in norm_rec.forms:
                self.brand_forms_map[base_key].add(cf)

            self.brand_routes_map.setdefault(base_key, set())
            for rt in norm_rec.routes:
                self.brand_routes_map[base_key].add(rt)

            raw_records.append((
                clean_trade_disp,
                base_norm_clean or clean_trade_disp,
                base_key,
                strength_spec,
                strength_str,
                form,
                norm_rec,
            ))

        for idx, (trade, base_disp, base_key, strength_spec, strength_str, raw_form, norm_rec) in enumerate(raw_records, 1):
            avail_strengths = sorted(list(self.brand_strengths_map.get(base_key, set())))
            avail_forms = sorted(list(self.brand_forms_map.get(base_key, set())))
            avail_routes = sorted(list(self.brand_routes_map.get(base_key, set())))
            subtypes = extract_subtype_tokens(base_key)

            self.drugs.append({
                "record_id": f"EDA-{idx:05d}",
                "trade_name": trade,
                "base_brand": base_disp,
                "lower_trade": trade.lower(),
                "lower_base": base_key,
                "strength": strength_str,
                "strength_spec": strength_spec,
                "available_strengths": avail_strengths,
                "drug_form": raw_form,
                "norm_record": norm_rec,
                "canonical_form": norm_rec.canonical_form,
                "route": norm_rec.route_display,
                "package_type": norm_rec.package_type,
                "available_forms": avail_forms,
                "available_routes": avail_routes,
                "subtype_tokens": subtypes,
            })

        print(f"Loaded {len(self.drugs)} local drug records ({len(self.brand_strengths_map)} distinct base brands).")

    @staticmethod
    def compute_lexical_similarity(query_str: str, target_str: str) -> float:
        """Pure normalized Levenshtein similarity [0..100] with >2x length-disparity damping."""
        if not query_str or not target_str:
            return 0.0
        raw_ratio = float(fuzz.ratio(query_str, target_str))
        len_ratio = len(query_str) / float(max(len(target_str), 1))
        if len_ratio < 0.5:
            raw_ratio *= (len_ratio * 1.5)
        elif len_ratio > 2.0:
            raw_ratio *= (2.0 / len_ratio)
        return round(raw_ratio, 1)

    @staticmethod
    def _has_subtype_conflict(query_subtypes: List[str], db_subtypes: List[str], query_brand: str, db_brand: str) -> bool:
        if not query_subtypes and not db_subtypes:
            return False

        q_vits = {s for s in query_subtypes if not s.startswith("suffix_") and s not in {"extra", "plus", "forte", "compos", "co"}}
        d_vits = {s for s in db_subtypes if not s.startswith("suffix_") and s not in {"extra", "plus", "forte", "compos", "co"}}
        if ("vitamin" in query_brand or "vit " in query_brand or q_vits) and (q_vits != d_vits):
            if q_vits and not all(v in db_brand.replace(" ", "") for v in q_vits):
                return True
            if d_vits and not q_vits:
                return True

        combo_mods = {"extra", "plus", "co", "compos"}
        if (set(query_subtypes) & combo_mods) != (set(db_subtypes) & combo_mods):
            return True

        q_suf = {s for s in query_subtypes if s.startswith("suffix_")}
        d_suf = {s for s in db_subtypes if s.startswith("suffix_")}
        if q_suf and d_suf and q_suf != d_suf:
            return True

        return False

    def _abstain_response(
        self,
        parsed,
        verification_status: str,
        note: str,
        ocr_token_prob: Optional[float] = None,
        candidates_out: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        arabic_status = ARABIC_STATUS_LABELS.get(verification_status, verification_status)
        top_ref = candidates_out[0] if candidates_out else None
        base_entry = {
            "record_id": None,
            "raw_ocr_text": parsed.raw_text,
            "normalized_ocr_text": parsed.normalized_text,
            "parsed_query": parsed.to_dict(),
            "ocr_model_confidence": round(float(ocr_token_prob), 4) if ocr_token_prob is not None else None,
            "trade_name": "غير محدد — يتطلب مراجعة بشرية",
            "brand_name": None,
            "candidate_drug_identity": None,
            "base_brand": None,
            "strength": "-",
            "available_strengths": [],
            "drug_form": "-",
            "dosage_form": None,
            "canonical_form": None,
            "administration_route": None,
            "route": None,
            "package_type": None,
            "extracted_brand": parsed.brand_query or None,
            "extracted_strength": parsed.strength.raw if parsed.strength else None,
            "extracted_form": parsed.dosage_form,
            "extracted_route": parsed.route,
            "extracted_package": parsed.package_type,
            "lexical_similarity": top_ref["lexical_similarity"] if top_ref else 0.0,
            "candidate_rank_score": top_ref["candidate_rank_score"] if top_ref else 0.0,
            "confidence": top_ref["lexical_similarity"] if top_ref else 0.0,
            "form_compatibility": top_ref["form_compatibility"] if top_ref else UNSPECIFIED_IN_DB,
            "dosage_form_compatibility": top_ref["form_compatibility"] if top_ref else UNSPECIFIED_IN_DB,
            "route_compatibility": top_ref["route_compatibility"] if top_ref else UNSPECIFIED_IN_DB,
            "package_compatibility": top_ref["package_compatibility"] if top_ref else UNSPECIFIED_IN_DB,
            "strength_compatibility": top_ref["strength_compatibility"] if top_ref else UNSPECIFIED_IN_DB,
            "is_compatible": False,
            "abstained": True,
            "verification_status": verification_status,
            "status": arabic_status,
            "is_exact": False,
            "verified_by_human": False,
            "is_human_verified": False,
            "threshold_calibration": self.THRESHOLD_CALIBRATION_STATUS,
            "note": note,
            "reference_candidates": candidates_out or [],
        }
        if candidates_out:
            return [base_entry] + candidates_out[:2]
        return [base_entry]

    def search(
        self,
        query: str,
        top_k: int = 3,
        ocr_token_probability: Optional[float] = None,
    ) -> List[Dict]:
        parsed = parse_prescription_query(query)

        if parsed.is_rx_symbol_only:
            return self._abstain_response(
                parsed,
                STATUS_REQUIRES_HUMAN_REVIEW,
                "النص المقروء يمثل علامة الوصفة (Rx) وليس اسم دواء.",
                ocr_token_prob=ocr_token_probability,
            )

        if not parsed.brand_query or len(parsed.brand_query.replace(" ", "")) < 3:
            return self._abstain_response(
                parsed,
                STATUS_LOW_CONFIDENCE,
                "النص المقروء قصير جداً أو فارغ؛ تم الامتناع الآمن عن اقتراح دواء.",
                ocr_token_prob=ocr_token_probability,
            )

        scored_candidates: List[Dict] = []

        for item in self.drugs:
            sim_base = self.compute_lexical_similarity(parsed.brand_query, item["lower_base"])
            sim_full = self.compute_lexical_similarity(parsed.normalized_text, item["lower_trade"])
            lexical_sim = max(sim_base, sim_full)

            if lexical_sim < self.min_candidate_similarity:
                continue

            if self._has_subtype_conflict(
                parsed.subtype_tokens, item["subtype_tokens"], parsed.brand_query, item["lower_base"]
            ):
                continue

            norm_rec = item["norm_record"]
            form_compat = compare_forms(parsed, norm_rec)
            route_compat = compare_routes(parsed, norm_rec)
            pkg_compat = compare_packages(parsed, norm_rec)
            strength_compat = compare_strengths(parsed.strength, item["strength_spec"])
            has_db_internal_conflict = len(norm_rec.db_internal_conflicts) > 0

            # Ranking score starts at pure lexical similarity and ONLY applies multiplicative penalties
            rank_score = lexical_sim
            if route_compat == CONFLICT:
                rank_score = round(rank_score * 0.50, 1)
            elif route_compat in (UNSPECIFIED_IN_DB, PARTIAL) and parsed.routes:
                rank_score = round(rank_score * 0.88, 1)

            if form_compat == CONFLICT:
                rank_score = round(rank_score * 0.55, 1)
            elif form_compat in (UNSPECIFIED_IN_DB, PARTIAL) and parsed.form_candidates:
                rank_score = round(rank_score * 0.90, 1)

            if pkg_compat == CONFLICT:
                rank_score = round(rank_score * 0.60, 1)
            elif pkg_compat == UNSPECIFIED_IN_DB and parsed.package_type:
                rank_score = round(rank_score * 0.92, 1)

            if strength_compat == CONFLICT:
                rank_score = round(rank_score * 0.65, 1)
            elif strength_compat in (UNSPECIFIED_IN_DB, PARTIAL) and parsed.strength:
                rank_score = round(rank_score * 0.92, 1)

            has_any_hard_conflict = (
                form_compat == CONFLICT
                or route_compat == CONFLICT
                or pkg_compat == CONFLICT
                or strength_compat == CONFLICT
            )
            has_unverified_requested_attr = (
                has_db_internal_conflict
                or (bool(parsed.form_candidates) and form_compat != COMPATIBLE)
                or (bool(parsed.routes) and route_compat != COMPATIBLE)
                or (bool(parsed.package_type) and pkg_compat != COMPATIBLE)
                or (parsed.strength is not None and strength_compat != COMPATIBLE)
            )
            is_compatible = (not has_any_hard_conflict) and (not has_unverified_requested_attr)

            # Determine per-candidate verification status
            if lexical_sim < self.primary_candidate_similarity:
                cand_status = STATUS_LOW_CONFIDENCE
                cand_note = "تشابه نصي جزئي غير كافٍ لتحديد الدواء؛ يُعرض كمرجع نصي فقط ويلزم مراجعة الصورة الأصلية."
            elif route_compat == CONFLICT and form_compat != CONFLICT:
                cand_status = STATUS_ROUTE_CONFLICT
                cand_note = (
                    f"تعارض في طريقة الإعطاء: المطلوب ({parsed.route}) بينما السجل مسجل كـ ({item['route'] or item['drug_form']})."
                )
            elif form_compat == CONFLICT:
                # Note: when both form & route conflict (e.g. eye drops vs ear drops, IV infusion vs IM injection),
                # surface ROUTE_CONFLICT if an explicit route differed, or FORM_CONFLICT otherwise, while exposing both fields!
                if route_compat == CONFLICT and parsed.routes and norm_rec.routes:
                    cand_status = STATUS_ROUTE_CONFLICT
                    cand_note = (
                        f"تعارض في الشكل وطريقة الإعطاء: المطلوب ({parsed.dosage_form or parsed.package_type} / {parsed.route}) "
                        f"بينما السجل مسجل كـ ({item['drug_form']} / {item['route']})."
                    )
                else:
                    cand_status = STATUS_FORM_CONFLICT
                    req_desc = parsed.dosage_form or parsed.package_type or ",".join(parsed.form_candidates)
                    cand_note = f"تعارض صيدلي: النص يطلب ({req_desc}) بينما هذا السجل مسجل كـ ({item['drug_form']})."
            elif pkg_compat == CONFLICT:
                cand_status = STATUS_PACKAGE_CONFLICT
                cand_note = f"تعارض في نوع العبوة: المطلوب ({parsed.package_type}) بينما السجل ({item['package_type']})."
            elif strength_compat == CONFLICT:
                cand_status = STATUS_STRENGTH_CONFLICT
                cand_note = f"تعارض في التركيز: النص يشير إلى ({parsed.strength.raw}) بينما هذا السجل بتركيز ({item['strength']})."
            elif has_db_internal_conflict:
                cand_status = STATUS_REQUIRES_HUMAN_REVIEW
                cand_note = f"السجل في قاعدة البيانات يحتوي تعارضاً داخلياً ({', '.join(norm_rec.db_internal_conflicts)})؛ يتطلب تدقيق صيدلي."
            elif has_unverified_requested_attr:
                cand_status = STATUS_REQUIRES_HUMAN_REVIEW
                missing_parts = []
                if parsed.routes and route_compat != COMPATIBLE:
                    missing_parts.append(f"طريقة الإعطاء ({parsed.route})")
                if parsed.form_candidates and form_compat != COMPATIBLE:
                    missing_parts.append(f"الشكل الصيدلي ({parsed.dosage_form or 'غير محدد بدقة'})")
                if parsed.package_type and pkg_compat != COMPATIBLE:
                    missing_parts.append(f"العبوة ({parsed.package_type})")
                if parsed.strength and strength_compat != COMPATIBLE:
                    missing_parts.append(f"التركيز ({parsed.strength.raw})")
                cand_note = (
                    f"قاعدة البيانات لا تحتوي معلومات كافية لتأكيد ({'، '.join(missing_parts)})؛ لا يُفترض التوافق تلقائياً ويلزم مراجعة صيدلي."
                )
            elif (
                (len(item["available_strengths"]) > 1 and strength_compat != COMPATIBLE)
                or (len(item["available_forms"]) > 1 and form_compat != COMPATIBLE)
                or (len(item["available_routes"]) > 1 and route_compat != COMPATIBLE)
                or (not norm_rec.forms)
            ):
                cand_status = STATUS_AMBIGUOUS
                is_compatible = False
                extras = []
                if len(item["available_strengths"]) > 1:
                    extras.append(f"التركيزات: {', '.join(item['available_strengths'][:5])}")
                if len(item["available_forms"]) > 1:
                    extras.append(f"الأشكال: {', '.join(item['available_forms'][:4])}")
                if len(item["available_routes"]) > 1:
                    extras.append(f"طرق الإعطاء: {', '.join(item['available_routes'][:4])}")
                extra_txt = f" ({' | '.join(extras)})" if extras else ""
                cand_note = f"يلزم تحديد التركيز والشكل وطريقة الإعطاء بدقة بواسطة الصيدلي{extra_txt}."
            else:
                cand_status = STATUS_MATCH_CANDIDATE
                cand_note = "مرشح متوافق نصياً وصيدلياً؛ يتطلب التحقق البشري النهائي قبل الصرف."

            can_propose_identity = is_compatible and (cand_status == STATUS_MATCH_CANDIDATE) and (lexical_sim >= self.primary_candidate_similarity)

            scored_candidates.append({
                "record_id": item["record_id"],
                "raw_ocr_text": parsed.raw_text,
                "normalized_ocr_text": parsed.normalized_text,
                "parsed_query": parsed.to_dict(),
                "ocr_model_confidence": round(float(ocr_token_probability), 4) if ocr_token_probability is not None else None,
                "trade_name": item["trade_name"],
                "brand_name": item["base_brand"] if can_propose_identity else None,
                "candidate_drug_identity": item["trade_name"] if can_propose_identity else None,
                "base_brand": item["base_brand"],
                "strength": item["strength"],
                "available_strengths": item["available_strengths"],
                "drug_form": item["drug_form"],
                "dosage_form": item["canonical_form"],
                "canonical_form": item["canonical_form"],
                "administration_route": item["route"],
                "route": item["route"],
                "package_type": item["package_type"],
                "extracted_brand": parsed.brand_query or None,
                "extracted_strength": parsed.strength.raw if parsed.strength else None,
                "extracted_form": parsed.dosage_form,
                "extracted_route": parsed.route,
                "extracted_package": parsed.package_type,
                "lexical_similarity": lexical_sim,
                "candidate_rank_score": rank_score,
                "confidence": lexical_sim,
                "form_compatibility": form_compat,
                "dosage_form_compatibility": form_compat,
                "route_compatibility": route_compat,
                "package_compatibility": pkg_compat,
                "strength_compatibility": strength_compat,
                "db_internal_conflicts": list(norm_rec.db_internal_conflicts),
                "is_compatible": is_compatible,
                "abstained": not can_propose_identity,
                "verification_status": cand_status,
                "status": ARABIC_STATUS_LABELS[cand_status],
                "is_exact": False,
                "verified_by_human": False,
                "is_human_verified": False,
                "threshold_calibration": self.THRESHOLD_CALIBRATION_STATUS,
                "note": cand_note,
            })

        scored_candidates.sort(
            key=lambda c: (
                1 if c["lexical_similarity"] >= self.primary_candidate_similarity else 0,
                1 if c["is_compatible"] else 0,
                0 if c["verification_status"] in CONFLICT_STATUSES else 1,
                c["candidate_rank_score"],
                c["lexical_similarity"],
            ),
            reverse=True,
        )

        if not scored_candidates:
            return self._abstain_response(
                parsed,
                STATUS_NOT_IN_DATABASE,
                "لا يوجد دواء مطابق أو متوافق في قاعدة البيانات المحلية؛ يلزم مراجعة الروشتة يدوياً.",
                ocr_token_prob=ocr_token_probability,
            )

        top_candidates = scored_candidates[: max(top_k, 1)]
        best = top_candidates[0]

        if best["lexical_similarity"] < self.primary_candidate_similarity:
            status_code = STATUS_NOT_IN_DATABASE if best["lexical_similarity"] < 75.0 else STATUS_LOW_CONFIDENCE
            return self._abstain_response(
                parsed,
                status_code,
                f"أقرب تشابه نصي ({best['trade_name']}: {best['lexical_similarity']}%) أقل من حد القبول المبدئي ({self.primary_candidate_similarity}%)؛ لا يتم استبدال الدواء تلقائياً.",
                ocr_token_prob=ocr_token_probability,
                candidates_out=top_candidates,
            )

        if ocr_token_probability is not None and ocr_token_probability < self.min_ocr_token_probability:
            best["verification_status"] = STATUS_LOW_CONFIDENCE
            best["status"] = ARABIC_STATUS_LABELS[STATUS_LOW_CONFIDENCE]
            best["abstained"] = True
            best["is_compatible"] = False
            best["brand_name"] = None
            best["candidate_drug_identity"] = None
            best["note"] = (
                f"احتمالية نموذج قراءة الخط منخفضة ({ocr_token_probability:.2f})؛ "
                "تم الامتناع عن اعتماد القراءة ويلزم مراجعة قصاصة خط اليد."
            )
            return top_candidates

        if best["verification_status"] in CONFLICT_STATUSES or best["verification_status"] in (
            STATUS_REQUIRES_HUMAN_REVIEW,
            STATUS_AMBIGUOUS,
        ):
            best["abstained"] = True
            best["brand_name"] = None
            best["candidate_drug_identity"] = None
            return top_candidates

        compatible_cands = [c for c in scored_candidates[:5] if c["is_compatible"]]
        if len(compatible_cands) >= 2:
            c1, c2 = compatible_cands[0], compatible_cands[1]
            same_brand_diff_variant = (
                c1["base_brand"].lower() == c2["base_brand"].lower()
                and (c1["strength"] != c2["strength"] or c1["drug_form"] != c2["drug_form"])
                and abs(c1["candidate_rank_score"] - c2["candidate_rank_score"]) <= 1.0
            )
            diff_brand_close_tie = (
                c1["base_brand"].lower() != c2["base_brand"].lower()
                and abs(c1["lexical_similarity"] - c2["lexical_similarity"]) <= self.ambiguity_margin
            )
            if same_brand_diff_variant or diff_brand_close_tie:
                best["verification_status"] = STATUS_AMBIGUOUS
                best["status"] = ARABIC_STATUS_LABELS[STATUS_AMBIGUOUS]
                best["abstained"] = True
                best["is_compatible"] = False
                best["brand_name"] = None
                best["candidate_drug_identity"] = None
                best["note"] = (
                    f"تداخل/تقارب بين مرشحين ('{c1['trade_name']} [{c1['drug_form']}]' و "
                    f"'{c2['trade_name']} [{c2['drug_form']}]')؛ يتطلب التحديد البشري."
                )

        return top_candidates
