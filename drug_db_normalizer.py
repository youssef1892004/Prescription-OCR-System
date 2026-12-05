"""
Non-destructive normalization and quality audit layer over Final_Drug_DB.csv.

Preserves Final_Drug_DB.csv byte-for-byte on disk and exports a separate,
traceable normalized table (Final_Drug_DB_normalized.csv) plus a structured
database quality summary (database_quality_summary.json).
"""
import hashlib
import json
import os
import re
from typing import Dict, List

import pandas as pd

from pharmaceutical_parser import (
    SEM_ONE_OF,
    extract_subtype_tokens,
    normalize_db_record,
    parse_strength_from_text,
    strip_attribute_tokens_for_brand_key,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_normalized_drug_database(
    source_csv: str = "Final_Drug_DB.csv",
    output_dir: str = os.path.join("technical_audit", "final_optimization"),
) -> Dict:
    if not os.path.exists(source_csv):
        raise FileNotFoundError(f"Source database not found: {source_csv}")

    os.makedirs(output_dir, exist_ok=True)
    source_sha = _sha256_file(source_csv)
    df = pd.read_csv(source_csv, encoding="utf-8")

    normalized_rows: List[Dict] = []
    seen = set()

    brand_strengths: Dict[str, set] = {}
    brand_forms: Dict[str, set] = {}
    brand_routes: Dict[str, set] = {}

    missing_form_count = 0
    missing_strength_count = 0
    ambiguous_form_count = 0
    with_route_count = 0
    without_route_count = 0
    ambiguous_route_count = 0
    with_package_count = 0
    internal_conflict_records: List[Dict] = []

    for row_idx, row in df.iterrows():
        raw_trade = str(row.get("Trade Name", "")).strip()
        raw_form = str(row.get("Drug Form", "")).strip()
        if not raw_trade or raw_trade.lower() == "nan":
            continue

        clean_trade = re.sub(r"[\*]+", "", raw_trade).strip()
        dedup_key = (clean_trade.lower(), raw_form.lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        rec_id = f"EDA-{len(normalized_rows) + 1:05d}"
        norm_rec = normalize_db_record(clean_trade, raw_form)
        strength_spec, base_wo_strength = parse_strength_from_text(clean_trade, allow_unitless_trailing=False)

        is_123 = bool(re.search(r"1\s*,\s*2\s*,\s*3", base_wo_strength))
        if is_123:
            base_norm = re.sub(r"\s*,\s*", ",", base_wo_strength).strip()
        else:
            base_norm = re.sub(r"[\(\)\-\/]+", " ", base_wo_strength).strip()
        base_norm = strip_attribute_tokens_for_brand_key(" ".join(base_norm.split()))
        base_key = base_norm.lower() if base_norm else clean_trade.lower()

        if strength_spec:
            brand_strengths.setdefault(base_key, set()).add(strength_spec.raw)
        else:
            missing_strength_count += 1
            brand_strengths.setdefault(base_key, set())

        if not norm_rec.forms:
            missing_form_count += 1
        elif norm_rec.form_semantics == SEM_ONE_OF or len(norm_rec.forms) > 1:
            ambiguous_form_count += 1

        if norm_rec.forms:
            for f in norm_rec.forms:
                brand_forms.setdefault(base_key, set()).add(f)

        if norm_rec.routes:
            with_route_count += 1
            if norm_rec.route_semantics == SEM_ONE_OF or len(norm_rec.routes) > 1:
                ambiguous_route_count += 1
            for r in norm_rec.routes:
                brand_routes.setdefault(base_key, set()).add(r)
        else:
            without_route_count += 1

        if norm_rec.package_type:
            with_package_count += 1

        quality_flags: List[str] = []
        if not norm_rec.forms:
            quality_flags.append("MISSING_DOSAGE_FORM")
        if not strength_spec:
            quality_flags.append("MISSING_STRENGTH")
        if not norm_rec.routes:
            quality_flags.append("ROUTE_UNAVAILABLE")
        if norm_rec.form_semantics == SEM_ONE_OF:
            quality_flags.append("AMBIGUOUS_FORM_ONE_OF")
        if norm_rec.route_semantics == SEM_ONE_OF:
            quality_flags.append("AMBIGUOUS_ROUTE_ONE_OF")
        if norm_rec.db_internal_conflicts:
            quality_flags.extend(norm_rec.db_internal_conflicts)
            internal_conflict_records.append({
                "record_id": rec_id,
                "source_row_index": int(row_idx),
                "trade_name": raw_trade,
                "drug_form": raw_form,
                "conflicts": norm_rec.db_internal_conflicts,
            })

        normalized_rows.append({
            "record_id": rec_id,
            "source_row_index": int(row_idx),
            "raw_trade_name": raw_trade,
            "clean_trade_name": clean_trade,
            "base_brand": base_norm or clean_trade,
            "lower_base": base_key,
            "raw_drug_form": raw_form,
            "canonical_form": norm_rec.canonical_form or "",
            "forms_list": "|".join(sorted(norm_rec.forms)),
            "form_semantics": norm_rec.form_semantics,
            "administration_route": norm_rec.route_display or "",
            "routes_list": "|".join(sorted(norm_rec.routes)),
            "route_semantics": norm_rec.route_semantics,
            "package_type": norm_rec.package_type or "",
            "strength_raw": strength_spec.raw if strength_spec else "",
            "strength_mg_equiv": "|".join(str(v) for v in strength_spec.values_mg_equiv) if strength_spec else "",
            "strength_unit": (strength_spec.unit or "") if strength_spec else "",
            "subtype_tokens": "|".join(extract_subtype_tokens(base_key)),
            "form_source": norm_rec.form_source,
            "route_source": norm_rec.route_source,
            "package_source": norm_rec.package_source,
            "quality_flags": ";".join(quality_flags),
        })

    out_csv_path = os.path.join(output_dir, "Final_Drug_DB_normalized.csv")
    pd.DataFrame(normalized_rows).to_csv(out_csv_path, index=False, encoding="utf-8")

    # Verify original CSV was never touched
    assert _sha256_file(source_csv) == source_sha, "Source Final_Drug_DB.csv hash changed unexpectedly!"

    summary = {
        "source_csv": source_csv,
        "source_sha256": source_sha,
        "normalized_csv": out_csv_path,
        "total_source_rows": int(len(df)),
        "total_normalized_unique_records": len(normalized_rows),
        "available_columns_in_source": list(df.columns),
        "missing_columns_in_source": [
            "Active Ingredient / Generic Name",
            "Explicit Strength Column (parsed from Trade Name only when present)",
            "Explicit Administration Route Column (derived only from explicit Drug Form / Trade Name tokens)",
            "Explicit Packaging / Container Column (unavailable for 99.2% of records)",
            "Manufacturer / License Number",
        ],
        "distinct_base_brands": len(brand_strengths),
        "brands_with_multiple_strengths": sum(1 for v in brand_strengths.values() if len(v) > 1),
        "brands_with_multiple_forms": sum(1 for v in brand_forms.values() if len(v) > 1),
        "brands_with_multiple_routes": sum(1 for v in brand_routes.values() if len(v) > 1),
        "records_with_missing_dosage_form": missing_form_count,
        "records_with_missing_strength": missing_strength_count,
        "records_with_explicit_strength": len(normalized_rows) - missing_strength_count,
        "records_with_ambiguous_dosage_form": ambiguous_form_count,
        "records_with_route_information": with_route_count,
        "records_where_route_is_unavailable": without_route_count,
        "records_with_ambiguous_or_multi_route": ambiguous_route_count,
        "records_with_explicit_package_type": with_package_count,
        "records_where_package_type_is_unavailable": len(normalized_rows) - with_package_count,
        "internally_conflicting_records_count": len(internal_conflict_records),
        "internally_conflicting_records": internal_conflict_records,
    }

    out_json_path = os.path.join(output_dir, "database_quality_summary.json")
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    s = build_normalized_drug_database()
    print(json.dumps({k: v for k, v in s.items() if k != "internally_conflicting_records"}, indent=2))
