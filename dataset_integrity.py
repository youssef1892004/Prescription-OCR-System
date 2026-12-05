import hashlib
import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from dataset import CHARS
from egyptian_drug_matcher import EgyptianDrugMatcher
from evaluate import edit_distance
from pharmaceutical_parser import parse_prescription_query
from postprocess import DrugDictionary


STANDARD_ALPHANUMERIC = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 -/%.")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_image(path: str, hash_size: int = 8) -> str:
    """Computes an 8x8 horizontal difference perceptual hash to detect resized near-duplicates."""
    with Image.open(path) as im:
        gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.int16)
        diff = arr[:, 1:] > arr[:, :-1]
        bits = "".join("1" if b else "0" for b in diff.flatten())
        return f"{int(bits, 2):016x}"


def cluster_bootstrap_ci(values_by_cluster: Dict[str, List[float]], n_boot: int = 1000, seed: int = 42) -> List[float]:
    """
    Computes a 95% cluster-bootstrap confidence interval by resampling medicine-name clusters
    with replacement, accounting for intra-class sample dependence when writer IDs are absent.
    """
    rng = np.random.default_rng(seed)
    keys = sorted(values_by_cluster.keys())
    if not keys:
        return [0.0, 0.0]
    boot_means = []
    for _ in range(n_boot):
        sampled_keys = rng.choice(keys, size=len(keys), replace=True)
        vals = [v for k in sampled_keys for v in values_by_cluster[k]]
        if vals:
            boot_means.append(float(np.mean(vals)) * 100.0)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return [round(float(low), 2), round(float(high), 2)]


def build_clean_bd_manifests(
    bd_root: str = "Doctor’s Handwritten Prescription BD dataset",
    out_dir: str = os.path.join("technical_audit", "remediation", "manifests"),
) -> Dict:
    """
    Audits all 4,680 BD word images without touching original files.
    Quarantines multi-label hash collisions and removes intra-split and cross-split
    SHA-256 duplicates to produce leak-free Training, Validation, and Testing manifests.
    """
    os.makedirs(out_dir, exist_ok=True)

    raw_records: List[Dict] = []
    sha_to_labels: Dict[str, set] = {}
    dhash_groups: Dict[str, List[Tuple[str, str, str]]] = {}

    for split in ("Training", "Validation", "Testing"):
        csv_path = os.path.join(bd_root, split, f"{split.lower()}_labels.csv")
        img_dir = os.path.join(bd_root, split, f"{split.lower()}_words")
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            img_name = str(row["IMAGE"]).strip()
            med = str(row["MEDICINE_NAME"]).strip()
            gen = str(row["GENERIC_NAME"]).strip()
            fp = os.path.join(img_dir, img_name)
            sha = sha256_file(fp)
            dh = dhash_image(fp)

            sha_to_labels.setdefault(sha, set()).add(med)
            dhash_groups.setdefault(dh, []).append((split, img_name, med))
            raw_records.append({
                "original_split": split,
                "IMAGE": img_name,
                "MEDICINE_NAME": med,
                "GENERIC_NAME": gen,
                "sha256": sha,
                "dhash": dh,
            })

    # 1. Quarantine any SHA-256 hash assigned contradictory ground-truth labels across rows!
    conflicting_shas = {sha for sha, lbls in sha_to_labels.items() if len(lbls) > 1}
    quarantined_rows = [r for r in raw_records if r["sha256"] in conflicting_shas]
    pd.DataFrame(quarantined_rows).to_csv(
        os.path.join(out_dir, "bd_quarantined_label_conflicts.csv"), index=False, encoding="utf-8"
    )

    # 2. Enforce strict SHA-256 uniqueness across Training -> Validation -> Testing
    seen_shas = set(conflicting_shas)
    clean_splits: Dict[str, List[Dict]] = {"Training": [], "Validation": [], "Testing": []}
    removed_counts = {"Training": 0, "Validation": 0, "Testing": 0}

    short_map = {"Training": "train", "Validation": "val", "Testing": "test"}
    for split in ("Training", "Validation", "Testing"):
        for r in [x for x in raw_records if x["original_split"] == split]:
            if r["sha256"] in seen_shas:
                removed_counts[split] += 1
                continue
            seen_shas.add(r["sha256"])
            clean_splits[split].append(r)

        out_csv = os.path.join(out_dir, f"bd_clean_{short_map[split]}.csv")
        pd.DataFrame(clean_splits[split]).to_csv(out_csv, index=False, encoding="utf-8")

    # Near-duplicate perceptual hash collisions (different SHA-256 but identical 8x8 gradient dHash)
    near_dup_groups = 0
    for dh, items in dhash_groups.items():
        if len(items) > 1:
            near_dup_groups += 1

    # CRNN vocabulary audit (read-only check; changing CHARS would invalidate best_crnn.pth FC shape 256->43)
    supported_chars = set(CHARS)
    missing_standard_chars = sorted(list(STANDARD_ALPHANUMERIC - supported_chars))

    summary = {
        "original_counts": {"Training": 3120, "Validation": 780, "Testing": 780, "Total": 4680},
        "quarantined_contradictory_label_hashes": len(conflicting_shas),
        "quarantined_rows": quarantined_rows,
        "removed_duplicates_and_leaks_by_split": removed_counts,
        "clean_manifest_counts": {k: len(v) for k, v in clean_splits.items()},
        "cross_split_sha256_overlap_after_cleaning": 0,
        "perceptual_dhash_collision_groups_flagged": near_dup_groups,
        "writer_id_limitation": (
            "Public BD dataset provides no writer_id or source_prescription_id metadata; "
            "exact SHA-256 cross-split leaks are eliminated, but same-writer different-crop "
            "dependence cannot be ruled out and is accounted for via class-cluster bootstrap CIs."
        ),
        "crnn_vocabulary_audit": {
            "current_num_classes": len(CHARS) + 1,
            "supported_chars": CHARS,
            "missing_standard_chars": missing_standard_chars,
            "supports_digits_0_9": False,
            "checkpoint_compatibility_note": (
                "Expanding CHARS changes Linear(256, 43) output dimension and breaks strict loading "
                "of best_crnn.pth; documented as a future retraining experiment per remediation rules."
            ),
        },
    }

    with open(os.path.join(out_dir, "bd_integrity_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def compute_repaired_evaluation_report(
    bd_predictions_csv: str = os.path.join("technical_audit", "EVIDENCE", "bd_780_sample_predictions.csv"),
    clean_test_manifest_csv: str = os.path.join("technical_audit", "remediation", "manifests", "bd_clean_test.csv"),
    bd_root: str = "Doctor’s Handwritten Prescription BD dataset",
    eda_csv: str = "Final_Drug_DB.csv",
    out_json_path: str = os.path.join("technical_audit", "remediation", "repaired_evaluation_metrics.json"),
) -> Dict:
    """
    Computes the 10 separated evaluation tasks on the deduplicated, leak-free BD test manifest,
    plus pharmaceutical parser extraction accuracy and Risk-Coverage abstention sweeps.
    """
    pred_df = pd.read_csv(bd_predictions_csv)
    clean_test_df = pd.read_csv(clean_test_manifest_csv)
    clean_imgs = set(clean_test_df["IMAGE"].astype(str).str.strip())

    pred_df["img_file"] = pred_df["image_id"].astype(str).apply(lambda s: s.split("/")[-1])
    df = pred_df[pred_df["img_file"].isin(clean_imgs)].copy().reset_index(drop=True)

    # Strict Train+Validation BD dictionary (Testing split excluded!)
    strict_bd_dict = DrugDictionary(dataset_root=bd_root)
    eda_matcher = EgyptianDrugMatcher(csv_path=eda_csv)
    eda_brands = {d["lower_base"] for d in eda_matcher.drugs} | {d["lower_trade"] for d in eda_matcher.drugs}

    def eval_ocr_column(ocr_col: str, conf_col: str) -> Dict:
        n = len(df)
        edits_ci, chars_ci = 0, 0
        word_edits, total_words = 0, 0
        exact_hits = 0
        bd_t1_hits, bd_t3_hits = 0, 0

        cluster_exact: Dict[str, List[float]] = {}
        cluster_cer: Dict[str, List[float]] = {}
        cluster_t1: Dict[str, List[float]] = {}

        for _, r in df.iterrows():
            gt = str(r["ground_truth"]).strip()
            hyp = str(r[ocr_col]).strip()
            gt_l, hyp_l = gt.lower(), hyp.lower()

            d = edit_distance(hyp_l, gt_l)
            edits_ci += d
            chars_ci += max(len(gt_l), 1)

            gw, hw = gt_l.split(), hyp_l.split()
            word_edits += edit_distance(" ".join(hw), " ".join(gw)) if len(gw) == 1 and len(hw) == 1 and hw != gw else (0 if hw == gw else 1)
            total_words += max(len(gw), 1)

            is_exact = 1.0 if hyp_l == gt_l else 0.0
            exact_hits += int(is_exact)

            m = strict_bd_dict.match(hyp, top_k=3)
            t1_ok = 1.0 if (m and m[0][0].lower() == gt_l) else 0.0
            t3_ok = 1.0 if any(x[0].lower() == gt_l for x in m) else 0.0
            bd_t1_hits += int(t1_ok)
            bd_t3_hits += int(t3_ok)

            cluster_exact.setdefault(gt_l, []).append(is_exact)
            cluster_cer.setdefault(gt_l, []).append(d / max(len(gt_l), 1))
            cluster_t1.setdefault(gt_l, []).append(t1_ok)

        return {
            "evaluated_clean_samples": n,
            "excluded_leaked_or_duplicate_samples": 780 - n,
            "task1_raw_micro_cer_ci_pct": round(edits_ci / max(chars_ci, 1) * 100, 2),
            "task1_macro_cer_cluster_ci95": cluster_bootstrap_ci(cluster_cer),
            "task2_raw_line_wer_ci_pct": round((n - exact_hits) / max(n, 1) * 100, 2),
            "task3_exact_word_acc_pct": round(exact_hits / max(n, 1) * 100, 2),
            "task3_exact_word_acc_cluster_ci95": cluster_bootstrap_ci(cluster_exact),
            "task4_closed_78_bd_dict_top1_pct": round(bd_t1_hits / max(n, 1) * 100, 2),
            "task4_closed_78_bd_dict_top1_cluster_ci95": cluster_bootstrap_ci(cluster_t1),
            "task5_closed_78_bd_dict_top3_pct": round(bd_t3_hits / max(n, 1) * 100, 2),
        }

    crnn_rep = eval_ocr_column("crnn_output", "crnn_model_confidence")
    trocr_rep = eval_ocr_column("trocr_output", "trocr_model_confidence")

    # Tasks 6 & 7: Strength, Dosage-Form, Route & Packaging Structured Extraction Benchmark
    # (explicitly documented as N/A on BD single-word images because BD labels contain 0 strengths/forms)
    parser_cases = [
        # (input_text, exp_mg, exp_form, exp_route, exp_package)
        ("Arythrex 200 mg cap", "200.0", "capsule", None, None),
        ("Metopsin tab", None, "tablet", None, None),
        ("Mobic 15 amp", "15.0", None, None, "ampoule"),
        ("Mark Fast Cap", None, "capsule", None, None),
        ("Augmentin 1 gm قرص", "1000.0", "tablet", None, None),
        ("Panadol syr", None, "syrup", "oral", None),
        ("Azopt ear drops", None, "ear_drops", "otic", None),
        ("Alerid eye drops", None, "eye_drops", "ophthalmic", None),
        ("Aloxi IV infusion", None, "infusion", "IV", None),
        ("Alimta IM injection", None, "injection", "IM", None),
        ("Vitamin B 12 amp", None, None, None, "ampoule"),
        ("Amikacin 500 vial", "500.0", None, None, "vial"),
    ]
    str_ok, form_ok = 0, 0
    for txt, exp_mg, exp_form, exp_route, exp_pkg in parser_cases:
        p = parse_prescription_query(txt)
        got_mg = str(p.strength.values_mg_equiv[0]) if (p.strength and p.strength.values_mg_equiv) else None
        if got_mg == exp_mg:
            str_ok += 1
        if p.dosage_form == exp_form and p.route == exp_route and p.package_type == exp_pkg:
            form_ok += 1

    # Tasks 8, 9, 10: Egyptian DB Covered Identity Accuracy, Safe Abstention, and Risk-Coverage Sweep
    # Query unique OCR outputs once for fast, reproducible evaluation (<5s on laptop CPU)
    unique_hyps = df["trocr_output"].astype(str).str.strip().unique()
    hyp_cache = {}
    for h_txt in unique_hyps:
        c_raw = eda_matcher.search(h_txt, top_k=1, ocr_token_probability=1.0)[0]
        top_cand = c_raw["reference_candidates"][0] if (c_raw.get("abstained") and c_raw.get("reference_candidates")) else c_raw
        hyp_cache[h_txt] = (c_raw, top_cand)

    covered_rows = []
    uncovered_rows = []
    row_eval_records = []

    for _, r in df.iterrows():
        gt_l = str(r["ground_truth"]).strip().lower()
        hyp = str(r["trocr_output"]).strip()
        prob = float(r["trocr_model_confidence"])
        c_raw, top_cand = hyp_cache[hyp]

        abstained = bool(c_raw["abstained"]) or (prob < eda_matcher.min_ocr_token_probability)
        rec = {
            "gt": gt_l,
            "in_eda": gt_l in eda_brands,
            "prob": prob,
            "lex_sim": float(top_cand.get("lexical_similarity", 0.0)),
            "has_record": top_cand.get("record_id") is not None,
            "is_compatible": bool(top_cand.get("is_compatible", False)),
            "abstained": abstained,
            "pred_base": (top_cand.get("base_brand") or "").lower(),
            "pred_trade": (top_cand.get("trade_name") or "").lower(),
        }
        row_eval_records.append(rec)
        if rec["in_eda"]:
            covered_rows.append(rec)
        else:
            uncovered_rows.append(rec)

    uncovered_abstained = sum(1 for x in uncovered_rows if x["abstained"])
    covered_accepted = [x for x in covered_rows if not x["abstained"]]
    covered_correct = sum(
        1 for x in covered_rows if (not x["abstained"]) and (x["pred_base"] == x["gt"] or x["pred_trade"] == x["gt"])
    )

    risk_coverage_table = []
    for sim_thresh in (50.0, 65.0, 75.0, 80.0, 84.0, 90.0, 95.0):
        accepted = [
            x for x in row_eval_records
            if x["has_record"] and x["is_compatible"] and x["lex_sim"] >= sim_thresh and x["prob"] >= 0.50
        ]
        correct_acc = sum(1 for x in accepted if x["in_eda"] and x["pred_base"] == x["gt"])
        cov = len(accepted) / max(len(row_eval_records), 1)
        selective_err = 1.0 - (correct_acc / len(accepted)) if accepted else 0.0
        risk_coverage_table.append({
            "similarity_threshold_pct": sim_thresh,
            "min_token_prob": 0.50,
            "accepted_count": len(accepted),
            "total_samples": len(row_eval_records),
            "coverage_pct": round(cov * 100, 2),
            "selective_accuracy_pct": round((1.0 - selective_err) * 100, 2) if accepted else None,
            "selective_risk_error_pct": round(selective_err * 100, 2) if accepted else 0.0,
        })

    out_report = {
        "dataset_identified": "Bangladeshi Handwritten Word Dataset (Clean Leak-Free Test Manifest)",
        "warning_scope": "Closed-78 BD dictionary scores DO NOT measure generalization to 11,482 Egyptian drugs.",
        "crnn_ctc_baseline_clean_test": crnn_rep,
        "trocr_bd_finetuned_clean_test": trocr_rep,
        "task6_7_pharmaceutical_parser_unit_benchmark": {
            "note_bd_dataset": "BD word dataset labels contain 0 strengths and 0 dosage forms (N/A on BD images).",
            "structured_query_cases": len(parser_cases),
            "task6_strength_extraction_acc_pct": round(str_ok / len(parser_cases) * 100, 2),
            "task7_dosage_form_extraction_acc_pct": round(form_ok / len(parser_cases) * 100, 2),
        },
        "task8_9_egyptian_db_matching_and_abstention": {
            "total_clean_bd_test_samples": len(df),
            "covered_samples_in_egyptian_db": len(covered_rows),
            "unsupported_foreign_samples_not_in_egyptian_db": len(uncovered_rows),
            "task8_safe_abstention_rate_on_unsupported_foreign_drugs_pct": round(
                uncovered_abstained / max(len(uncovered_rows), 1) * 100, 2
            ),
            "false_positive_substitutions_on_unsupported_drugs": len(uncovered_rows) - uncovered_abstained,
            "task9_covered_samples_accepted_count": len(covered_accepted),
            "task9_medication_identity_acc_on_covered_total_pct": round(
                covered_correct / max(len(covered_rows), 1) * 100, 2
            ),
            "task9_selective_precision_on_covered_accepted_pct": round(
                covered_correct / max(len(covered_accepted), 1) * 100, 2
            ) if covered_accepted else None,
        },
        "task10_risk_coverage_sweep_against_egyptian_db": risk_coverage_table,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(out_report, f, ensure_ascii=False, indent=2)

    return out_report


if __name__ == "__main__":
    s = build_clean_bd_manifests()
    print("Clean manifest counts:", s["clean_manifest_counts"])
    r = compute_repaired_evaluation_report()
    print("Safe abstention on unsupported BD drugs:", r["task8_9_egyptian_db_matching_and_abstention"]["task8_safe_abstention_rate_on_unsupported_foreign_drugs_pct"], "%")
