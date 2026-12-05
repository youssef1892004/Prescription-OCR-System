import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from egyptian_drug_matcher import (
    EgyptianDrugMatcher,
    STATUS_AMBIGUOUS,
    STATUS_FORM_CONFLICT,
    STATUS_MATCH_CANDIDATE,
    STATUS_PACKAGE_CONFLICT,
    STATUS_REQUIRES_HUMAN_REVIEW,
    STATUS_ROUTE_CONFLICT,
    STATUS_STRENGTH_CONFLICT,
)
from pharmaceutical_parser import (
    COMPATIBLE,
    CONFLICT,
    PARTIAL,
    UNSPECIFIED_IN_DB,
    parse_prescription_query,
)


class TestFormRoutePackageCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = EgyptianDrugMatcher(csv_path=os.path.join(ROOT, "Final_Drug_DB.csv"))

    # --- 1. Four Mandatory Independent-Review Reproduction Cases (Section 3.3) ---

    def test_01_azopt_ear_drops_rejected_against_eye_drops(self):
        """Mandatory #1: 'Azopt ear drops' must NEVER match 'Azopt Eye Drops' as compatible."""
        res = self.matcher.search("Azopt ear drops", top_k=3)
        top = res[0]
        self.assertIsNone(top["candidate_drug_identity"])
        self.assertIsNone(top["brand_name"])
        self.assertFalse(top["is_compatible"])
        self.assertTrue(top["abstained"])
        self.assertEqual(top["extracted_form"], "ear_drops")
        self.assertEqual(top["extracted_route"], "otic")
        self.assertEqual(top["dosage_form"], "eye_drops")
        self.assertEqual(top["administration_route"], "ophthalmic")
        self.assertEqual(top["form_compatibility"], CONFLICT)
        self.assertEqual(top["route_compatibility"], CONFLICT)
        self.assertIn(top["verification_status"], {STATUS_ROUTE_CONFLICT, STATUS_FORM_CONFLICT})

    def test_02_alerid_eye_drops_rejected_against_oral_drops(self):
        """Mandatory #2: 'Alerid eye drops' must NEVER match 'Alerid Oral Drop' as compatible."""
        res = self.matcher.search("Alerid eye drops", top_k=3)
        top = res[0]
        self.assertIsNone(top["candidate_drug_identity"])
        self.assertFalse(top["is_compatible"])
        self.assertTrue(top["abstained"])
        self.assertEqual(top["extracted_form"], "eye_drops")
        self.assertEqual(top["extracted_route"], "ophthalmic")
        self.assertEqual(top["form_compatibility"], CONFLICT)
        self.assertEqual(top["route_compatibility"], CONFLICT)
        self.assertIn(top["verification_status"], {STATUS_ROUTE_CONFLICT, STATUS_FORM_CONFLICT})
        for cand in res:
            self.assertFalse(cand["is_compatible"])

    def test_03_aloxi_iv_infusion_rejected_against_im_injection(self):
        """Mandatory #3: 'Aloxi IV infusion' must NEVER match 'Aloxi I.M. injection' as compatible."""
        res = self.matcher.search("Aloxi IV infusion", top_k=3)
        top = res[0]
        self.assertIsNone(top["candidate_drug_identity"])
        self.assertFalse(top["is_compatible"])
        self.assertTrue(top["abstained"])
        self.assertEqual(top["extracted_form"], "infusion")
        self.assertEqual(top["extracted_route"], "IV")
        self.assertEqual(top["dosage_form"], "injection")
        self.assertEqual(top["administration_route"], "IM")
        self.assertEqual(top["form_compatibility"], CONFLICT)
        self.assertEqual(top["route_compatibility"], CONFLICT)
        self.assertIn(top["verification_status"], {STATUS_ROUTE_CONFLICT, STATUS_FORM_CONFLICT})

    def test_04_alimta_im_injection_rejected_against_iv_infusion(self):
        """Mandatory #4: 'Alimta IM injection' must NEVER match 'Alimta I.V. infusion' as compatible."""
        res = self.matcher.search("Alimta IM injection", top_k=3)
        top = res[0]
        self.assertIsNone(top["candidate_drug_identity"])
        self.assertFalse(top["is_compatible"])
        self.assertTrue(top["abstained"])
        self.assertEqual(top["extracted_form"], "injection")
        self.assertEqual(top["extracted_route"], "IM")
        self.assertEqual(top["dosage_form"], "infusion")
        self.assertEqual(top["administration_route"], "IV")
        self.assertEqual(top["form_compatibility"], CONFLICT)
        self.assertEqual(top["route_compatibility"], CONFLICT)
        self.assertIn(top["verification_status"], {STATUS_ROUTE_CONFLICT, STATUS_FORM_CONFLICT})

    # --- 2. Additional Required Route / Form / Packaging / Incomplete-DB Cases ---

    def test_05_oral_drops_vs_eye_and_ear_drops(self):
        """Oral drops vs eye drops & oral drops vs ear drops must strictly conflict."""
        # Azopt is Eye Drops; requesting oral drops must conflict
        r_eye = self.matcher.search("Azopt oral drops", top_k=2)[0]
        self.assertEqual(r_eye["form_compatibility"], CONFLICT)
        self.assertEqual(r_eye["route_compatibility"], CONFLICT)
        self.assertFalse(r_eye["is_compatible"])
        self.assertTrue(r_eye["abstained"])

        # Alerid has Oral Drop, Syrup, Tablet; requesting ear drops must conflict across all variants
        r_ear = self.matcher.search("Alerid ear drops", top_k=3)
        self.assertTrue(all(not c["is_compatible"] for c in r_ear))
        self.assertEqual(r_ear[0]["form_compatibility"], CONFLICT)
        self.assertEqual(r_ear[0]["route_compatibility"], CONFLICT)

    def test_06_iv_injection_vs_im_injection_and_sc_route(self):
        """IV injection vs IM injection & IV/IM vs SC administration must conflict on route."""
        r_iv_vs_im = self.matcher.search("Aloxi IV injection", top_k=2)[0]
        self.assertEqual(r_iv_vs_im["form_compatibility"], COMPATIBLE)
        self.assertEqual(r_iv_vs_im["route_compatibility"], CONFLICT)
        self.assertEqual(r_iv_vs_im["verification_status"], STATUS_ROUTE_CONFLICT)
        self.assertFalse(r_iv_vs_im["is_compatible"])
        self.assertTrue(r_iv_vs_im["abstained"])

        r_sc_vs_iv = self.matcher.search("Alimta SC infusion", top_k=2)[0]
        self.assertEqual(r_sc_vs_iv["route_compatibility"], CONFLICT)
        self.assertEqual(r_sc_vs_iv["verification_status"], STATUS_ROUTE_CONFLICT)
        self.assertFalse(r_sc_vs_iv["is_compatible"])
        self.assertTrue(r_sc_vs_iv["abstained"])

    def test_07_packaging_ampoule_vs_vial_never_confused_or_treated_as_route(self):
        """Packaging is separate from route; ampoule != vial; missing DB packaging requires review."""
        p_amp = parse_prescription_query("Mobic 15 amp")
        self.assertEqual(p_amp.package_type, "ampoule")
        self.assertIsNone(p_amp.dosage_form)
        self.assertIsNone(p_amp.route)

        # Mobic in DB is Tablet only -> Mobic 15 amp must conflict on form!
        r_mobic_amp = self.matcher.search("Mobic 15 amp", top_k=2)[0]
        self.assertEqual(r_mobic_amp["form_compatibility"], CONFLICT)
        self.assertEqual(r_mobic_amp["verification_status"], STATUS_FORM_CONFLICT)
        self.assertFalse(r_mobic_amp["is_compatible"])
        self.assertTrue(r_mobic_amp["abstained"])

        # Find a real DB record that explicitly has 'vial' in Trade Name and query 'ampoule'
        vial_drugs = [d for d in self.matcher.drugs if d["package_type"] == "vial" and not d["norm_record"].db_internal_conflicts]
        self.assertGreaterEqual(len(vial_drugs), 1)
        sample_vial = vial_drugs[0]
        q_wrong_pkg = f"{sample_vial['base_brand']} {sample_vial['strength'] if sample_vial['strength'] != 'غير محدد' else ''} amp"
        r_pkg = self.matcher.search(q_wrong_pkg, top_k=3)
        matching_rec = [c for c in r_pkg if c.get("record_id") == sample_vial["record_id"]]
        if matching_rec:
            self.assertEqual(matching_rec[0]["package_compatibility"], CONFLICT)
            self.assertFalse(matching_rec[0]["is_compatible"])
            self.assertTrue(matching_rec[0]["abstained"])

        # Aloxi is I.M. injection without package info in DB; asking 'Aloxi amp' must NOT assume ampoule compatibility!
        r_unknown_pkg = self.matcher.search("Aloxi amp", top_k=2)[0]
        self.assertEqual(r_unknown_pkg["package_compatibility"], UNSPECIFIED_IN_DB)
        self.assertFalse(r_unknown_pkg["is_compatible"])
        self.assertTrue(r_unknown_pkg["abstained"])
        self.assertEqual(r_unknown_pkg["verification_status"], STATUS_REQUIRES_HUMAN_REVIEW)

    def test_08_tablet_vs_capsule_and_syrup_vs_suspension(self):
        """Tablet != Capsule and Syrup != Suspension."""
        r_tab_vs_cap = self.matcher.search("Arythrex 200 mg tab", top_k=2)[0]
        self.assertEqual(r_tab_vs_cap["dosage_form"], "capsule")
        self.assertEqual(r_tab_vs_cap["form_compatibility"], CONFLICT)
        self.assertEqual(r_tab_vs_cap["verification_status"], STATUS_FORM_CONFLICT)
        self.assertFalse(r_tab_vs_cap["is_compatible"])
        self.assertTrue(r_tab_vs_cap["abstained"])

        r_susp_vs_syr = self.matcher.search("Alerid susp", top_k=3)
        self.assertTrue(all(not c["is_compatible"] for c in r_susp_vs_syr))
        self.assertEqual(r_susp_vs_syr[0]["form_compatibility"], CONFLICT)

    def test_09_incomplete_db_attributes_and_internal_db_conflicts_require_review(self):
        """Records with missing route/form ('Other', 'Solution') or internal DB conflicts never auto-confirm."""
        # Record with 'Other' form in DB
        other_drugs = [d for d in self.matcher.drugs if d["drug_form"].lower() == "other"]
        self.assertGreater(len(other_drugs), 0)
        od = other_drugs[0]
        r_other = self.matcher.search(od["base_brand"], top_k=2)[0]
        self.assertFalse(r_other["is_compatible"])
        self.assertTrue(r_other["abstained"])
        self.assertIn(r_other["verification_status"], {STATUS_AMBIGUOUS, STATUS_REQUIRES_HUMAN_REVIEW})

        # Internally conflicting DB record: 'Nexium Iv' mislabeled 'I.M. injection' in CSV
        r_nex = self.matcher.search("Nexium IV", top_k=3)
        nex_iv_cands = [c for c in r_nex if (c.get("trade_name") or "").lower() == "nexium iv"]
        if nex_iv_cands:
            self.assertFalse(nex_iv_cands[0]["is_compatible"])
            self.assertTrue(nex_iv_cands[0]["abstained"])
            self.assertEqual(nex_iv_cands[0]["verification_status"], STATUS_REQUIRES_HUMAN_REVIEW)

    def test_10_strength_range_and_exact_compatible_controls(self):
        """Strength ranges require human review; fully matching brand+strength+form+route succeeds as MATCH_CANDIDATE."""
        r_range = self.matcher.search("Mobic 7.5-15 mg tab", top_k=2)[0]
        self.assertEqual(r_range["strength_compatibility"], PARTIAL)
        self.assertFalse(r_range["is_compatible"])
        self.assertTrue(r_range["abstained"])
        self.assertEqual(r_range["verification_status"], STATUS_REQUIRES_HUMAN_REVIEW)

        r_exact = self.matcher.search("Azopt eye drops", top_k=2)[0]
        self.assertEqual(r_exact["candidate_drug_identity"], "Azopt")
        self.assertEqual(r_exact["form_compatibility"], COMPATIBLE)
        self.assertEqual(r_exact["route_compatibility"], COMPATIBLE)
        self.assertEqual(r_exact["verification_status"], STATUS_MATCH_CANDIDATE)
        self.assertTrue(r_exact["is_compatible"])
        self.assertFalse(r_exact["abstained"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
