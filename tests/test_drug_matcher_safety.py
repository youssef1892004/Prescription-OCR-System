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
    STATUS_LOW_CONFIDENCE,
    STATUS_MATCH_CANDIDATE,
    STATUS_NOT_IN_DATABASE,
    STATUS_REQUIRES_HUMAN_REVIEW,
    STATUS_STRENGTH_CONFLICT,
)


class TestDrugMatcherSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = EgyptianDrugMatcher(csv_path=os.path.join(ROOT, "Final_Drug_DB.csv"))

    def test_01_panadol_syrup_never_returns_compatible_tablet(self):
        """Regression: 'Panadol syr' must NEVER return an adult Tablet as a compatible match."""
        res = self.matcher.search("Panadol syr", top_k=3)
        top = res[0]
        self.assertFalse(top["is_compatible"], f"Expected incompatible match, got: {top}")
        self.assertTrue(top["abstained"])
        self.assertIsNone(top["candidate_drug_identity"])
        self.assertIn(top["verification_status"], {STATUS_FORM_CONFLICT, STATUS_NOT_IN_DATABASE})
        self.assertFalse(top["is_exact"])

    def test_02_cataflam_drops_never_returns_compatible_injection(self):
        """Regression: 'Cataflam drop' must NEVER return I.M. injection as a compatible drops match."""
        res = self.matcher.search("Cataflam drop", top_k=3)
        top = res[0]
        if top["is_compatible"]:
            self.assertIn("drop", (top["canonical_form"] or "").lower())
            self.assertNotIn("injection", (top["drug_form"] or "").lower())
        else:
            self.assertTrue(top["abstained"])
            self.assertIsNone(top["candidate_drug_identity"])
            self.assertIn(top["verification_status"], {STATUS_FORM_CONFLICT, STATUS_NOT_IN_DATABASE, STATUS_LOW_CONFIDENCE})

    def test_03_vitamin_b12_amp_never_returns_vitamin_a(self):
        """Regression: 'Vitamin B 12 amp' must NEVER return Vitamin A as medication identity."""
        res = self.matcher.search("Vitamin B 12 amp", top_k=3)
        for cand in res:
            self.assertNotEqual((cand.get("base_brand") or "").lower(), "vitamin a")
            self.assertNotEqual((cand.get("candidate_drug_identity") or "").lower(), "vitamin a")

    def test_04_gibberish_xqzptl_abstains(self):
        """Regression: 'Xqzptl' must abstain safely."""
        res = self.matcher.search("Xqzptl", top_k=3)
        top = res[0]
        self.assertTrue(top["abstained"])
        self.assertIsNone(top["candidate_drug_identity"])
        self.assertEqual(top["verification_status"], STATUS_NOT_IN_DATABASE)

    def test_05_metopsin_missing_from_db_no_silent_substitution(self):
        """Regression: 'Metopsin' / 'Metopsin tab' (absent from DB) must not silently substitute Heatapsin/Merosatin."""
        for q in ("Metopsin", "Metopsin tab", "Metapsin"):
            res = self.matcher.search(q, top_k=3)
            top = res[0]
            self.assertTrue(top["abstained"], f"Failed abstention for {q}: {top}")
            self.assertIsNone(top["candidate_drug_identity"], f"Substituted identity for {q}: {top}")
            self.assertIn(top["verification_status"], {STATUS_NOT_IN_DATABASE, STATUS_LOW_CONFIDENCE})

    def test_06_arythrex_noisy_output_no_artificial_99_score(self):
        """Regression: 'Arythrex law of #' must NOT receive an artificial 99% score from its first word."""
        res = self.matcher.search("Arythrex law of #", top_k=3)
        top = res[0]
        self.assertLess(top["lexical_similarity"], 80.0)
        self.assertNotEqual(top["confidence"], 99.0)
        self.assertTrue(top["abstained"])
        self.assertIsNone(top["candidate_drug_identity"])

    def test_07_same_brand_different_strength_flags_mismatch(self):
        """Regression: 'Mobic 500 mg' (unregistered strength) must flag STRENGTH_CONFLICT; 'Mobic 7.5 mg' matches 7.5 Mg."""
        res_conflict = self.matcher.search("Mobic 500 mg", top_k=3)
        self.assertEqual(res_conflict[0]["verification_status"], STATUS_STRENGTH_CONFLICT)
        self.assertFalse(res_conflict[0]["is_compatible"])
        self.assertTrue(res_conflict[0]["abstained"])

        res_valid = self.matcher.search("Mobic 7.5 mg tab", top_k=3)
        self.assertEqual(res_valid[0]["trade_name"], "Mobic 7.5 Mg")
        self.assertEqual(res_valid[0]["strength_compatibility"], "COMPATIBLE")
        self.assertEqual(res_valid[0]["verification_status"], STATUS_MATCH_CANDIDATE)
        # Second candidate Mobic 15 Mg must be flagged as strength conflict
        mobic_15 = [c for c in res_valid if c.get("trade_name") == "Mobic 15 Mg"]
        if mobic_15:
            self.assertEqual(mobic_15[0]["strength_compatibility"], "CONFLICT")

    def test_08_same_brand_different_form_flags_mismatch(self):
        """Regression: 'Lasix tab' selects Tablet and flags I.M. injection as FORM_CONFLICT."""
        res = self.matcher.search("Lasix tab", top_k=3)
        self.assertEqual(res[0]["drug_form"], "Tablet")
        self.assertEqual(res[0]["dosage_form_compatibility"], "COMPATIBLE")
        inj = [c for c in res if c.get("drug_form") == "I.M. injection"]
        self.assertTrue(len(inj) >= 1)
        self.assertEqual(inj[0]["dosage_form_compatibility"], "CONFLICT")

    def test_09_empty_and_rx_only_queries_abstain(self):
        """Regression: Empty OCR and Rx-only strings return controlled abstention."""
        for q in ("", "   ", "Rx", "R/", "a"):
            res = self.matcher.search(q, top_k=3)
            self.assertTrue(res[0]["abstained"])
            self.assertIsNone(res[0]["candidate_drug_identity"])
            self.assertIn(res[0]["verification_status"], {STATUS_LOW_CONFIDENCE, STATUS_REQUIRES_HUMAN_REVIEW})

    def test_10_completely_unknown_medication_abstains(self):
        """Regression: Unknown medication 'Zylophrenex 250 mg cap' must not produce a medication identity."""
        res = self.matcher.search("Zylophrenex 250 mg cap", top_k=3)
        self.assertTrue(res[0]["abstained"])
        self.assertIsNone(res[0]["candidate_drug_identity"])
        self.assertEqual(res[0]["verification_status"], STATUS_NOT_IN_DATABASE)

    def test_11_multi_strength_bare_brand_augmentin_is_ambiguous(self):
        """Regression: Bare 'Augmentin' without strength/form must be AMBIGUOUS, never confirmed."""
        res = self.matcher.search("Augmentin", top_k=3)
        self.assertEqual(res[0]["verification_status"], STATUS_AMBIGUOUS)
        self.assertTrue(res[0]["abstained"])
        self.assertFalse(res[0]["is_exact"])

    def test_12_unit_normalization_gram_to_mg_and_arabic_form(self):
        """Unit conversion ('1000 mg' == '1 Gm') and mixed Arabic/English descriptors ('Augmentin 1 gm قرص')."""
        res = self.matcher.search("Augmentin 1000 mg قرص", top_k=3)
        self.assertEqual(res[0]["trade_name"], "Augmentin 1 Gm")
        self.assertEqual(res[0]["strength_compatibility"], "COMPATIBLE")
        self.assertEqual(res[0]["dosage_form_compatibility"], "COMPATIBLE")
        self.assertEqual(res[0]["verification_status"], STATUS_MATCH_CANDIDATE)

    def test_13_panadol_extra_not_confused_with_plain_panadol(self):
        """Combination modifier 'Extra' must match 'Panadol Extra', not plain 'Panadol 500 Mg'."""
        res = self.matcher.search("Panadol Extra tab", top_k=3)
        self.assertEqual(res[0]["trade_name"], "Panadol Extra")
        for c in res:
            if c.get("trade_name"):
                self.assertNotEqual(c["trade_name"], "Panadol 500 Mg")

    def test_14_low_ocr_token_probability_forces_abstention(self):
        """Even a clean string must abstain if genuine OCR token probability is below threshold."""
        res = self.matcher.search("Arythrex 200 mg cap", top_k=3, ocr_token_probability=0.32)
        self.assertEqual(res[0]["verification_status"], STATUS_LOW_CONFIDENCE)
        self.assertTrue(res[0]["abstained"])
        self.assertIsNone(res[0]["candidate_drug_identity"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
