import os
import re
import difflib
import pandas as pd


def levenshtein_similarity(s1: str, s2: str) -> float:
    """Calculate normalized similarity between two strings [0.0, 1.0]."""
    s1, s2 = s1.lower().strip(), s2.lower().strip()
    if not s1 or not s2:
        return 0.0
    return difflib.SequenceMatcher(None, s1, s2).ratio()


class DrugDictionary:
    """
    Curated Drug Dictionary for post-processing OCR predictions.
    Matches uncertain raw text against known medicine brands and maps to generic names.
    """
    def __init__(self, dataset_root=None):
        self.brand_to_generic = {}
        if dataset_root and os.path.exists(dataset_root):
            self.load_from_dataset(dataset_root)

    def load_from_dataset(self, dataset_root, splits=('Training', 'Validation')):
        """
        Loads known brand-to-generic mappings from Training and Validation splits only
        by default (preventing test-set label leakage into post-processing dictionaries).
        """
        for split in splits:
            csv_path = os.path.join(dataset_root, split, f"{split.lower()}_labels.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                for _, row in df.iterrows():
                    brand = str(row['MEDICINE_NAME']).strip()
                    generic = str(row['GENERIC_NAME']).strip()
                    self.brand_to_generic[brand] = generic

    def match(self, raw_text, top_k=3):
        """
        Rank known medicine candidates by similarity to the raw OCR text.
        Returns list of tuples: (candidate_brand, generic_name, confidence_score)
        """
        raw_text = raw_text.strip()
        if not raw_text:
            return []

        scores = []
        for brand, generic in self.brand_to_generic.items():
            sim = levenshtein_similarity(raw_text, brand)
            scores.append((brand, generic, round(sim, 3)))

        scores.sort(key=lambda x: x[2], reverse=True)
        return scores[:top_k]


class PrescriptionParser:
    """
    Extracts structured fields from prescription line text:
    - Medicine Name
    - Strength (e.g. 500mg)
    - Form (tablet, capsule, syrup, etc.)
    - Frequency & Usage instructions (e.g. 1 cap twice daily)
    """
    STRENGTH_PATTERN = re.compile(r'(\b\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg|%)\b)', re.IGNORECASE)
    FORM_PATTERN = re.compile(r'\b(tab|tablet|cap|capsule|syr|syrup|susp|injection|inj|drop|cream|gel|oint)\b', re.IGNORECASE)
    FREQ_PATTERN = re.compile(r'(\b(?:\d\s*[\+\-]\s*\d\s*[\+\-]\s*\d|once|twice|thrice|\d+\s*times?)\s*(?:daily|a\s*day|every\s*\d+\s*hours?|before\s*meals?|after\s*meals?|at\s*bedtime)?\b)', re.IGNORECASE)

    def __init__(self, drug_dict: DrugDictionary = None):
        self.drug_dict = drug_dict

    def parse_line(self, line_text: str) -> dict:
        text = line_text.strip()

        # Extract strength
        strength_match = self.STRENGTH_PATTERN.search(text)
        strength = strength_match.group(0).strip() if strength_match else None

        # Extract dosage form
        form_match = self.FORM_PATTERN.search(text)
        form = form_match.group(0).strip() if form_match else None

        # Extract frequency / instructions
        freq_match = self.FREQ_PATTERN.search(text)
        frequency = freq_match.group(0).strip() if freq_match else None

        # Remaining words are candidate medicine name
        clean_text = text
        for found in [strength, form, frequency]:
            if found:
                clean_text = clean_text.replace(found, ' ')
        raw_medicine = ' '.join(clean_text.split())

        # Match against dictionary if available
        matched_brand = raw_medicine
        generic_name = None
        confidence = 1.0

        if self.drug_dict and raw_medicine:
            matches = self.drug_dict.match(raw_medicine, top_k=1)
            if matches:
                matched_brand, generic_name, confidence = matches[0]

        return {
            "raw_text": line_text,
            "raw_medicine": raw_medicine,
            "predicted_brand": matched_brand,
            "generic_name": generic_name,
            "confidence": confidence,
            "strength": strength,
            "form": form,
            "instructions": frequency
        }
