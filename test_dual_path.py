import cv2
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from handwriting_extractor import HandwritingExtractor
from medication_segmenter import MedicationSegmenter
from egyptian_drug_matcher import EgyptianDrugMatcher

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

matcher = EgyptianDrugMatcher('Final_Drug_DB.csv')
model_dir = 'trocr_prescription_finetuned'
processor = TrOCRProcessor.from_pretrained(model_dir)
model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
model.eval()

img = cv2.imread('Prescriptions/Test.jpg')
ext = HandwritingExtractor()
seg = MedicationSegmenter()

# Path B: Blue-ink extraction and printed text suppression
mask = ext.extract_blue_ink_mask(img)
suppressed = ext.suppress_printed_text(img, mask)
roi, div_x = ext.detect_writing_roi(img, mask)

# Path A: Grayscale enhanced image
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
gray_enhanced = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)

entries = seg.segment_medication_entries(img, mask, roi, div_x)

def run_trocr(cv_crop):
    rgb = cv2.cvtColor(cv_crop, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pv = processor(pil_img, return_tensors='pt').pixel_values.to(device)
    with torch.no_grad():
        out = model.generate(pv, max_new_tokens=22)
        text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
    return text

print("\n" + "="*65)
print("=== DUAL-PATH COMPARISON: PATH A (GRAY) vs PATH B (BLUE-INK) ===")
print("="*65)

ground_truth = [
    "Arythrex 200 Cap",
    "Metopsin tab",
    "Mobic 15 amp",
    "Mark Fast Cap"
]

for idx, e in enumerate(entries):
    gt = ground_truth[idx] if idx < len(ground_truth) else "Unknown"
    drug_box = e["drug_box"]

    # Crop Path A (Grayscale)
    crop_a = seg.crop_padded(gray_enhanced, drug_box)
    ocr_a = run_trocr(crop_a)
    match_a = matcher.search(ocr_a, top_k=1)[0]

    # Crop Path B (Blue-Ink Printed-Suppressed)
    crop_b = seg.crop_padded(suppressed, drug_box)
    ocr_b = run_trocr(crop_b)
    match_b = matcher.search(ocr_b, top_k=1)[0]

    print(f"\nMedication #{e['entry_id']} [Ground Truth: {gt}]")
    print(f"  [Path A - Grayscale] : OCR: '{ocr_a}' -> Match: '{match_a['trade_name']}' ({match_a['confidence']}%)")
    print(f"  [Path B - Blue-Ink]  : OCR: '{ocr_b}' -> Match: '{match_b['trade_name']}' ({match_b['confidence']}%)")
    print(f"  Has Instructions     : {e['has_instructions']}")
