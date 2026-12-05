import os
import torch
import cv2
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from egyptian_drug_matcher import EgyptianDrugMatcher

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Running TrOCR Evaluation on device:', device)

matcher = EgyptianDrugMatcher('Final_Drug_DB.csv')
model_dir = 'trocr_prescription_finetuned'
processor = TrOCRProcessor.from_pretrained(model_dir)
model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
model.eval()

art_dir = r'C:\Users\DESKTOP\.gemini\antigravity\brain\39d29494-70c3-47f0-bb9f-adf1acf856c0'

def run_ocr(img_path):
    cv_img = cv2.imread(img_path)
    if cv_img is None:
        return "[Error: Image not found]"
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pv = processor(pil_img, return_tensors='pt').pixel_values.to(device)
    with torch.no_grad():
        out = model.generate(pv, max_new_tokens=20)
        text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
    return text

print("\n" + "="*50)
print("=== TRACK B: Exact Manual Crops of 4 Medicines ===")
print("="*50)

manual_files = [
    ("Drug 1 [Ground Truth: Arythrex 200]", "exact_name_1.jpg"),
    ("Drug 2 [Ground Truth: Metopsin tab]", "exact_name_2.jpg"),
    ("Drug 3 [Ground Truth: Mobic 15 amp]", "exact_name_3.jpg"),
    ("Drug 4 [Ground Truth: Mark Fast Cap]", "exact_name_4.jpg"),
]

track_b_results = []
for label, fname in manual_files:
    fpath = os.path.join(art_dir, fname)
    raw_ocr = run_ocr(fpath)
    match = matcher.search(raw_ocr, top_k=1)[0]
    track_b_results.append((label, raw_ocr, match))
    print(f"\n{label}")
    print(f"  -> TrOCR Raw Output : '{raw_ocr}'")
    print(f"  -> Matched in DB    : '{match['trade_name']}' ({match['drug_form']})")
    print(f"  -> Similarity Score : {match['confidence']}% [{match['status']}]")

print("\n" + "="*50)
print("=== TRACK A: Automated Pipeline Bounding Boxes ===")
print("="*50)

for i in range(1, 8):
    fname = f"test_auto_crop_{i}.jpg"
    fpath = os.path.join(art_dir, fname)
    raw_ocr = run_ocr(fpath)
    match = matcher.search(raw_ocr, top_k=1)[0]
    print(f"\nAuto Box #{i} ({fname})")
    print(f"  -> TrOCR Raw Output : '{raw_ocr}'")
    print(f"  -> Matched in DB    : '{match['trade_name']}' ({match['drug_form']})")
    print(f"  -> Similarity Score : {match['confidence']}% [{match['status']}]")
