import requests
import json

url = "http://127.0.0.1:5000/api/upload"
with open("Prescriptions/Test.jpg", "rb") as f:
    r = requests.post(url, files={"image": f})

print("HTTP Status:", r.status_code)
data = r.json()
print("Pipeline Mode:", data.get("mode"))
print("Has Blue Ink:", data.get("has_blue_ink"), f"({data.get('blue_ratio')}%)")
print("Detected Writing ROI:", data.get("writing_roi"))
print("Column Divider X:", data.get("divider_x"))
print("Total Medication Entries Detected:", data.get("total_detected"))
print("Has Blue Mask:", bool(data.get("blue_mask_image")))
print("Has Suppressed Image:", bool(data.get("suppressed_image")))
print("Has Annotated Image:", bool(data.get("annotated_image")))

for item in data.get("prescriptions", []):
    eid = item.get("id")
    pb = item.get("path_b", {})
    pa = item.get("path_a", {})
    print("=" * 55)
    print(f"Medication Entry #{eid}:")
    print(f"  [Path B - Blue Ink]  OCR: '{pb.get('ocr_text')}' -> Match: '{pb.get('matched_trade_name')}' ({pb.get('confidence')}%)")
    print(f"  [Path A - Grayscale] OCR: '{pa.get('ocr_text')}' -> Match: '{pa.get('matched_trade_name')}' ({pa.get('confidence')}%)")
    print(f"  Status: {pb.get('status')} | Exact: {pb.get('is_exact')}")
    print(f"  Has Paired Instructions: {item.get('has_instructions')} (Image: {bool(item.get('instruction_image'))})")
    print(f"  Available Strengths under Brand: {pb.get('available_strengths')}")
