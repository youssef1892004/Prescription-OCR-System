import os
import argparse
import torch
from PIL import Image
from dataset import transform, ctc_decode
from model import CRNN
from postprocess import DrugDictionary, PrescriptionParser


def predict_image(image_path, model, drug_dict, device):
    """Run end-to-end inference on a single handwritten prescription word image."""
    image = Image.open(image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        preds = model(tensor)
        decoded = ctc_decode(preds)
        raw_text = decoded[0].strip()

    suggestions = drug_dict.match(raw_text, top_k=3)
    best_brand, generic, conf = suggestions[0] if suggestions else (raw_text, "Unknown", 0.0)

    return {
        "image_path": image_path,
        "raw_ocr": raw_text,
        "corrected_brand": best_brand,
        "generic_name": generic,
        "confidence": conf,
        "alternatives": suggestions[1:]
    }


def main():
    parser = argparse.ArgumentParser(description="Handwritten Prescription OCR Demo")
    parser.add_argument("--image", type=str, default=None, help="Path to a prescription word image")
    parser.add_argument("--model", type=str, default="best_crnn.pth", help="Path to trained CRNN model weights")
    args = parser.parse_args()

    data_root = "Doctor’s Handwritten Prescription BD dataset"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Drug Dictionary
    drug_dict = DrugDictionary(dataset_root=data_root)

    # Load Model
    model = CRNN().to(device)
    if os.path.exists(args.model):
        model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
        print(f"Loaded trained model weights from '{args.model}'")
    else:
        print(f"Warning: '{args.model}' not found. Using untrained weights for demonstration.")
    model.eval()

    # Determine test image
    image_path = args.image
    if not image_path or not os.path.exists(image_path):
        sample_img = os.path.join(data_root, "Testing", "testing_words", "0.png")
        if os.path.exists(sample_img):
            image_path = sample_img
        else:
            print("No image provided and default sample not found.")
            return

    print("\n" + "=" * 50)
    print("      HANDWRITTEN OCR INFERENCE RESULT      ")
    print("=" * 50)
    res = predict_image(image_path, model, drug_dict, device)
    print(f"Input Image:       {res['image_path']}")
    print(f"Raw OCR Output:    {res['raw_ocr']}")
    print(f"Suggested Brand:   {res['corrected_brand']}")
    print(f"Generic Name:      {res['generic_name']}")
    print(f"Confidence Score:  {res['confidence'] * 100:.1f}%")
    if res['alternatives']:
        print("Alternatives:")
        for brand, gen, score in res['alternatives']:
            print(f"  - {brand} ({gen}) [score: {score:.2f}]")

    print("\n" + "=" * 50)
    print("    PRESCRIPTION FIELD PARSER DEMONSTRATION ")
    print("=" * 50)
    parser = PrescriptionParser(drug_dict)
    sample_rx = f"{res['corrected_brand']} 500 mg 1 cap twice daily"
    parsed = parser.parse_line(sample_rx)
    print(f"Sample Input:     \"{sample_rx}\"")
    print(f"Extracted Medicine: {parsed['predicted_brand']} (Generic: {parsed['generic_name']})")
    print(f"Extracted Strength: {parsed['strength']}")
    print(f"Extracted Form:     {parsed['form']}")
    print(f"Instructions:       {parsed['instructions']}")
    print("=" * 50)


if __name__ == "__main__":
    main()
