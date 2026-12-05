import os
import torch
from torch.utils.data import DataLoader
from dataset import PrescriptionDataset, collate_fn, ctc_decode
from model import CRNN
from postprocess import DrugDictionary, levenshtein_similarity


def edit_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein distance between two strings."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]


def evaluate_test_set(data_root="Doctor’s Handwritten Prescription BD dataset", model_path="best_crnn.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating using device: {device}")

    # Load drug dictionary for post-processing
    drug_dict = DrugDictionary(dataset_root=data_root)

    # Load test set
    test_csv = os.path.join(data_root, "Testing", "testing_labels.csv")
    test_dir = os.path.join(data_root, "Testing", "testing_words")
    test_set = PrescriptionDataset(test_csv, test_dir)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False, collate_fn=collate_fn)

    # Load trained model
    model = CRNN().to(device)
    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found! Please run train.py first.")
        return
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    total_chars = 0
    total_char_edits = 0
    raw_exact_matches = 0
    post_exact_matches = 0
    top3_matches = 0
    total_samples = 0

    samples_to_show = []

    with torch.no_grad():
        for images, targets, target_lengths, labels, generics in test_loader:
            images = images.to(device)
            preds = model(images)
            decoded = ctc_decode(preds)

            for i, (pred_raw, true_label, true_generic) in enumerate(zip(decoded, labels, generics)):
                total_samples += 1
                pred_raw = pred_raw.strip()
                true_label = true_label.strip()

                # Character Error Rate (CER) calculation
                dist = edit_distance(pred_raw, true_label)
                total_char_edits += dist
                total_chars += max(len(true_label), 1)

                # Raw exact match
                if pred_raw == true_label:
                    raw_exact_matches += 1

                # Post-processing dictionary matching
                matches = drug_dict.match(pred_raw, top_k=3)
                best_match = matches[0][0] if matches else pred_raw
                best_generic = matches[0][1] if matches else ""
                best_conf = matches[0][2] if matches else 0.0

                if best_match == true_label:
                    post_exact_matches += 1

                if any(m[0] == true_label for m in matches):
                    top3_matches += 1

                if len(samples_to_show) < 8:
                    samples_to_show.append({
                        "truth": true_label,
                        "raw_ocr": pred_raw,
                        "corrected": best_match,
                        "generic": best_generic,
                        "conf": best_conf
                    })

    cer = (total_char_edits / total_chars) * 100
    wer = ((total_samples - raw_exact_matches) / total_samples) * 100
    raw_acc = (raw_exact_matches / total_samples) * 100
    post_acc = (post_exact_matches / total_samples) * 100
    top3_acc = (top3_matches / total_samples) * 100

    print("\n" + "=" * 62)
    print("  CRNN+CTC EVALUATION REPORT [BANGLADESHI 78-BRAND WORD SET]  ")
    print("=" * 62)
    print(f"Model ID:                           crnn_ctc_baseline ({model_path})")
    print(f"Alphabet Note:                      42-char BD alphabet (digits 0-9 & 12 letters unsupported)")
    print(f"Dictionary Scope:                   {len(drug_dict.brand_to_generic)} BD Train+Val brands (Testing excluded)")
    print(f"Total Test Samples:                 {total_samples}")
    print(f"Character Error Rate (CER):         {cer:.2f}%")
    print(f"Word Error Rate (WER):              {wer:.2f}%")
    print(f"Raw OCR Word Accuracy:              {raw_acc:.2f}%")
    print(f"Closed-78 Dict Accuracy (Top-1):    {post_acc:.2f}% (NOT Egyptian 11,482-drug accuracy)")
    print(f"Closed-78 Dict Accuracy (Top-3):    {top3_acc:.2f}%")
    print("=" * 62)

    print("\nSample Predictions:")
    print(f"{'Ground Truth':<15} | {'Raw OCR':<15} | {'Corrected':<15} | {'Generic Name':<15} | {'Conf':<6}")
    print("-" * 75)
    for s in samples_to_show:
        print(f"{s['truth']:<15} | {s['raw_ocr']:<15} | {s['corrected']:<15} | {s['generic']:<15} | {s['conf']:<6.2f}")


if __name__ == "__main__":
    evaluate_test_set()
