import argparse
import os
import pandas as pd
from PIL import Image
from tqdm import tqdm

from ocr_models import UnifiedOCREngine
from postprocess import DrugDictionary


def edit_distance(s1: str, s2: str) -> int:
    """Levenshtein edit distance."""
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


def run_benchmark(
    data_root: str = "Doctor’s Handwritten Prescription BD dataset",
    sample_limit: int = None,
    model_id: str = "trocr_bd_finetuned",
    checkpoint_override: str = None,
):
    print("=" * 62)
    print("  BD HANDWRITTEN WORD DATASET BENCHMARK (EXPLICIT MODEL)      ")
    print("=" * 62)

    engine = UnifiedOCREngine(model_id=model_id, checkpoint_override=checkpoint_override)
    meta = engine.metadata()
    print(f"Model ID:        {meta['model_id']}")
    print(f"Checkpoint:      {meta['checkpoint']}")
    print(f"Architecture:    {meta['architecture']}")
    print(f"Device:          {meta['device']}")

    # Strict Train+Validation dictionary (excludes Testing split labels)
    drug_dict = DrugDictionary(dataset_root=data_root)

    test_csv = os.path.join(data_root, "Testing", "testing_labels.csv")
    test_dir = os.path.join(data_root, "Testing", "testing_words")
    df = pd.read_csv(test_csv)
    if sample_limit is not None and sample_limit < len(df):
        # Stratified/seeded sample rather than biased alphabetical head()
        df = df.sample(n=sample_limit, random_state=42).reset_index(drop=True)
        split_note = f"Seeded Random Subset (n={len(df)} of 780)"
    else:
        split_note = f"Full BD Test Split (n={len(df)})"

    total_samples = len(df)
    total_chars = 0
    total_char_dist = 0
    raw_exact_matches = 0
    top1_matches = 0
    top3_matches = 0
    rejected_count = 0

    print(f"Dataset Split:   {split_note}")
    print(f"Dictionary Size: {len(drug_dict.brand_to_generic)} closed-set Bangladeshi brands")

    for _, row in tqdm(df.iterrows(), total=total_samples, desc="Benchmarking"):
        img_name = str(row["IMAGE"]).strip()
        truth = str(row["MEDICINE_NAME"]).strip()
        img_path = os.path.join(test_dir, img_name)

        image = Image.open(img_path).convert("RGB")
        res = engine.infer_crop(image)
        ocr_text = res.raw_text.strip()

        dist = edit_distance(ocr_text.lower(), truth.lower())
        total_char_dist += dist
        total_chars += max(len(truth), 1)

        if ocr_text.lower() == truth.lower():
            raw_exact_matches += 1

        matches = drug_dict.match(ocr_text, top_k=3)
        best_brand, _, best_sim = matches[0] if matches else ("", "", 0.0)

        if best_sim < 0.72 or (res.mean_token_probability is not None and res.mean_token_probability < 0.50):
            rejected_count += 1

        if best_brand.lower() == truth.lower():
            top1_matches += 1

        if any(m[0].lower() == truth.lower() for m in matches):
            top3_matches += 1

    cer = (total_char_dist / max(total_chars, 1)) * 100
    wer = ((total_samples - raw_exact_matches) / max(total_samples, 1)) * 100
    top1_acc = (top1_matches / max(total_samples, 1)) * 100
    top3_acc = (top3_matches / max(total_samples, 1)) * 100
    rejection_rate = (rejected_count / max(total_samples, 1)) * 100

    print("\n" + "=" * 62)
    print("  EVALUATION REPORT [DATASET: BANGLADESHI 78-BRAND WORD SET]  ")
    print("=" * 62)
    print(f"Model Evaluated:                {meta['model_id']} ({meta['checkpoint']})")
    print(f"Total Evaluated Samples:        {total_samples}")
    print(f"Character Error Rate (CER):     {cer:.2f}%")
    print(f"Word Error Rate (WER):          {wer:.2f}%")
    print(f"Raw Exact Word Accuracy:        {raw_exact_matches / max(total_samples, 1) * 100:.2f}%")
    print(f"Closed-78 Dict Top-1 Accuracy:  {top1_acc:.2f}% (NOT generalizable to 11,482 Egyptian drugs)")
    print(f"Closed-78 Dict Top-3 Accuracy:  {top3_acc:.2f}%")
    print(f"Low-Confidence Abstention Rate: {rejection_rate:.2f}%")
    print("=" * 62)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit (default: full 780 test set)")
    parser.add_argument("--model-id", type=str, default="trocr_bd_finetuned")
    args = parser.parse_args()
    run_benchmark(sample_limit=args.limit, model_id=args.model_id)
