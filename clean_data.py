import os
import re
import shutil
import pandas as pd


def clean_trade_name(name: str) -> str:
    s = str(name).strip().strip('"').strip("'")

    # 1. Remove pharmacopoeia codes & years: (BP 2016), B.P.2021, USP 43, U.S.P.23, etc.
    s = re.sub(
        r'\(?\b(?:b\.?\s*p\.?|u\.?\s*s\.?\s*p\.?|e\.?\s*p\.?|ph\.?\s*eur\.?)\s*\d{0,4}\)?',
        ' ',
        s,
        flags=re.IGNORECASE
    )

    # 2. Remove W/V, W/W concentration noise
    s = re.sub(r'\b[wv]/[wv]\b', ' ', s, flags=re.IGNORECASE)

    # 3. Separate stuck letters and digits: 'Arythrex200' -> 'Arythrex 200', '100Mg' -> '100 Mg'
    s = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', s)
    s = re.sub(r'(\d)(mg|gm|mcg|ml|iu)\b', r'\1 \2', s, flags=re.IGNORECASE)

    # 4. Strip redundant pharmaceutical form phrases embedded inside Trade Name
    s = re.sub(
        r'\(?\b(?:powder\s+for\s+inj(?:ection)?|for\s+injection\s+concentrate|for\s+injection|'
        r'irrigation\s+solution|i\.?m\.?\s*vial|i\.?v\.?\s*vial|i\.?v\.?\s*infusion|i\.?v\.?\s*amp\.?|'
        r'infusion|eye\s+drops|oral\s+drops|nail\s+lacquer)\b\)?',
        ' ',
        s,
        flags=re.IGNORECASE
    )
    s = re.sub(r'\(\s*(?:cream|ointment|tablet|capsule|syrup|gel|drops|sap)\s*\)', ' ', s, flags=re.IGNORECASE)

    # 5. Strip corporate manufacturer suffixes glued after hyphen (e.g. '- Pharo Pharma', '- High Performance Pharma')
    s = re.sub(
        r'\s*-\s*(?:[a-zA-Z]+\s+)*(?:pharma|pharmaceuticals?|medical|middle\s+east|egypharma|ebewe|wecan)\b.*$',
        '',
        s,
        flags=re.IGNORECASE
    )

    # 6. Clean empty parens, stray punctuation, and extra spaces
    s = re.sub(r'\(\s*\)', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip(" -.,/")

    # Title-case units nicely (Mg, Gm, Ml, Mcg)
    s = re.sub(r'\bmg\b', 'Mg', s, flags=re.IGNORECASE)
    s = re.sub(r'\bgm\b', 'Gm', s, flags=re.IGNORECASE)
    s = re.sub(r'\bml\b', 'Ml', s, flags=re.IGNORECASE)
    s = re.sub(r'\bmcg\b', 'Mcg', s, flags=re.IGNORECASE)
    return s


def clean_drug_database(csv_path="Final_Drug_DB.csv"):
    backup_path = "Final_Drug_DB_raw_backup.csv"
    if not os.path.exists(backup_path):
        shutil.copyfile(csv_path, backup_path)
        print(f"Created raw backup at '{backup_path}'")

    df = pd.read_csv(backup_path, encoding="utf-8")
    initial_count = len(df)

    # Drop nulls
    df = df.dropna(subset=["Trade Name", "Drug Form"]).copy()

    # Filter out bulk hospital electrolyte / multi-chemical IV formulas (> 48 chars with '&' or 'Sodium Chloride')
    raw_trade = df["Trade Name"].astype(str)
    bulk_iv_mask = (raw_trade.str.len() > 45) & (
        raw_trade.str.contains(r'sodium chloride|dextrose|ringer|mannitol|glycine|potassium chloride', case=False, regex=True)
    )
    removed_bulk = int(bulk_iv_mask.sum())
    df = df[~bulk_iv_mask].copy()

    # Clean Trade Name and Drug Form
    df["Trade Name"] = df["Trade Name"].apply(clean_trade_name)
    df["Drug Form"] = df["Drug Form"].astype(str).str.strip()

    # Filter out invalid/too-short names after cleaning
    df = df[df["Trade Name"].str.len() >= 3].copy()

    # Case-insensitive deduplication on (Trade Name, Drug Form)
    df["_dedup_key"] = df["Trade Name"].str.lower() + "||" + df["Drug Form"].str.lower()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"])
    removed_dups = before_dedup - len(df)

    df = df.sort_values(by=["Trade Name", "Drug Form"]).reset_index(drop=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    print("=" * 60)
    print("        DRUG DATABASE CLEANING REPORT (Final_Drug_DB)        ")
    print("=" * 60)
    print(f"Initial Raw Records:                  {initial_count}")
    print(f"Removed Hospital Bulk IV Formulas:    {removed_bulk}")
    print(f"Removed Duplicate / BP-USP Variants:  {removed_dups}")
    print(f"Final Clean Unique Drug Records:      {len(df)}")
    print("=" * 60)


if __name__ == "__main__":
    clean_drug_database()
