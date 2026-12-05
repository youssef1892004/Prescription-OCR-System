import pandas as pd
import re

df = pd.read_csv('Final_Drug_DB.csv')

def parse_brand_and_strength(name):
    pattern = r'(\d+(?:\.\d+)?\s*(?:mg|gm|g|mcg|ml|%|iu|u)(?:/\d*(?:\.\d+)?\s*(?:mg|ml|gm))?)'
    match = re.search(pattern, str(name), re.IGNORECASE)
    strength = match.group(1).strip() if match else "غير محدد"
    base = re.sub(pattern, '', str(name), flags=re.IGNORECASE).strip()
    base = re.sub(r'[\(\)\,\-]+', ' ', base).strip()
    return base, strength

samples = ['Fastofen 120Mg', 'Fastofen 180Mg', 'Mobic 15 Mg', 'Mobic 7.5 Mg', 'Arythrex200 Mg', 'Cataflam 50Mg', 'Panadol Extra']
print("=== Sample Strength Parsing ===")
for s in samples:
    b, st = parse_brand_and_strength(s)
    print(f"'{s}' -> Brand: '{b}' | Strength: '{st}'")

# Check in database
brands = {}
for _, row in df.iterrows():
    trade = str(row['Trade Name']).strip()
    form = str(row.get('Drug Form', '-')).strip()
    base, strength = parse_brand_and_strength(trade)
    b_key = base.lower()
    if b_key not in brands:
        brands[b_key] = {
            "brand_name": base,
            "variants": []
        }
    brands[b_key]["variants"].append({
        "full_name": trade,
        "strength": strength,
        "form": form
    })

print(f"\nTotal unique brand families: {len(brands)} (out of {len(df)} total records)")

# Check Fastofen, Mobic, Arythrex
for q in ['fastofen', 'mobic', 'arythrex', 'mark fast']:
    if q in brands:
        print(f"\nBrand Family: {brands[q]['brand_name']}")
        for v in brands[q]['variants']:
            print(f"  - {v['full_name']} | Strength: {v['strength']} | Form: {v['form']}")
    else:
        print(f"\nBrand '{q}' not found directly in keys.")
