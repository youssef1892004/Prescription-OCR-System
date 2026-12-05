import cv2
import os

img = cv2.imread('Prescriptions/Test.jpg')
art_dir = '.'

ann = img.copy()

# 1. True Medicine Names (Green)
medicines = [
    ("Drug 1: Arythrex 200 Cap", (140, 385, 460, 75)),
    ("Drug 2: Metopsin tab", (140, 525, 460, 85)),
    ("Drug 3: Mobic 15 amp", (140, 695, 460, 85)),
    ("Drug 4: Mark Fast Cap", (140, 880, 460, 95)),
]

for label, (x, y, w, h) in medicines:
    cv2.rectangle(ann, (x, y), (x+w, y+h), (0, 180, 0), 3)
    cv2.putText(ann, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 150, 0), 2)

# 2. Arabic Instructions (Orange)
instructions = [
    ("Instruction 1 (Arabic)", (130, 460, 560, 65)),
    ("Instruction 2 (Arabic)", (130, 610, 560, 75)),
    ("Instruction 3 (Arabic)", (130, 780, 560, 85)),
    ("Instruction 4 (Arabic)", (130, 980, 560, 95)),
]

for label, (x, y, w, h) in instructions:
    cv2.rectangle(ann, (x, y), (x+w, y+h), (0, 140, 255), 2)
    cv2.putText(ann, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 120, 230), 2)

# 3. Diagnosis / Notes (Blue - Right Column)
cv2.rectangle(ann, (750, 240, 350, 90), (220, 100, 0), 2)
cv2.putText(ann, "Diagnosis: Rt knee OA", (750, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 80, 0), 2)

# 4. Rx Symbol (Purple)
for y in [385, 525, 695, 880]:
    cv2.rectangle(ann, (40, y, 90, 80), (180, 0, 180), 2)
    cv2.putText(ann, "Rx", (45, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 0, 160), 2)

out_path = os.path.join(art_dir, 'prescription_breakdown_comparison.jpg')
cv2.imwrite(out_path, ann)
print('Saved visualization to:', out_path)
