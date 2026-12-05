# Handwritten OCR System for Prescriptions (AI-Assisted Approach)

مشروع تخرج متكامل للتعرف الضوئي على الروشتات والكلمات الطبية المكتوبة بخط اليد باستخدام التعلم العميق (PyTorch)، مصمم بناءً على العرض التقديمي ومطابق لمعمارية النظام وخطوات المعالجة المقترحة.

---

## 📌 أهداف ومراحل المشروع (وفقاً للـ Presentation)

1. **مدخلات الصور والمعالجة الأولية (Pre-processing):**
   - تحويل الصور إلى Grayscale وتوحيد المقاس (32x128) وتطبيع التباين (Normalization).
2. **التعرف على النص المكتوب بخط اليد (Text Recognition):**
   - بناء معمارية **CRNN (CNN + BiLSTM + CTC)** باستخدام **PyTorch** لقراءة الأحرف بدقة وتفادي مشاكل التصنيف الثابت.
3. **المعالجة اللاحقة ومطابقة قاموس الأدوية (Post-processing & Drug Dictionary):**
   - مطابقة النص الناتج تلقائياً مع قاموس الأدوية المقترحة واستخراج الاسم العلمي (Generic Name) وحساب نسبة الثقة (Confidence Score).
4. **استخراج البيانات المهيكلة (Information Extraction):**
   - استخراج اسم الدواء، التركيز (Strength: e.g., 500mg)، شكل الجرعة (Form: e.g., capsule)، وتعليمات الاستخدام (Frequency: e.g., twice daily).
5. **التقييم الشامل (Evaluation Metrics):**
   - حساب مقاييس الدقة المعتمدة: **CER** (Character Error Rate) و **WER** (Word Error Rate) ومطابقة القاموس (Top-1 / Top-3).

---

## 📁 هيكل المشروع

```text
Selected/
├── main.py                                  # الملف الرئيسي لتشغيل المشروع بالكامل دفعة واحدة
├── dataset.py                               # تحميل البيانات، معالجة الصور، جدول الأحرف ومفكك CTC
├── model.py                                 # نموذج CRNN المبني بـ PyTorch (CNN + 2xBiLSTM + Linear)
├── postprocess.py                           # قاموس الأدوية، مطابقة التشابه، ومحلل بيانات الروشتة
├── train.py                                 # تدريب النموذج مع تتبع Loss وحفظ أفضل وزن
├── evaluate.py                              # تقييم الاختبار وحساب CER و WER ودقة المطابقة
├── demo.py                                  # تجربة النظام على صورة مفردة وعرض النتائج والتحليل
├── Doctor’s Handwritten Prescription BD dataset/   # مجلد البيانات (Training, Validation, Testing)
└── Handwritten_OCR_System_for_Prescriptions.pptx   # ملف العرض التقديمي للمشروع
```

---

## 🚀 كيفية التشغيل (How to Run)

### تشغيل المشروع بالكامل بضغطة واحدة (All-in-One):
```bash
python main.py
```
*سيقوم السكريبت بفحص وجود النموذج المدرب، ثم تشغيل التقييم الشامل (CER & WER)، يليه تشغيل تجربة التعرف واستخراج بيانات الروشتة تلقائياً.*

*(إذا أردت إعادة تدريب النموذج من الصفر في أي وقت، فقط أضف `--train`):*
```bash
python main.py --train
```

---

## 🚀 كيفية التشغيل (How to Run)

### 1. تدريب النموذج (Training)
```bash
python train.py --epochs 15 --batch_size 32
```
*يتم حفظ أفضل نموذج تلقائياً باسم `best_crnn.pth`.*

### 2. تقييم النموذج وحساب المقاييس (Evaluation)
```bash
python evaluate.py
```
*يحسب معدلات CER, WER, ودقة الكلمات قبل وبعد التصحيح بالقاموس على بيانات الـ Testing.*

### 3. تجربة التنبؤ واستخراج البيانات (Inference & Demo)
```bash
python demo.py
# أو تجربة صورة محددة:
python demo.py --image "Doctor’s Handwritten Prescription BD dataset/Testing/testing_words/0.png"
```
