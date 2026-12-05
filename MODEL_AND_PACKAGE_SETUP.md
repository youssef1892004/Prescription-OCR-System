# Portable Source Package & Model Checkpoint Setup Guide

This archive (`verified_source_package.zip`) contains the complete, verified source code, frontend templates, automated regression test suite (`40` tests), Egyptian Drug Authority lexical reference table (`Final_Drug_DB.csv`), and technical audit / remediation documentation for the **Handwritten Medical Prescription OCR — Clinical Decision-Support Prototype**.

Per security, privacy, and repository-size guidelines, **large binary model weights, virtual environments, external training datasets, and unredacted patient prescription photographs are excluded** from this portable source package.

---

## 1. Environment Installation

Create a Python `3.10+` virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 2. Configuring Model Checkpoints Separately

All entrypoints (`app.py`, `streamlit_app.py`, `main.py`, `benchmark_metrics.py`) load models through `ocr_models.py` (`UnifiedOCREngine`) with **strict checkpoint verification and zero silent fallback**.

### A. Default Production OCR Profile (`trocr_base_handwritten`)
- **Checkpoint:** `microsoft/trocr-small-handwritten` (downloaded automatically on first run by HuggingFace `transformers` into `~/.cache/huggingface/hub`, or point `checkpoint_override` to a local mirror directory).
- **Used by:** `app.py`, `streamlit_app.py` (default), and `main.py --server`.

### B. Baseline Word-Level CRNN Profile (`crnn_ctc_baseline`)
- **Expected Path:** `./best_crnn.pth` in the project root (`SHA-256: ee789f63fb170f440287eeb997af0a9c84a132e6b281ac3e548d37e745a001ee`).
- Place `best_crnn.pth` in the project root before starting `app.py` / `streamlit_app.py` (which run side-by-side CRNN baseline comparison by default), or pass `enable_crnn_baseline=False` to `FullPrescriptionProcessor` if running TrOCR standalone.

### C. Experimental Bangladeshi Word-Tuned TrOCR Profile (`trocr_bd_finetuned`)
- **Expected Directory:** `./trocr_prescription_finetuned/` containing `config.json`, `generation_config.json`, `preprocessor_config.json`, `tokenizer_config.json`, `tokenizer.json`, `special_tokens_map.json`, `sentencepiece.bpe.model`, and `model.safetensors` (`SHA-256: d51a52830c5d2575ad02d8b1b27f30bf72bf4cc9419deeaa01d95276bbb2a3cf`).
- **Used by:** `python main.py --benchmark` (`benchmark_metrics.py`) or selectable via `RX_OCR_MODEL_ID=trocr_bd_finetuned`.

---

## 3. Optional Datasets & Demo Sample Placement

- **Demo Sample (`Prescriptions/Test.jpg`):** Place an approved de-identified prescription sample at `Prescriptions/Test.jpg` to enable the quick demo button (`/api/sample`). Never place unredacted patient-identifiable prescriptions into version control.
- **Bangladeshi Handwritten Word Dataset:** Place `Doctor’s Handwritten Prescription BD dataset/` (`Training/`, `Validation/`, `Testing/`) in the project root to run `dataset_integrity.py`, `evaluate.py`, or `benchmark_metrics.py`. Clean leak-free split manifests are pre-included under `technical_audit/remediation/manifests/`.

---

## 4. Running the Application & Automated Tests

```powershell
# Start Flask Web Application (http://127.0.0.1:5000)
python app.py

# Or via Unified CLI Controller
python main.py --server --model-id trocr_base_handwritten --port 5000

# Start Unified Streamlit Interface
streamlit run streamlit_app.py

# Run Full Automated Regression Test Suite
python -m unittest discover -s tests -p "test_*.py" -v
```
