import argparse
import io
import os
import random
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from tqdm import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from handwriting_extractor import HandwritingExtractor
from medication_segmenter import MedicationSegmenter


def augment_handwriting_pil(img: Image.Image, rng: Optional[random.Random] = None) -> Image.Image:
    """
    Applies handwriting-safe augmentations (no flips, preserves reading direction):
    - Slight rotation / affine shear & scale
    - Ink thickness variation (erosion / dilation)
    - Brightness / contrast jitter + mild Gaussian blur or JPEG compression noise
    """
    r = rng or random
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]

    # 1. Slight affine (rotation +-3 deg, scale 0.94..1.05, shear +-3 deg)
    angle = r.uniform(-3.0, 3.0)
    scale = r.uniform(0.94, 1.05)
    tx = r.uniform(-0.02, 0.02) * w
    ty = r.uniform(-0.03, 0.03) * h
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    arr = cv2.warpAffine(arr, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

    # 2. Ink thickness variation (30% chance)
    p_morph = r.random()
    if p_morph < 0.18:
        k = np.ones((2, 2), np.uint8)
        arr = cv2.erode(arr, k, iterations=1)  # slightly thicker dark ink
    elif p_morph < 0.32:
        k = np.ones((2, 2), np.uint8)
        arr = cv2.dilate(arr, k, iterations=1)  # slightly thinner ink

    # 3. Mild blur (25% chance)
    if r.random() < 0.25:
        arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=r.uniform(0.3, 0.8))

    out = Image.fromarray(arr)

    # 4. Brightness / contrast jitter
    if r.random() < 0.7:
        out = T.ColorJitter(brightness=0.18, contrast=0.22, saturation=0.1)(out)

    # 5. Mild JPEG compression artifact (30% chance)
    if r.random() < 0.30:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=r.randint(55, 85))
        buf.seek(0)
        out = Image.open(buf).convert("RGB")

    return out


def build_augmented_dataset(
    csv_path: str,
    img_dir: str,
    out_dir: str,
    augment_factor: int = 4,
    seed: int = 42,
) -> str:
    """
    Expands a labeled (IMAGE, TEXT/MEDICINE_NAME) dataset offline by generating
    `augment_factor` augmented copies per image and returns the new CSV path.
    """
    df = pd.read_csv(csv_path)
    text_col = "TEXT" if "TEXT" in df.columns else "MEDICINE_NAME"
    df = df.dropna(subset=["IMAGE", text_col]).reset_index(drop=True)

    os.makedirs(out_dir, exist_ok=True)
    aug_img_dir = os.path.join(out_dir, "images")
    os.makedirs(aug_img_dir, exist_ok=True)

    rng = random.Random(seed)
    rows = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating augmented dataset"):
        img_name = str(row["IMAGE"]).strip()
        label = str(row[text_col]).strip()
        src_path = os.path.join(img_dir, img_name)
        if not os.path.isfile(src_path) or not label:
            continue

        base_img = Image.open(src_path).convert("RGB")
        stem, _ = os.path.splitext(os.path.basename(img_name))

        # Save original
        orig_name = f"{stem}_orig.png"
        base_img.save(os.path.join(aug_img_dir, orig_name))
        rows.append({"IMAGE": orig_name, "TEXT": label})

        # Save augmented variants
        for k in range(1, augment_factor + 1):
            aug_img = augment_handwriting_pil(base_img, rng=rng)
            aug_name = f"{stem}_aug{k}.png"
            aug_img.save(os.path.join(aug_img_dir, aug_name))
            rows.append({"IMAGE": aug_name, "TEXT": label})

    out_csv = os.path.join(out_dir, "labels.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Augmented dataset created: {len(rows)} samples saved to '{out_csv}'")
    return out_csv


def prepare_crops_from_prescriptions(data_dir: str = "data", out_dir: str = "data_crops") -> str:
    """
    Segments full prescription images in `data_dir` into drug-line crops and writes
    `labels_template.csv` so you can fill in ground-truth English drug names for fine-tuning.
    """
    os.makedirs(out_dir, exist_ok=True)
    crops_dir = os.path.join(out_dir, "images")
    os.makedirs(crops_dir, exist_ok=True)

    extractor = HandwritingExtractor()
    segmenter = MedicationSegmenter()
    rows = []

    files = sorted(
        f for f in os.listdir(data_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))
    )
    for fname in tqdm(files, desc=f"Segmenting prescriptions in '{data_dir}'"):
        fpath = os.path.join(data_dir, fname)
        bgr = cv2.imread(fpath)
        if bgr is None:
            continue
        stem = os.path.splitext(fname)[0]
        bgr, _ = extractor.detect_orientation(bgr, auto_correct=True)
        has_blue, _ = extractor.has_blue_ink(bgr)
        if has_blue:
            raw_blue = extractor.extract_blue_ink_mask(bgr)
            mask, _ = extractor.build_solid_ink_mask(bgr, raw_blue)
            display_base = extractor.suppress_printed_text(bgr, raw_blue)
        else:
            mask = extractor.extract_grayscale_fallback(bgr)
            display_base = bgr
        writing_roi, divider_x = extractor.detect_writing_roi(bgr, mask)
        entries = segmenter.segment_medication_entries(bgr, mask, writing_roi, divider_x)
        for idx, entry in enumerate(entries, start=1):
            crop = segmenter.crop_padded(display_base, entry["drug_box"])
            if crop is None or crop.size == 0:
                continue
            crop_name = f"{stem}_entry{idx}.png"
            cv2.imwrite(os.path.join(crops_dir, crop_name), crop)
            rows.append({"IMAGE": crop_name, "TEXT": "", "SOURCE_RX": fname})

    out_csv = os.path.join(out_dir, "labels_template.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Extracted {len(rows)} medication line crops into '{crops_dir}'.")
    print(f"Fill the 'TEXT' column in '{out_csv}' and then run fine-tuning!")
    return out_csv


class PrescriptionOCRDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: str,
        processor: TrOCRProcessor,
        max_target_length: int = 32,
        augment: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.processor = processor
        self.max_target_length = max_target_length
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row["IMAGE"]).strip()
        text = str(row["TEXT"]).strip()

        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.augment:
            image = augment_handwriting_pil(image)

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}


def train_trocr(
    csv_path: str,
    img_dir: str,
    val_csv_path: Optional[str] = None,
    val_img_dir: Optional[str] = None,
    model_name: str = "microsoft/trocr-base-handwritten",
    output_dir: str = "trocr_prescription_finetuned",
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 5e-5,
    val_ratio: float = 0.15,
    max_samples: Optional[int] = None,
    val_max_samples: Optional[int] = None,
    use_fp16: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(csv_path)
    text_col = "TEXT" if "TEXT" in df.columns else "MEDICINE_NAME"
    df = df.rename(columns={text_col: "TEXT"}).dropna(subset=["IMAGE", "TEXT"])
    df["TEXT"] = df["TEXT"].astype(str).str.strip()
    df = df[df["TEXT"] != ""].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError(f"No labeled rows found in '{csv_path}'. Please populate the TEXT column first.")

    if max_samples and len(df) > max_samples:
        # Stratified sampling across drug brands so every brand is represented evenly
        n_groups = max(1, df["TEXT"].nunique())
        per_group = max(1, max_samples // n_groups)
        df = (
            df.groupby("TEXT", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), per_group), random_state=42))
            .reset_index(drop=True)
        )
        if len(df) > max_samples:
            df = df.sample(max_samples, random_state=42).reset_index(drop=True)

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    if val_csv_path and val_img_dir:
        vdf = pd.read_csv(val_csv_path)
        vcol = "TEXT" if "TEXT" in vdf.columns else "MEDICINE_NAME"
        vdf = vdf.rename(columns={vcol: "TEXT"}).dropna(subset=["IMAGE", "TEXT"])
        vdf["TEXT"] = vdf["TEXT"].astype(str).str.strip()
        val_df = vdf[vdf["TEXT"] != ""].reset_index(drop=True)
        if val_max_samples and len(val_df) > val_max_samples:
            val_df = val_df.sample(val_max_samples, random_state=42).reset_index(drop=True)
        train_df = df
    else:
        val_img_dir = img_dir
        val_n = max(1, int(len(df) * val_ratio)) if len(df) >= 10 else 0
        val_df = df.iloc[:val_n]
        train_df = df.iloc[val_n:]

    print("=" * 60)
    print(f"  FINE-TUNING {model_name} (2GB-VRAM Optimized)")
    print("=" * 60)
    print(f"Device: {device} | FP16: {use_fp16 and device.type == 'cuda'}")
    print(f"Train samples: {len(train_df)} | Val samples: {len(val_df)}")

    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name, use_safetensors=True)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    amp_enabled = use_fp16 and device.type == "cuda"

    def _apply_freeze_and_half():
        # Freeze Vision Encoder and lower Decoder layers so trocr-base-handwritten fits in 2 GB VRAM
        for param in model.encoder.parameters():
            param.requires_grad = False
        if amp_enabled:
            model.encoder.half()

        dec = getattr(getattr(model.decoder, "model", None), "decoder", None)
        if dec is not None and hasattr(dec, "layers") and len(dec.layers) > 2:
            for layer in dec.layers[:-2]:
                for param in layer.parameters():
                    param.requires_grad = False
                if amp_enabled:
                    layer.half()
            if hasattr(dec, "embed_tokens"):
                for param in dec.embed_tokens.parameters():
                    param.requires_grad = False
                if amp_enabled:
                    dec.embed_tokens.half()

    _apply_freeze_and_half()
    model = model.to(device)
    train_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters (Top Decoder + LM Head): {sum(p.numel() for p in train_params):,}")

    train_set = PrescriptionOCRDataset(train_df, img_dir, processor, augment=True)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = (
        DataLoader(PrescriptionOCRDataset(val_df, val_img_dir, processor, augment=False), batch_size=batch_size, shuffle=False)
        if len(val_df) > 0
        else None
    )

    optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(enumerate(train_loader, start=1), total=len(train_loader), desc=f"Epoch {epoch}/{epochs}")

        for step, batch in pbar:
            pixel_values = batch["pixel_values"].to(device)
            if amp_enabled:
                pixel_values = pixel_values.half()
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss / grad_accum

            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_loss += outputs.loss.item()
            pbar.set_postfix({"loss": f"{outputs.loss.item():.4f}"})

        avg_train = train_loss / max(1, len(train_loader))
        avg_val = avg_train
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    pixel_values = batch["pixel_values"].to(device)
                    if amp_enabled:
                        pixel_values = pixel_values.half()
                    labels = batch["labels"].to(device)
                    with torch.amp.autocast("cuda", enabled=amp_enabled):
                        val_loss += model(pixel_values=pixel_values, labels=labels).loss.item()
            avg_val = val_loss / max(1, len(val_loader))

        print(f"Epoch {epoch}/{epochs} -> train_loss={avg_train:.4f} | val_loss={avg_val:.4f}")
        if avg_val <= best_val_loss:
            best_val_loss = avg_val
            os.makedirs(output_dir, exist_ok=True)
            model.float().save_pretrained(output_dir)
            processor.save_pretrained(output_dir)
            if epoch < epochs and amp_enabled:
                _apply_freeze_and_half()
            print(f"Saved best checkpoint to '{output_dir}' (val_loss={best_val_loss:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Augment and fine-tune TrOCR-Base-Handwritten on prescription crops.")
    parser.add_argument("--prepare_crops_from", type=str, default=None, help="Extract unlabeled crops & CSV template from folder (e.g. data)")
    parser.add_argument("--csv", type=str, default=None, help="Path to labeled CSV (IMAGE, TEXT)")
    parser.add_argument("--img_dir", type=str, default="data_crops/images", help="Directory containing cropped drug images")
    parser.add_argument("--val_csv", type=str, default=None, help="Optional validation CSV (IMAGE, TEXT/MEDICINE_NAME)")
    parser.add_argument("--val_img_dir", type=str, default=None, help="Optional validation image directory")
    parser.add_argument("--augment_factor", type=int, default=2, help="Offline augmented copies per labeled image (0 to skip)")
    parser.add_argument("--model_name", type=str, default="microsoft/trocr-base-handwritten")
    parser.add_argument("--output_dir", type=str, default="trocr_prescription_finetuned")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--val_max_samples", type=int, default=None)
    args = parser.parse_args()

    if args.prepare_crops_from:
        prepare_crops_from_prescriptions(data_dir=args.prepare_crops_from, out_dir="data_crops")
    elif args.csv:
        csv_to_use = args.csv
        img_dir_to_use = args.img_dir
        if args.augment_factor > 0:
            aug_dir = "augmented_dataset"
            csv_to_use = build_augmented_dataset(args.csv, args.img_dir, aug_dir, augment_factor=args.augment_factor)
            img_dir_to_use = os.path.join(aug_dir, "images")
        train_trocr(
            csv_path=csv_to_use,
            img_dir=img_dir_to_use,
            val_csv_path=args.val_csv,
            val_img_dir=args.val_img_dir,
            model_name=args.model_name,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            max_samples=args.max_samples,
            val_max_samples=args.val_max_samples,
        )
    else:
        parser.print_help()
