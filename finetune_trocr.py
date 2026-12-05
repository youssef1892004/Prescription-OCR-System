import os
import argparse
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from tqdm import tqdm


class PrescriptionDataset(Dataset):
    def __init__(self, csv_path, img_dir, processor, max_target_length=20, max_samples=None):
        self.df = pd.read_csv(csv_path)
        if max_samples:
            self.df = self.df.sample(min(max_samples, len(self.df)), random_state=42).reset_index(drop=True)
        self.img_dir = img_dir
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row["IMAGE"]
        text = str(row["MEDICINE_NAME"]).strip()

        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)

        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
            return_tensors="pt"
        ).input_ids.squeeze(0)

        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {"pixel_values": pixel_values, "labels": labels}


def train_trocr(data_root="Doctor’s Handwritten Prescription BD dataset", epochs=2, batch_size=16, lr=1e-4, max_samples=800):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 55)
    print("  FAST FINE-TUNING: TrOCR Language Decoder on Medical Words ")
    print("=" * 55)
    print(f"Device: {device}")

    model_name = "microsoft/trocr-small-handwritten"
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name, use_safetensors=True).to(device)

    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    # FREEZE VISION ENCODER to speed up training 10x and prevent overfitting
    print("Freezing Vision Encoder (training Language Decoder for prescription terms)...")
    for param in model.encoder.parameters():
        param.requires_grad = False

    train_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in train_params):,} (Decoder)")

    train_csv = os.path.join(data_root, "Training", "training_labels.csv")
    train_dir = os.path.join(data_root, "Training", "training_words")
    val_csv = os.path.join(data_root, "Validation", "validation_labels.csv")
    val_dir = os.path.join(data_root, "Validation", "validation_words")

    train_set = PrescriptionDataset(train_csv, train_dir, processor, max_samples=max_samples)
    val_set = PrescriptionDataset(val_csv, val_dir, processor, max_samples=150)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01)
    output_dir = "trocr_prescription_finetuned"

    print(f"Training on {len(train_set)} samples ({len(train_loader)} batches per epoch)...")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for batch in pbar:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = train_loss / len(train_loader)
        print(f"\n-> Epoch [{epoch}/{epochs}] finished with Average Loss: {avg_loss:.4f}\n")

    print(f"Saving fine-tuned medical TrOCR to '{output_dir}'...")
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Fine-tuning complete! Saved to '{output_dir}'\n")


if __name__ == "__main__":
    train_trocr(epochs=2, batch_size=16, lr=1e-4, max_samples=800)
