import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import PrescriptionDataset, collate_fn, ctc_decode, transform, train_transform
from model import CRNN


def evaluate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets, target_lengths, labels, _ in val_loader:
            images = images.to(device)
            targets = targets.to(device)
            batch_size = images.size(0)

            preds = model(images)  # (32, B, num_classes)
            input_lengths = torch.full((batch_size,), preds.size(0), dtype=torch.long, device=device)
            loss = criterion(preds, targets, input_lengths, target_lengths)
            val_loss += loss.item() * batch_size

            decoded = ctc_decode(preds)
            for pred_str, true_str in zip(decoded, labels):
                if pred_str.strip().lower() == true_str.strip().lower():
                    correct += 1
                total += 1

    return val_loss / total, (correct / total) * 100


def train(data_root="Doctor’s Handwritten Prescription BD dataset", epochs=25, batch_size=64, lr=3e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_csv = os.path.join(data_root, "Training", "training_labels.csv")
    train_dir = os.path.join(data_root, "Training", "training_words")
    val_csv = os.path.join(data_root, "Validation", "validation_labels.csv")
    val_dir = os.path.join(data_root, "Validation", "validation_words")

    train_set = PrescriptionDataset(train_csv, train_dir, transform=train_transform)
    val_set = PrescriptionDataset(val_csv, val_dir, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = CRNN().to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.2
    )

    best_acc = -1.0
    best_loss = float("inf")
    save_path = "best_crnn.pth"

    print(f"Starting CRNN training for {epochs} epochs (Aspect-Ratio Preserving + Augmentation)...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        total_samples = 0

        for images, targets, target_lengths, labels, _ in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            batch_size = images.size(0)

            optimizer.zero_grad()
            preds = model(images)  # (32, B, num_classes)
            input_lengths = torch.full((batch_size,), preds.size(0), dtype=torch.long, device=device)

            loss = criterion(preds, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item() * batch_size
            total_samples += batch_size

        train_loss /= total_samples
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Word Acc: {val_acc:.2f}%")

        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc = val_acc
            best_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"  -> Best model saved (Val Acc: {best_acc:.2f}%, Val Loss: {best_loss:.4f})")

    print(f"\nTraining finished! Best Validation Word Accuracy: {best_acc:.2f}% (Saved to {save_path})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
