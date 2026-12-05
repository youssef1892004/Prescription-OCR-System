import os
import torch
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image, ImageOps
import torchvision.transforms as T

# All unique characters in Doctor's Handwritten Prescription BD dataset
CHARS = " -ABCDEFKLMNOPRSTVZabcdefghiklmnoprstuvxyz"
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}  # 0 is reserved for CTC blank
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1  # 43 classes (42 chars + 1 blank)

# Default image dimensions for CRNN
IMG_HEIGHT = 32
IMG_WIDTH = 128


class AspectRatioPadResize:
    """
    Resizes a word image to height=32 while preserving natural character aspect ratio,
    then pads with clean white background on the right up to width=128.
    Prevents short words (e.g. 'Ace') from being stretched 300% horizontally.
    """
    def __init__(self, target_h=IMG_HEIGHT, target_w=IMG_WIDTH):
        self.target_h = target_h
        self.target_w = target_w

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("L")
        w, h = img.size
        if h <= 0 or w <= 0:
            return Image.new("L", (self.target_w, self.target_h), color=255)

        scale = self.target_h / float(h)
        new_w = max(1, int(round(w * scale)))

        if new_w >= self.target_w:
            return img.resize((self.target_w, self.target_h), Image.Resampling.BILINEAR)

        resized = img.resize((new_w, self.target_h), Image.Resampling.BILINEAR)
        canvas = Image.new("L", (self.target_w, self.target_h), color=255)
        canvas.paste(resized, (0, 0))
        return canvas


transform = T.Compose([
    AspectRatioPadResize(IMG_HEIGHT, IMG_WIDTH),
    T.ToTensor(),
    T.Normalize(mean=[0.5], std=[0.5])
])

train_transform = T.Compose([
    T.Grayscale(),
    T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.25)], p=0.5),
    T.RandomAffine(degrees=3, translate=(0.03, 0.05), scale=(0.92, 1.06), fill=255),
    AspectRatioPadResize(IMG_HEIGHT, IMG_WIDTH),
    T.ToTensor(),
    T.Normalize(mean=[0.5], std=[0.5])
])


class PrescriptionDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=transform):
        self.df = pd.read_csv(csv_path).dropna(subset=["IMAGE", "MEDICINE_NAME"]).reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row['IMAGE']).strip()
        label = str(row['MEDICINE_NAME']).strip()
        generic = str(row['GENERIC_NAME']).strip()

        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        target = [CHAR2IDX[c] for c in label if c in CHAR2IDX]
        return image, torch.tensor(target, dtype=torch.long), label, generic


def collate_fn(batch):
    images, targets, labels, generics = zip(*batch)
    images = torch.stack(images, 0)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets = torch.cat(targets)
    return images, targets, target_lengths, labels, generics


def ctc_decode(predictions):
    """
    Greedy CTC decoder:
    Argmax -> collapse consecutive duplicates -> remove blank (0).
    """
    preds = torch.argmax(predictions, dim=2)  # (seq_len, batch_size)
    preds = preds.transpose(0, 1).cpu().numpy()  # (batch_size, seq_len)

    decoded_strings = []
    for pred in preds:
        chars = []
        prev = None
        for idx in pred:
            if idx != prev and idx != 0:
                chars.append(IDX2CHAR.get(idx, ''))
            prev = idx
        decoded_strings.append(''.join(chars))
    return decoded_strings
