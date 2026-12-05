import torch
import torch.nn as nn
from dataset import NUM_CLASSES


class CRNN(nn.Module):
    """
    CRNN (CNN + Bidirectional LSTM + CTC) for handwritten prescription text recognition.
    Input shape: (batch_size, 1, 32, 128)
    Output shape: (seq_len=32, batch_size, num_classes)
    """
    def __init__(self, num_classes=NUM_CLASSES, hidden_size=128):
        super().__init__()

        # CNN Feature Extractor
        self.cnn = nn.Sequential(
            # 32x128 -> 16x64
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # 16x64 -> 8x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # 8x32 -> 4x32
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            # 4x32 -> 1x32
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((4, 1), (4, 1))
        )

        # Sequence Modeling (BiLSTM)
        # Input to RNN: feature size 256, sequence length 32
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False
        )

        # Output projection
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        self.log_softmax = nn.LogSoftmax(dim=2)

    def forward(self, x):
        # x: (B, 1, H=32, W=128)
        features = self.cnn(x)  # (B, 256, 1, 32)
        features = features.squeeze(2)  # (B, 256, 32)
        features = features.permute(2, 0, 1)  # (seq_len=32, B, 256)

        recurrent, _ = self.rnn(features)  # (32, B, 256)
        output = self.fc(recurrent)  # (32, B, num_classes)
        return self.log_softmax(output)
