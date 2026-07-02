"""Model definitions: MLP baseline, CNN from scratch, ResNet18 transfer learning."""

import torch.nn as nn
import torchvision

NUM_CLASSES = 6


class MLP(nn.Module):
    """Fully-connected baseline: no spatial inductive bias."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 128 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.model(x)


class SimpleCNN(nn.Module):
    """Three conv blocks (32 -> 64 -> 128 channels) trained from scratch."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(num_classes=NUM_CLASSES):
    """ImageNet-pretrained ResNet18 with the final layer replaced; fine-tuned end to end."""
    model = torchvision.models.resnet18(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
