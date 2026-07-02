"""Transforms, datasets and dataloaders for the Intel Image Classification dataset."""

import os

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ImageNet channel statistics: required by the pretrained ResNet18,
# harmless for the from-scratch models.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size=128):
    """Return (train_transform, eval_transform)."""
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_transform, eval_transform


def build_loaders(data_dir, batch_size=64, num_workers=0):
    """Return (train_loader, val_loader, test_loader, classes) from train/ val/ test/ folders."""
    train_transform, eval_transform = build_transforms()
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transform)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=eval_transform)
    test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, train_dataset.classes
