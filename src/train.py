"""Training loop with best-checkpoint selection, plus test-set evaluation."""

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data import build_loaders
from models import MLP, SimpleCNN, build_resnet18


def train_model(model, train_loader, val_loader, epochs, lr, device, model_name="model"):
    """Train with Adam + cross-entropy; restore the best checkpoint by validation accuracy."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for inputs, targets in tqdm(train_loader, desc=f"{model_name} epoch {epoch + 1}/{epochs}"):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = outputs.max(1)
            total += targets.size(0)
            correct += preds.eq(targets).sum().item()

        history["train_loss"].append(running_loss / len(train_loader))
        history["train_acc"].append(100.0 * correct / total)

        model.eval()
        running_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                running_loss += loss.item()
                _, preds = outputs.max(1)
                total += targets.size(0)
                correct += preds.eq(targets).sum().item()

        val_acc = 100.0 * correct / total
        history["val_loss"].append(running_loss / len(val_loader))
        history["val_acc"].append(val_acc)
        print(f"epoch {epoch + 1}: train acc={history['train_acc'][-1]:.2f}%, val acc={val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_val_acc


def evaluate(model, loader, classes, device):
    """Return (overall_accuracy, per_class_accuracy) on a dataloader."""
    model.eval()
    model.to(device)
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, preds = model(inputs).max(1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    overall_acc = 100.0 * (all_preds == all_targets).sum() / len(all_targets)

    class_accs = {}
    for i, cls in enumerate(classes):
        mask = all_targets == i
        if mask.sum() > 0:
            class_accs[cls] = 100.0 * (all_preds[mask] == all_targets[mask]).sum() / mask.sum()
    return overall_acc, class_accs


def main():
    parser = argparse.ArgumentParser(description="Train a scene classifier on the Intel dataset")
    parser.add_argument("--model", choices=["mlp", "cnn", "resnet18"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None,
                        help="default: 1e-4 for resnet18 (fine-tuning), 1e-3 otherwise")
    parser.add_argument("--data-dir", default="data/intel-image-classification")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, classes = build_loaders(args.data_dir, args.batch_size)

    builders = {"mlp": MLP, "cnn": SimpleCNN, "resnet18": build_resnet18}
    model = builders[args.model]().to(device)
    lr = args.lr if args.lr is not None else (1e-4 if args.model == "resnet18" else 1e-3)

    _, best_val_acc = train_model(model, train_loader, val_loader, args.epochs, lr, device, args.model)
    print(f"best val acc: {best_val_acc:.2f}%")

    test_acc, class_accs = evaluate(model, test_loader, classes, device)
    print(f"test acc: {test_acc:.2f}%")
    for cls, acc in class_accs.items():
        print(f"  {cls:10s}: {acc:.2f}%")

    torch.save(model.state_dict(), f"{args.model}_best.pth")
    print(f"saved {args.model}_best.pth")


if __name__ == "__main__":
    main()
