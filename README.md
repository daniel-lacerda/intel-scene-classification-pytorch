# Intel Scene Classification with PyTorch

English | [Português (BR)](README.pt-BR.md)

Six-class natural scene classification reaching **92.6% test accuracy** with a fine-tuned ResNet18, versus 85.4% for a CNN trained from scratch and 45.7% for an MLP baseline — a controlled comparison of what convolutions and transfer learning each buy you on ~16k real-world images.

## Problem

Classify landscape photos into 6 categories — `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`. Unlike clean benchmarks such as MNIST, these are natural photos with real ambiguity (glaciers sit on mountains; streets are lined with buildings), which makes it a good testbed for comparing architectures rather than just maximizing a leaderboard number.

## Data

[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (Kaggle), 150×150 photos resized to 128×128. The data is **not versioned** in this repo. To reproduce:

1. Download the dataset from Kaggle (`puneet6060/intel-image-classification`).
2. Arrange it as `data/intel-image-classification/{train,val,test}/<class>/*.jpg`: use `seg_test` as `test`, and carve a small validation holdout out of `seg_train` (the recorded run trained on 13,335 of seg_train's 14,034 images, holding out the remaining 699 for model selection, and used the official 3,000-image test set).

## Method

Three models of increasing sophistication, so each step isolates one idea:

1. **MLP baseline** — flatten + two linear layers (256 hidden units, dropout 0.5). No spatial inductive bias, by design: it measures how far pixel statistics alone can go.
2. **CNN from scratch** — three conv blocks (32 → 64 → 128 channels, 3×3 kernels, max-pooling) with the same classifier head. Tests the value of learned spatial feature hierarchies.
3. **ResNet18 transfer learning** — ImageNet-pretrained backbone, final layer replaced for 6 classes, fine-tuned end to end with a 10× smaller learning rate (1e-4).

Training setup, common to all models:

- Adam + cross-entropy, 8 epochs, batch size 64;
- light augmentation on the training split only: horizontal flips (natural for landscapes) and ±10° rotations;
- ImageNet normalization statistics (required by the pretrained backbone, harmless for the others);
- **best-checkpoint selection by validation accuracy** — the reported model is not simply the last epoch, which matters because the ResNet clearly overfits by epoch 8 (98.43% train vs 92.70% val);
- learning-rate sensitivity check for the CNN (0.0001 / 0.001 / 0.01).

## Results

| Model | Best val accuracy | Test accuracy |
|---|---|---|
| MLP (baseline) | 53.36% | 45.70% |
| CNN (from scratch) | 86.84% | 85.40% |
| ResNet18 (transfer learning) | **94.28%** | **92.60%** |

Convolutions account for the single biggest jump (**+39.7 pp** over the MLP on the test set); transfer learning adds a further **+7.2 pp** and is near its peak after ~2 epochs of fine-tuning.

Per-class test accuracy of the ResNet18:

| Class | Accuracy | | Class | Accuracy |
|---|---|---|---|---|
| forest | 98.52% | | mountain | 92.19% |
| sea | 96.08% | | buildings | 89.93% |
| street | 95.81% | | glacier | 83.91% |

The weakest class, **glacier**, is confused mostly with **mountain** — a genuine semantic boundary rather than a plain model failure, since many photos legitimately contain both. `buildings` and `street` trade some errors for the same reason (shared urban content).

Learning-rate sensitivity (CNN, 8 epochs, best val accuracy):

| Learning rate | Best val accuracy | |
|---|---|---|
| 0.0001 | 82.69% | undertrained — still improving at epoch 8 |
| 0.001 | **86.84%** | optimal at this budget |
| 0.01 | 17.88% | diverged — chance level for 6 classes is 16.7% |

## How to run

The full experiment lives in [`notebooks/scene_classification.ipynb`](notebooks/scene_classification.ipynb) with all training outputs preserved (executed on Google Colab, T4 GPU). Training requires a GPU to be practical.

The same experiment is also available as a small library/CLI:

```bash
pip install -r requirements.txt
# dataset under data/intel-image-classification/{train,val,test}/ (see Data above)
python src/train.py --model resnet18 --epochs 8 --data-dir data/intel-image-classification
python src/train.py --model cnn --lr 0.001
python src/train.py --model mlp
```

## Repo structure

```
├── notebooks/
│   └── scene_classification.ipynb   # full experiment with preserved outputs
├── src/
│   ├── models.py    # MLP, SimpleCNN, build_resnet18
│   ├── data.py      # transforms, datasets, dataloaders
│   └── train.py     # training loop with best-checkpoint selection + CLI
├── requirements.txt
└── LICENSE
```

## Acknowledgements

Developed as part of the Data Science postgraduate program at UFMG (Federal University of Minas Gerais).

## License

Code is released under the [MIT License](LICENSE). The dataset is the Intel Image Classification dataset, distributed via [Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) — credit to Intel and the dataset maintainers; check the dataset page for its terms.
