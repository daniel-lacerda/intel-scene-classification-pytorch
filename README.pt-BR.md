# Classificação de Cenas Intel com PyTorch

[English](README.md) | Português (BR)

Classificação de cenas naturais em 6 classes atingindo **92,6% de acurácia no teste** com uma ResNet18 fine-tuned, contra 85,4% de uma CNN treinada do zero e 45,7% de um baseline MLP — uma comparação controlada do que convoluções e transfer learning entregam, cada um, em ~16 mil imagens do mundo real.

## Problema

Classificar fotos de paisagens em 6 categorias — `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`. Ao contrário de benchmarks limpos como o MNIST, são fotos naturais com ambiguidade real (glaciares ficam em montanhas; ruas são ladeadas por prédios), o que torna a tarefa um bom campo de prova para comparar arquiteturas, e não apenas maximizar um número de leaderboard.

## Dados

[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (Kaggle), fotos 150×150 redimensionadas para 128×128. Os dados **não são versionados** neste repositório. Para reproduzir:

1. Baixe o dataset do Kaggle (`puneet6060/intel-image-classification`).
2. Organize como `data/intel-image-classification/{train,val,test}/<classe>/*.jpg`: use `seg_test` como `test` e separe um pequeno holdout de validação do `seg_train` (a execução registrada treinou com 13.335 das 14.034 imagens do seg_train, reservando as 699 restantes para seleção de modelo, e usou o conjunto de teste oficial de 3.000 imagens).

## Método

Três modelos em ordem crescente de sofisticação, de modo que cada degrau isole uma ideia:

1. **Baseline MLP** — flatten + duas camadas lineares (256 unidades ocultas, dropout 0,5). Sem viés indutivo espacial, de propósito: mede até onde estatísticas de pixels sozinhas chegam.
2. **CNN do zero** — três blocos convolucionais (32 → 64 → 128 canais, kernels 3×3, max-pooling) com a mesma cabeça classificadora. Testa o valor de hierarquias de features espaciais aprendidas.
3. **Transfer learning com ResNet18** — backbone pré-treinado no ImageNet, camada final trocada para 6 classes, fine-tuning de ponta a ponta com learning rate 10× menor (1e-4).

Setup de treino, comum a todos os modelos:

- Adam + entropia cruzada, 8 épocas, batch size 64;
- augmentation leve só no treino: flips horizontais (natural para paisagens) e rotações de ±10°;
- normalização com estatísticas do ImageNet (exigida pelo backbone pré-treinado, inócua para os demais);
- **seleção de best checkpoint pela acurácia de validação** — o modelo reportado não é simplesmente a última época, o que importa porque a ResNet claramente sobreajusta na época 8 (98,43% treino vs 92,70% validação);
- verificação de sensibilidade ao learning rate para a CNN (0,0001 / 0,001 / 0,01).

## Resultados

| Modelo | Melhor acurácia (validação) | Acurácia (teste) |
|---|---|---|
| MLP (baseline) | 53,36% | 45,70% |
| CNN (do zero) | 86,84% | 85,40% |
| ResNet18 (transfer learning) | **94,28%** | **92,60%** |

As convoluções respondem pelo maior salto isolado (**+39,7 p.p.** sobre o MLP no teste); o transfer learning adiciona mais **+7,2 p.p.** e chega perto do pico com ~2 épocas de fine-tuning.

Acurácia por classe da ResNet18 no teste:

| Classe | Acurácia | | Classe | Acurácia |
|---|---|---|---|---|
| forest | 98,52% | | mountain | 92,19% |
| sea | 96,08% | | buildings | 89,93% |
| street | 95,81% | | glacier | 83,91% |

A classe mais fraca, **glacier**, é confundida sobretudo com **mountain** — uma fronteira semântica genuína, e não uma simples falha do modelo, já que muitas fotos legitimamente contêm as duas coisas. `buildings` e `street` trocam alguns erros pelo mesmo motivo (conteúdo urbano compartilhado).

Sensibilidade ao learning rate (CNN, 8 épocas, melhor acurácia de validação):

| Learning rate | Melhor acurácia (validação) | |
|---|---|---|
| 0,0001 | 82,69% | subtreinada — ainda melhorando na época 8 |
| 0,001 | **86,84%** | ótimo neste orçamento |
| 0,01 | 17,88% | divergiu — o nível do acaso para 6 classes é 16,7% |

## Como executar

O experimento completo está em [`notebooks/scene_classification.ipynb`](notebooks/scene_classification.ipynb) com todos os outputs de treino preservados (executado no Google Colab, GPU T4). O treino exige GPU para ser viável.

O mesmo experimento também está disponível como uma pequena biblioteca/CLI:

```bash
pip install -r requirements.txt
# dataset em data/intel-image-classification/{train,val,test}/ (ver Dados acima)
python src/train.py --model resnet18 --epochs 8 --data-dir data/intel-image-classification
python src/train.py --model cnn --lr 0.001
python src/train.py --model mlp
```

## Estrutura do repositório

```
├── notebooks/
│   └── scene_classification.ipynb   # experimento completo com outputs preservados
├── src/
│   ├── models.py    # MLP, SimpleCNN, build_resnet18
│   ├── data.py      # transforms, datasets, dataloaders
│   └── train.py     # loop de treino com best checkpoint + CLI
├── requirements.txt
└── LICENSE
```

## Agradecimentos

Desenvolvido como parte da pós-graduação em Ciência de Dados da UFMG (Universidade Federal de Minas Gerais).

## Licença

O código é distribuído sob a [Licença MIT](LICENSE). O dataset é o Intel Image Classification, distribuído via [Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) — crédito à Intel e aos mantenedores do dataset; consulte a página do dataset para os termos de uso.
