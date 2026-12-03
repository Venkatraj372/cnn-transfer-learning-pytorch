# Day 8 / 30 — CNNs and Transfer Learning (PyTorch)

Week 2 starts: deep learning with PyTorch. Having built a neural network by hand on Day 7, I now let PyTorch handle the gradients and focus on architecture.

1. **MLP vs CNN** on Fashion-MNIST (70,000 clothing images, 10 classes)
2. **What a CNN learns:** filters and feature maps
3. **Transfer learning:** reuse what a CNN learned on one task to learn a new one from very few labelled images, and measure honestly how much it helps

Part of my **30 Days of AI** series. Week 1 (fundamentals from scratch): [Day 1](https://github.com/Venkatraj372/linear-regression-from-scratch) · [Day 2](https://github.com/Venkatraj372/logistic-regression-from-scratch) · [Day 3](https://github.com/Venkatraj372/decision-tree-random-forest-from-scratch) · [Day 4](https://github.com/Venkatraj372/feature-engineering-sklearn-pipelines) · [Day 5](https://github.com/Venkatraj372/customer-segmentation-kmeans-pca) · [Day 6](https://github.com/Venkatraj372/insurance-fraud-detection) · [Day 7](https://github.com/Venkatraj372/neural-network-from-scratch)

## 1. MLP vs CNN: 37% fewer errors

Same data, same optimiser (Adam, lr 0.001), batch size 128, 10 epochs. 55,000 training images, 5,000 for validation, 10,000 for test.

| Model | Parameters | Val acc | **Test acc** | Error rate |
|---|---|---|---|---|
| MLP (2 hidden layers, Day 7's design) | 235,146 | 88.9% | 88.23% | 11.8% |
| **CNN (2 conv blocks)** | 421,834 | 92.8% | **92.57%** | **7.4%** |

![MLP vs CNN](plots/mlp_vs_cnn.png)

**The CNN's convolution layers have only 19,008 parameters.** 95% of its weights are in the dense layers at the end. A 3×3 filter is reused at every position in the image (weight sharing), so the CNN gets spatial understanding very cheaply. An MLP treats every pixel as unrelated to its neighbours, and a shirt shifted by two pixels looks like a different input.

Where the CNN helps most (test accuracy per class):

| Class | MLP | CNN | | Class | MLP | CNN |
|---|---|---|---|---|---|---|
| T-shirt/top | 82.4% | 88.3% | | Sandal | 96.4% | 98.7% |
| Trouser | 97.3% | 98.9% | | **Shirt** | 67.2% | **76.0%** |
| Pullover | 80.1% | 88.2% | | Sneaker | 96.8% | 98.2% |
| Dress | 91.0% | 93.8% | | Bag | 98.1% | 98.4% |
| Coat | 80.6% | 89.7% | | Ankle boot | 92.4% | 95.5% |

The biggest gains are on the look-alike tops: pullovers, coats, T-shirts and shirts. **Shirt** is still the hardest class (76%), and it's most often mistaken for T-shirt/top. At 28×28 grayscale, a collar and buttons are only a few pixels.

## 2. What the CNN learned

![Feature maps](plots/feature_maps.png)

For one ankle boot, each first-layer filter responds to a different simple pattern: the sole, the top edge, the shaft outline, texture inside the boot. The second layer combines these into larger, more specific shapes, and some of its filters stay almost silent because they look for patterns this boot doesn't have.

![First-layer filters](plots/conv1_filters.png)

The 32 learned 3×3 filters are tiny edge and stroke detectors in different orientations, the same kind of filters found at the start of much larger image models.

## 3. Transfer learning, measured honestly

**Setup:**
1. **Pretrain** the CNN on 5 classes: T-shirt/top, trouser, pullover, dress, coat (27,457 images; 94.1% validation accuracy).
2. **New task:** 5 different classes (sandal, shirt, sneaker, bag, ankle boot) with only **10, 50 or 200 labelled images per class**.
3. **Compare** three approaches, each averaged over 3 random seeds, tested on 5,000 held-out images:
   - **From scratch:** a fresh CNN
   - **Feature extraction:** keep the pretrained conv layers frozen and train only a new classifier head
   - **Fine-tuning:** start from the pretrained weights and train everything at a lower learning rate (3e-4)

| Labelled images per class | From scratch | Feature extraction (frozen) | Fine-tuning |
|---|---|---|---|
| 10 (50 total) | 87.9% ± 0.5 | 88.5% ± 0.6 | 88.5% ± 0.7 |
| 50 (250 total) | 92.9% ± 0.3 | **94.0% ± 0.2** | 93.6% ± 0.4 |
| 200 (1,000 total) | 95.3% ± 0.2 | 95.5% ± 0.7 | **95.8% ± 0.3** |
| *All 27,543 images, from scratch* | *97.6%* | | |

![Transfer learning](plots/transfer_learning.png)

**Transfer learning helped at every budget, but only by about 0.5–1 point.** That's smaller than the dramatic gains often quoted, and the reason matters:

- **The pretraining here is tiny:** 27k grayscale images of 5 clothing types. Production transfer learning starts from models like ResNet, pretrained on ImageNet (1.2M colour photos, 1,000 classes), which learn far richer, more general features.
- **The new task is easy:** shoes and bags look very different from each other, so even a CNN trained from scratch on 50 images gets 93%.
- **Transfer helps most when** pretraining data is large and diverse, the new task is related, and labelled data is scarce. Here only the third condition holds strongly.

Another way to read the table: **250 labelled images with frozen pretrained features reach 94.0%,** within 3.6 points of training from scratch on 27,543 images, which is 110× more labelled data.

(My cloud workspace can't download pretrained ImageNet weights, so this experiment uses a pretraining task I could train myself. The code pattern, freezing `features` and replacing the head, is exactly what you'd use with a torchvision ResNet.)

## What I learned

1. **Convolutions build in two good assumptions about images:** nearby pixels are related (local filters), and a pattern means the same thing anywhere (weight sharing). That's why 19k conv parameters beat a 235k-parameter MLP.
2. **Pooling** shrinks feature maps (28 → 14 → 7) and makes the network tolerant to small shifts.
3. **CNNs learn a hierarchy:** edges, then shapes, then object parts.
4. **Feature extraction vs fine-tuning:** freeze the backbone when data is very scarce; fine-tune at a low learning rate when you have a bit more.
5. **Measure transfer, don't assume it.** Its value depends on how much and how relevant the pretraining is. Running several seeds shows which differences are real.
6. **PyTorch's autograd does what my Day 7 `backward()` methods did by hand,** for any architecture.

## Architecture

```
input 1×28×28
 ├─ Conv 3×3, 32 filters → BatchNorm → ReLU → MaxPool 2×2    → 32×14×14   (320 + 64 params)
 ├─ Conv 3×3, 64 filters → BatchNorm → ReLU → MaxPool 2×2    → 64×7×7     (18,496 + 128 params)
 └─ Flatten (3,136) → Dropout 0.3 → Dense 128 → ReLU → Dense 10            (402,826 params)
```

Transfer learning in code:

```python
model = copy.deepcopy(pretrained)
model.head[-1] = nn.Linear(128, 5)               # new output layer for the new classes
for p in model.features.parameters():            # feature extraction: freeze the conv layers
    p.requires_grad = False
```

## Run it

```bash
pip install -r requirements.txt
python train.py   # about 25 minutes on a 2-core CPU, a few minutes with a GPU; downloads Fashion-MNIST (~30 MB)
pytest -q         # 6 tests: shapes, weight sharing, balanced sampling, frozen layers stay frozen, learns a visual rule
```

## Files

- `models.py`: `MLP`, `SmallCNN`, training and evaluation helpers, balanced few-shot sampling
- `train.py`: MLP vs CNN, per-class accuracy, filters and feature maps, transfer-learning experiment
- `test_models.py`: unit tests
- `CONCEPTS.md`: study notes and interview questions

Dataset: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research), 70,000 28×28 grayscale clothing images.
