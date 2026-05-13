# VGGNet-13 Replication on CIFAR-10 (PyTorch)

A full replication of a **VGG-style 13-layer CNN** for CIFAR-10 image classification, built from scratch in PyTorch as part of my paper replication work and university portfolio.

---

## Paper Summary

**Simonyan, K., & Zisserman, A. (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* (VGGNet)**

VGGNet demonstrated that network **depth** is the critical factor in achieving strong recognition performance, using uniformly stacked 3×3 convolution filters throughout. The paper showed that pushing depth to 16–19 weight layers substantially improves accuracy over shallower architectures. This work became a foundational blueprint for modern deep CNN design, establishing that small kernels stacked deep outperform fewer, larger filters.

---

## Implementation Details

| Component | Details |
|:---|:---|
| Framework | PyTorch + Torchvision |
| Dataset | CIFAR-10 (32×32, 10 classes) |
| Model | `VGGnet13Model` — custom VGG-13 style with BatchNorm |
| Batch size | 32 |
| Optimizer | Adam (lr = 0.001) |
| Loss | CrossEntropyLoss |
| Epochs | 10 |
| Device | Apple Silicon MPS / CPU fallback |
| Total parameters | **9,941,322** |

**Architecture — 5 convolutional blocks + classifier:**

| Stage | Layers |
|:---|:---|
| Block 1 | Conv(3→64) + BN + ReLU, Conv(64→64) + BN + ReLU, MaxPool |
| Block 2 | Conv(64→128) + BN + ReLU, Conv(128→128) + BN + ReLU, MaxPool |
| Block 3 | Conv(128→256) + BN + ReLU, Conv(256→256) + BN + ReLU, MaxPool |
| Block 4 | Conv(256→512) + BN + ReLU, Conv(512→512) + BN + ReLU, MaxPool |
| Block 5 | Conv(512→512) + BN + ReLU, Conv(512→512) + BN + ReLU, MaxPool |
| Classifier | Flatten → Linear(512→512) → ReLU → Linear(512→512) → ReLU → Linear(512→10) |

> **CIFAR-10 adaptation:** The original VGG was designed for ImageNet (224×224). Five MaxPool stages reduce 32×32 → 1×1 by the final block, so the classifier head takes a 512×1×1 feature map. The 4096-unit FC layers from the original paper were replaced with a compact 512→512→10 head.

---

## Key Equations / Models Used

### Convolution (3×3 kernel, stride 1, padding 1)

$$z^{(l)}_{n,o,i,j} = \sum_{c}\sum_{u}\sum_{v} W^{(l)}_{o,c,u,v} \, x^{(l-1)}_{n,c,\, i+u,\, j+v} + b^{(l)}_o$$

Output spatial size:

$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - K}{S} \right\rfloor + 1$$

### Batch Normalisation (per channel)

$$\mu_c = \frac{1}{m}\sum_{i=1}^{m} z_{i,c}, \qquad \sigma^2_c = \frac{1}{m}\sum_{i=1}^{m}(z_{i,c} - \mu_c)^2$$

$$\hat{z}_{i,c} = \frac{z_{i,c} - \mu_c}{\sqrt{\sigma^2_c + \varepsilon}}, \qquad y_{i,c} = \gamma_c \hat{z}_{i,c} + \beta_c$$

### Tensor Shapes Through the Network

```
Input  :  N × 3   × 32 × 32
Block 1:  N × 64  × 16 × 16
Block 2:  N × 128 ×  8 ×  8
Block 3:  N × 256 ×  4 ×  4
Block 4:  N × 512 ×  2 ×  2
Block 5:  N × 512 ×  1 ×  1  →  Flatten  →  N × 512  →  N × 10
```

### Cross-Entropy Loss

$$\mathcal{L} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{k=1}^{10} y_{n,k} \log p_{n,k}$$

### Softmax Output

$$p_{n,k} = \frac{e^{z_{n,k}}}{\sum_{j=1}^{10} e^{z_{n,j}}}$$

### Adam Optimiser Update

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

$$\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$

### Dense-Layer Parameter Count

$$|\theta_{\text{dense}}| = \underbrace{(512 \times 512 + 512)}_{\text{FC}_1} + \underbrace{(512 \times 512 + 512)}_{\text{FC}_2} + \underbrace{(10 \times 512 + 10)}_{\text{FC}_3} = 530{,}442$$

---

## Results Comparison

| Metric | This Implementation | Reference / Context |
|:---|:---|:---|
| Best test accuracy | **83.58%** (epoch 8) | ~92–93% with augmentation + 100+ epochs |
| Final test accuracy | **83.41%** (epoch 9) | — |
| Final train loss | **0.1847** | — |
| Final test loss | **0.5777** | Gap indicates mild overfitting |
| Epochs trained | 10 | Published results typically use 100–200 |
| Data augmentation | None | Standard: random crop + horizontal flip |

**Gap analysis:** The ~8–9% gap vs. published CIFAR-10 numbers is expected — only 10 epochs, no augmentation, no LR scheduling. The train/test loss gap (0.18 vs. 0.58) reflects overfitting that would be resolved with `Dropout(0.5)` in the classifier head and basic augmentation.

---

## Insights

**What worked well:**
- The VGG block pattern (two 3×3 convs + BN + MaxPool) converged cleanly within 10 epochs, reaching 83%+ — strong for a from-scratch run with no augmentation.
- BatchNorm (absent from the original VGG paper) is a critical addition: it stabilises training and lets Adam work at lr=0.001 without a warmup schedule.
- The 3×3 kernel philosophy holds: two stacked 3×3 convs share the receptive field of a single 5×5 conv but use fewer parameters and add an extra non-linearity.

**Key tradeoffs and lessons:**
- **Overfitting without regularisation:** 9.9M parameters trained on 50,000 images will overfit. Adding `Dropout(0.5)` to the classifier and random crop + flip augmentation would close most of the gap to ~92%+.
- **Architecture adaptation matters:** Replacing the original 4096-unit FC head with 512→512→10 is the right call — the original head was designed for 224×224 feature maps, not 1×1.
- **Adam vs. SGD + momentum:** The original VGG paper used SGD with momentum. Adam converges faster early but can generalise slightly worse at saturation; pragmatic choice for a 10-epoch run.
- **Depth without residuals:** VGG-13 sits at a good depth-vs-gradient-flow tradeoff. Going deeper without skip connections risks vanishing gradients — the exact problem ResNets were designed to solve.

---

## Repository Structure

```
.
├── README.md
├── VGG_Style_CNN_Comprehensive_Guide.md
└── VGG net(CNN MODEL PYTORCH REPLICATION)/
    ├── ReplicationVGGNET.ipynb
    ├── helper_functions.py
    ├── 1409.1556v6.pdf
    └── data/
```

---

## How to Run

```bash
# 1. Clone the repository
git clone <repo-url>

# 2. Install dependencies
pip install torch torchvision numpy matplotlib scikit-learn tqdm requests

# 3. Open the notebook
jupyter notebook "VGG net(CNN MODEL PYTORCH REPLICATION)/ReplicationVGGNET.ipynb"
```

The notebook will download CIFAR-10, build the architecture, train the model, and print epoch-wise loss and accuracy.

---

## Acknowledgments

- VGG original paper: Simonyan & Zisserman, 2015 — [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
- PyTorch and Torchvision ecosystems
- Helper utilities inspired by [Learn PyTorch](https://www.learnpytorch.io) educational materials
