# VGGNet-13 Replication on CIFAR-10 (PyTorch)

A full replication of a **VGG-style 13-layer CNN** for CIFAR-10 image classification, built from scratch in PyTorch as part of my paper replication work and university portfolio.

This project demonstrates my strengths in:
- deep learning model design from research papers,
- end-to-end training pipeline implementation,
- performance tracking and model evaluation,
- practical GPU-accelerated experimentation (Apple Silicon MPS / CPU fallback).

---

## Project Objective

Replicate the core VGG design philosophy from the paper:

> Simonyan, K., & Zisserman, A. (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition.*

and adapt it to the **CIFAR-10** dataset (32x32 images, 10 classes) using a custom `VGGnet13Model`.

---

## Model Architecture (VGG-13 Style)

The implemented network follows a VGG-like pattern with **small 3x3 kernels**, stacked convolutional blocks, and progressive channel expansion.

| Stage | Layers |
|---|---|
| Block 1 | Conv(3->64) + BN + ReLU, Conv(64->64) + BN + ReLU, MaxPool |
| Block 2 | Conv(64->128) + BN + ReLU, Conv(128->128) + BN + ReLU, MaxPool |
| Block 3 | Conv(128->256) + BN + ReLU, Conv(256->256) + BN + ReLU, MaxPool |
| Block 4 | Conv(256->512) + BN + ReLU, Conv(512->512) + BN + ReLU, MaxPool |
| Block 5 | Conv(512->512) + BN + ReLU, Conv(512->512) + BN + ReLU, MaxPool |
| Classifier | Flatten -> Linear(512->512) -> ReLU -> Linear(512->512) -> ReLU -> Linear(512->10) |

- **Input:** `3x32x32`
- **Output classes:** `10`
- **Total trainable parameters:** **9,941,322**

---

## Mathematical Foundations (Forward Prop + Backprop)

### 1) Tensor Shapes Through the Network

```math
X_0 \in \mathbb{R}^{N \times 3 \times 32 \times 32}
```
```math
X_1 \in \mathbb{R}^{N \times 64 \times 16 \times 16}
```
```math
X_2 \in \mathbb{R}^{N \times 128 \times 8 \times 8}
```
```math
X_3 \in \mathbb{R}^{N \times 256 \times 4 \times 4}
```
```math
X_4 \in \mathbb{R}^{N \times 512 \times 2 \times 2}
```
```math
X_5 \in \mathbb{R}^{N \times 512 \times 1 \times 1}
```
```math
F \in \mathbb{R}^{N \times 512}, \qquad Z \in \mathbb{R}^{N \times 10}
```

---

### 2) Forward Propagation Formulas

**Convolution** ( $k=3$, stride $S=1$, padding $P=1$ ):

```math
z^{(l)}_{n,o,i,j}
=
\sum_{c=1}^{C_{\text{in}}}
\sum_{u=1}^{k}
\sum_{v=1}^{k}
W^{(l)}_{o,c,u,v}\,x^{(l-1)}_{n,c,i+u,j+v}
+ b^{(l)}_o
```

Output spatial size:

```math
H_{\text{out}}=\left\lfloor\frac{H_{\text{in}}+2P-K}{S}\right\rfloor+1,
\quad
W_{\text{out}}=\left\lfloor\frac{W_{\text{in}}+2P-K}{S}\right\rfloor+1
```

**BatchNorm** (per channel):

```math
\mu_c=\frac{1}{m}\sum_{i=1}^{m}z_{i,c},
\qquad
\sigma_c^2=\frac{1}{m}\sum_{i=1}^{m}(z_{i,c}-\mu_c)^2
```

```math
\hat{z}_{i,c}=\frac{z_{i,c}-\mu_c}{\sqrt{\sigma_c^2+\epsilon}},
\qquad
y_{i,c}=\gamma_c\hat{z}_{i,c}+\beta_c
```

**ReLU:**

```math
\mathrm{ReLU}(x)=\max(0,x)
```

**MaxPool** ( $2\times2$, stride 2 ):

```math
y_{n,c,i,j}
=
\max_{(u,v)\in\Omega_{i,j}}x_{n,c,u,v}
```

**Dense layers:**

```math
a^{(1)}_n=W_1f_n+b_1,\qquad
h^{(1)}_n=\mathrm{ReLU}(a^{(1)}_n)
```

```math
a^{(2)}_n=W_2h^{(1)}_n+b_2,\qquad
h^{(2)}_n=\mathrm{ReLU}(a^{(2)}_n)
```

```math
z_n=W_3h^{(2)}_n+b_3
```

where $W_1,W_2\in\mathbb{R}^{512\times512}$, $b_1,b_2\in\mathbb{R}^{512}$, $W_3\in\mathbb{R}^{10\times512}$, $b_3\in\mathbb{R}^{10}$.

**Softmax:**

```math
p_{n,k}
=
\frac{e^{z_{n,k}}}{\sum_{j=1}^{10}e^{z_{n,j}}}
```

---

### 3) Loss Function

Cross-entropy over mini-batch:

```math
\mathcal{L}
=
-\frac{1}{N}\sum_{n=1}^{N}\sum_{k=1}^{10}y_{n,k}\log p_{n,k}
```

---

### 4) Backpropagation Formulas

**Output gradient (softmax + CE):**

```math
\delta^{(3)}_n
=
\frac{\partial\mathcal{L}}{\partial z_n}
=
p_n-y_n
```

**Gradients for output layer:**

```math
\frac{\partial\mathcal{L}}{\partial W_3}
=
\frac{1}{N}\sum_{n=1}^{N}\delta^{(3)}_n(h^{(2)}_n)^\top,
\qquad
\frac{\partial\mathcal{L}}{\partial b_3}
=
\frac{1}{N}\sum_{n=1}^{N}\delta^{(3)}_n
```

**Backprop through dense layer 2:**

```math
\delta^{(2)}_n
=
\left(W_3^\top\delta^{(3)}_n\right)\odot\mathbf{1}\!\left[a^{(2)}_n>0\right]
```

```math
\frac{\partial\mathcal{L}}{\partial W_2}
=
\frac{1}{N}\sum_{n=1}^{N}\delta^{(2)}_n(h^{(1)}_n)^\top,
\qquad
\frac{\partial\mathcal{L}}{\partial b_2}
=
\frac{1}{N}\sum_{n=1}^{N}\delta^{(2)}_n
```

**Backprop through dense layer 1:**

```math
\delta^{(1)}_n
=
\left(W_2^\top\delta^{(1)}_n\right)\odot\mathbf{1}\!\left[a^{(1)}_n>0\right]
```

```math
\frac{\partial\mathcal{L}}{\partial W_1}
=
\frac{1}{N}\sum_{n=1}^{N}\delta^{(1)}_n f_n^\top,
\qquad
\frac{\partial\mathcal{L}}{\partial b_1}
=
\frac{1}{N}\sum_{n=1}^{N}\delta^{(1)}_n
```

**Conv stack (conceptual):**

```math
\frac{\partial\mathcal{L}}{\partial W}=\sum_n x_n * \delta_n,
\qquad
\frac{\partial\mathcal{L}}{\partial b}=\sum_n\delta_n,
\qquad
\frac{\partial\mathcal{L}}{\partial x}=\delta * \mathrm{rot180}(W)
```

---

### 5) Dense-Layer Parameter Formula

```math
\#\theta_{\text{dense}}
=
(512\cdot512+512)
+(512\cdot512+512)
+(10\cdot512+10)
```

```math
=262{,}656+262{,}656+5{,}130=530{,}442
```

---

### 6) Adam Update Formula

```math
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
```

```math
\hat{m}_t=\frac{m_t}{1-\beta_1^t},
\qquad
\hat{v}_t=\frac{v_t}{1-\beta_2^t}
```

```math
\theta_t=\theta_{t-1}-\alpha\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
```

---

## Training Configuration

| Component | Value |
|---|---|
| Dataset | CIFAR-10 |
| Framework | PyTorch + Torchvision |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Epochs | 10 |
| Device | `mps` if available, otherwise CPU |

---

## Results

From the logged training run in the notebook:

- **Best test accuracy:** **83.58%** (epoch 8)
- **Final test accuracy:** **83.41%** (epoch 9)
- **Final train loss:** **0.1847**
- **Final test loss:** **0.5777**

This shows the model learns stable, high-quality representations on CIFAR-10 with strong performance for a clean from-scratch implementation.

---

## Repository Structure

```text
.
|-- README.md
|-- VGG_Style_CNN_Comprehensive_Guide.md
`-- VGG net(CNN MODEL PYTORCH REPLICATION)/
    |-- ReplicationVGGNET.ipynb
    |-- helper_functions.py
    |-- 1409.1556v6.pdf
    `-- data/
```

---

## How to Run

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install torch torchvision numpy matplotlib scikit-learn tqdm requests
   ```
3. Open and run:
   - `VGG net(CNN MODEL PYTORCH REPLICATION)/ReplicationVGGNET.ipynb`

The notebook will:
- download/load CIFAR-10,
- build the VGG-13 style architecture,
- train and evaluate the model,
- print epoch-wise loss and accuracy.

---

## Why This Project Matters

This replication highlights practical ML engineering skills beyond theory:
- translating a research architecture into working code,
- making architecture adaptations for smaller datasets,
- handling data pipelines and training loops correctly,
- interpreting training behavior and evaluation metrics.

---

## Acknowledgments

- VGG original paper by Simonyan & Zisserman.
- PyTorch and Torchvision ecosystems.
- Helper utilities inspired by the Learn PyTorch educational materials.
