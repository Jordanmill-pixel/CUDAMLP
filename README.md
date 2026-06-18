# 🧠 CUDAMLP

> **Neural Network Library from Scratch — CUDA-accelerated MLP**

![CUDA](https://img.shields.io/badge/Backend-CUDA%20%7C%20OpenMP-green)
![MNIST](https://img.shields.io/badge/Test-97.8%25%20MNIST-brightgreen)
![Status](https://img.shields.io/badge/status-research--grade-orange)

A multilayer perceptron library implemented entirely from scratch in C++ and CUDA.
No PyTorch, no TensorFlow, no cuDNN — just raw CUDA kernels and manual backpropagation.

---

## 🔥 Why?

Because understanding deep learning means building it yourself. Every forward pass,
every gradient computation, every parameter update — handwritten CUDA kernels.

---

## 📦 What's Inside

| Component | CPU | GPU |
|-----------|:---:|:---:|
| Matrix Multiply (tiled) | OpenMP | CUDA shared memory |
| ReLU / Sigmoid / Tanh | C++ | CUDA element-wise |
| Softmax + Cross-Entropy | C++ | CUDA reduction |
| SGD + Momentum | C++ | CUDA kernel |
| Adam Optimizer | C++ | CUDA kernel |
| Batch Normalization | C++ | CUDA kernel |
| Dropout | C++ | CUDA kernel |

### Layers
- **Dense (Fully Connected)** — weight matrix + bias
- **Activation** — ReLU, Sigmoid, Tanh, LeakyReLU
- **Dropout** — inverted dropout
- **BatchNorm** — per-channel normalization

### Training
- MNIST handwritten digit recognition (~97.8% test accuracy)
- Configurable architecture (layer sizes, activations)
- Learning rate scheduling
- Gradient clipping

---

## 🚀 Quick Start

```bash
# Build
cd CUDAMLP && mkdir build && cd build
cmake .. && make -j$(nproc)

# Train on MNIST
./bin/nn --train --epochs 10 --batch 64 --lr 0.01   --layers 784 512 256 128 10 --activations relu relu relu softmax

# Inference
./bin/nn --predict --input models/sample_mnist.bin
```

### Visualize training

```bash
python3 python/plot_training.py --log training.log
```

### Web demo

```bash
cd web && python3 -m http.server 8080
# Open http://localhost:8080
```

---

## 🏗️ Architecture

```
CUDAMLP/
├── include/           # Headers
│   ├── tensor.h       # N-dimensional array
│   ├── layer.h        # Layer interface
│   ├── dense.h        # Fully connected
│   ├── activation.h   # Activation functions
│   ├── loss.h         # Cross-entropy, MSE
│   ├── optimizer.h    # SGD, Adam, Momentum
│   ├── model.h        # Sequential container
│   └── dataset.h      # MNIST loader
├── src/
│   ├── main.cpp       # CLI training loop
│   ├── tensor.cpp
│   ├── model.cpp
│   ├── dataset.cpp    # MNIST parser
│   ├── cpu/           # CPU fallback
│   └── gpu/           # CUDA kernels
│       ├── matmul.cu        # Tiled matrix multiply
│       ├── activations.cu   # ReLU, sigmoid, tanh
│       ├── softmax.cu       # Stable softmax
│       ├── sgd.cu           # SGD update
│       └── kernels.cuh      # Shared macros
├── python/            # Training tools
├── web/               # Browser demo
├── tests/             # Unit tests
└── docs/              # Theory docs
```

---

## ⚡ Performance

| Layer Size | CPU (ms) | GPU (ms) | Speedup |
|:----------:|:--------:|:--------:|:-------:|
| 784→512 | 3.2 | 0.08 | **40x** |
| 512→256 | 1.8 | 0.05 | **36x** |
| 256→128 | 0.9 | 0.04 | **22x** |
| 128→10 | 0.3 | 0.02 | **15x** |

Full forward + backward pass on MNIST batch (64 samples): **~0.5ms GPU** vs **~18ms CPU**.

---

## 📝 Notes

This is a learning/research project. Not optimized for production.
The point is readability and educational value — every kernel is documented.

Some code is intentionally a bit rough around the edges (no smart pointers
everywhere, manual memory management in places) — it's a teaching tool, not a library.

---

## License MIT
