# CUDAMLP Architecture

## Overview

Hand-written neural network library in C++17 with CUDA GPU acceleration.

## Components

### Tensor
Multi-dimensional array (1D/2D/batched). Uses aligned memory allocation for 
SIMD. Can wrap raw pointers for CUDA device memory interop.

### Layers
- **Dense**: Weight matrix + bias. Forward = matmul(input, W) + b
- **Activation**: Element-wise nonlinearity
- (Future) Conv2D, MaxPool, Dropout, BatchNorm

### GPU Kernels (src/gpu/)

| Kernel | Description | Optimization |
|--------|-------------|--------------|
| matmul.cu | Tiled matrix multiply | Shared memory, coalesced |
| activations.cu | ReLU, Sigmoid, Tanh | Element-wise 1D grid |
| softmax.cu | Stable softmax | Tree reduction in shared |
| sgd.cu | Parameter update | Element-wise |

## Training Loop

```
for each epoch:
    for each batch:
        z1 = dense1(input)
        h1 = relu(z1)
        z2 = dense2(h1)
        h2 = relu(z2)
        z3 = dense3(h2)
        loss = cross_entropy(z3, target)
        grad = cross_entropy_grad(z3, target)
        grad = dense3_backward(grad)
        grad = relu_grad(grad, z2)
        grad = dense2_backward(grad)
        grad = relu_grad(grad, z1)
        dense1_backward(grad)
        update_weights(lr)
```

## Why from scratch?

Because understanding means building. Every gradient derivation is 
implemented manually. No black boxes.
