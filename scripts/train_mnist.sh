#!/bin/bash
cd "$(dirname "$0")/.."
echo "Downloading MNIST..."
python3 python/download_mnist.py
echo "Training..."
mkdir -p build && cd build
cmake .. && make -j$(nproc)
./bin/nn --epochs 10 --batch 64 --lr 0.01 --hidden1 512 --hidden2 256
