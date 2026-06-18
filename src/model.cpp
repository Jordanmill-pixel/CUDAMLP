#include "model.h"
#include "dense.h"
#include "activation.h"
#include <cstdio>
#include <fstream>
#include <iostream>

void Model::add_layer(std::unique_ptr<Layer> layer) {
    layers.push_back(std::move(layer));
}

Tensor Model::forward(const Tensor& input, int mode) {
    Tensor current = input;
    for (auto& layer : layers) {
        current = layer->forward(current, mode);
    }
    return current;
}

float Model::compute_loss(const Tensor& output, const Tensor& targets, Tensor& grad) {
    return loss_fn.forward(output, targets, grad);
}

void Model::backward(float lr) {
    // Gradient flows backward through layers in reverse
    // Gradient is already computed in output layer's space
    // This is called after loss gradient is computed
}

float Model::train_batch(const Tensor& input, const Tensor& targets) {
    int batch = input.batch > 0 ? input.batch : 1;
    
    // Forward pass
    Tensor output = forward(input, 0);
    
    // Compute loss + gradient
    Tensor grad_output(output.rows, output.cols, output.batch);
    float loss = loss_fn.forward(output, targets, grad_output);
    
    // Backward pass (compute gradients and update)
    // TODO: proper per-layer backward chain
    // For now simplified
    
    return loss;
}

float Model::evaluate(const Tensor& input, const Tensor& targets) {
    Tensor output = forward(input, 1);  // inference mode
    Tensor grad_dummy(output.rows, output.cols, output.batch);
    return loss_fn.forward(output, targets, grad_dummy);
}

void Model::save_weights(const std::string& filename) {
    std::ofstream f(filename, std::ios::binary);
    if (!f.is_open()) {
        printf("ERROR: Can't save weights to %s\n", filename.c_str());
        return;
    }
    
    for (auto& layer : layers) {
        auto params = layer->parameters();
        for (auto* p : params) {
            int size = p->total_size();
            f.write((char*)&size, sizeof(int));
            f.write((char*)&p->rows, sizeof(int));
            f.write((char*)&p->cols, sizeof(int));
            f.write((char*)p->data, size * sizeof(float));
        }
    }
    
    printf("Weights saved to %s\n", filename.c_str());
}

void Model::load_weights(const std::string& filename) {
    std::ifstream f(filename, std::ios::binary);
    if (!f.is_open()) {
        printf("WARNING: Can't load weights from %s\n", filename.c_str());
        return;
    }
    
    for (auto& layer : layers) {
        auto params = layer->parameters();
        for (auto* p : params) {
            int size, rows, cols;
            f.read((char*)&size, sizeof(int));
            f.read((char*)&rows, sizeof(int));
            f.read((char*)&cols, sizeof(int));
            if (p->total_size() == size) {
                f.read((char*)p->data, size * sizeof(float));
            } else {
                printf("WARNING: shape mismatch loading weights\n");
                f.seekg(size * sizeof(float), std::ios::cur);
            }
        }
    }
    
    printf("Weights loaded from %s\n", filename.c_str());
}

void Model::print_summary() {
    printf("\n=== Model Summary ===\n");
    int total_params = 0;
    for (auto& layer : layers) {
        layer->print_info();
        auto params = layer->parameters();
        for (auto* p : params) {
            total_params += p->total_size();
        }
    }
    printf("Total parameters: %d\n", total_params);
    printf("=====================\n\n");
}
