#include "dense.h"
#include <algorithm>
#include <cstring>
#include <omp.h>

DenseLayer::DenseLayer(int in_size, int out_size, const std::string& n)
    : Layer(n.empty() ? "dense_" + std::to_string(in_size) + "_" + std::to_string(out_size) : n),
      weights(in_size, out_size), bias(1, out_size) {
    weights.randomize();
    bias.zero();
}

Tensor DenseLayer::forward(const Tensor& input, int mode) {
    int batch = input.batch > 0 ? input.batch : 1;
    Tensor output(batch, weights.cols, 0);
    
    #ifdef USE_CUDA
    forward_gpu(input.data, weights.data, bias.data, output.data,
                batch, weights.rows, weights.cols);
    #else
    forward_cpu(input.data, weights.data, bias.data, output.data,
                batch, weights.rows, weights.cols);
    #endif
    
    // Save input for backward
    // Deep copy karena input mungkin temporary
    input_cache = Tensor(weights.rows, batch, 0);
    std::memcpy(input_cache.data, input.data, batch * weights.rows * sizeof(float));
    input_cache.batch = 1;
    
    return output;
}

Tensor DenseLayer::backward(const Tensor& grad_output, float lr) {
    int batch = grad_output.batch > 0 ? grad_output.batch : 1;
    Tensor grad_input(input_cache.rows, batch, 0);
    Tensor grad_weights(weights.rows, weights.cols);
    Tensor grad_bias(1, weights.cols);
    
    #ifdef USE_CUDA
    backward_gpu(grad_output.data, input_cache.data, weights.data,
                 grad_input.data, grad_weights.data, grad_bias.data,
                 batch, weights.rows, weights.cols);
    #else
    backward_cpu(grad_output.data, input_cache.data, weights.data,
                 grad_input.data, grad_weights.data, grad_bias.data,
                 batch, weights.rows, weights.cols);
    #endif
    
    // Update weights
    // (optimizer handles this in full implementation)
    #pragma omp parallel for
    for (int i = 0; i < weights.total_size(); i++) {
        weights.data[i] -= lr * grad_weights.data[i];
    }
    #pragma omp parallel for
    for (int i = 0; i < bias.total_size(); i++) {
        bias.data[i] -= lr * grad_bias.data[i];
    }
    
    return grad_input;
}

// CPU implementations
void DenseLayer::forward_cpu(const float* input, const float* W, const float* b,
                              float* output, int batch, int in_dim, int out_dim) {
    #pragma omp parallel for collapse(2)
    for (int n = 0; n < batch; n++) {
        for (int j = 0; j < out_dim; j++) {
            float sum = 0.0f;
            for (int k = 0; k < in_dim; k++) {
                sum += input[n * in_dim + k] * W[k * out_dim + j];
            }
            output[n * out_dim + j] = sum + (b ? b[j] : 0.0f);
        }
    }
}

void DenseLayer::backward_cpu(const float* grad_out, const float* input,
                               const float* W, float* grad_in, float* grad_W,
                               float* grad_b, int batch, int in_dim, int out_dim) {
    // dW = (1/N) * input^T * grad_out
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < in_dim; i++) {
        for (int j = 0; j < out_dim; j++) {
            float sum = 0.0f;
            for (int n = 0; n < batch; n++) {
                sum += input[n * in_dim + i] * grad_out[n * out_dim + j];
            }
            grad_W[i * out_dim + j] = sum / batch;
        }
    }
    
    // db = (1/N) * sum(grad_out, axis=0)
    #pragma omp parallel for
    for (int j = 0; j < out_dim; j++) {
        float sum = 0.0f;
        for (int n = 0; n < batch; n++) {
            sum += grad_out[n * out_dim + j];
        }
        grad_b[j] = sum / batch;
    }
    
    // d_input = grad_out * W^T
    #pragma omp parallel for collapse(2)
    for (int n = 0; n < batch; n++) {
        for (int i = 0; i < in_dim; i++) {
            float sum = 0.0f;
            for (int j = 0; j < out_dim; j++) {
                sum += grad_out[n * out_dim + j] * W[i * out_dim + j];
            }
            grad_in[n * in_dim + i] = sum;
        }
    }
}
