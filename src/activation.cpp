#include "activation.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <omp.h>

ActivationLayer::ActivationLayer(ActivationType t, const std::string& n)
    : Layer(n.empty() ? [t]() {
        switch(t) {
            case ActivationType::RELU: return "relu";
            case ActivationType::SIGMOID: return "sigmoid";
            case ActivationType::TANH: return "tanh";
            case ActivationType::LEAKY_RELU: return "leaky_relu";
            case ActivationType::SOFTMAX: return "softmax";
        }
        return "activation";
    }() : n), type(t) {}

Tensor ActivationLayer::forward(const Tensor& input, int mode) {
    Tensor output(input.rows, input.cols, input.batch);
    int n = input.total_size();
    
    input_cache = Tensor(input.rows, input.cols, input.batch);
    std::memcpy(input_cache.data, input.data, n * sizeof(float));
    
    switch(type) {
        case ActivationType::RELU:
            #ifdef USE_CUDA
            relu_gpu(input.data, output.data, n);
            #else
            relu_cpu(input.data, output.data, n);
            #endif
            break;
        case ActivationType::SIGMOID:
            #ifdef USE_CUDA
            sigmoid_gpu(input.data, output.data, n);
            #else
            sigmoid_cpu(input.data, output.data, n);
            #endif
            break;
        case ActivationType::SOFTMAX:
            #ifdef USE_CUDA
            softmax_gpu(input.data, output.data, 
                       input.batch > 0 ? input.batch : 1, input.cols);
            #else
            softmax_cpu(input.data, output.data,
                       input.batch > 0 ? input.batch : 1, input.cols);
            #endif
            break;
        default:
            relu_cpu(input.data, output.data, n);
    }
    
    return output;
}

Tensor ActivationLayer::backward(const Tensor& grad_output, float lr) {
    Tensor grad_input(grad_output.rows, grad_output.cols, grad_output.batch);
    int n = grad_output.total_size();
    
    switch(type) {
        case ActivationType::RELU:
            #ifdef USE_CUDA
            relu_grad_gpu(grad_output.data, input_cache.data, grad_input.data, n);
            #else
            relu_grad_cpu(grad_output.data, input_cache.data, grad_input.data, n);
            #endif
            break;
        case ActivationType::SIGMOID:
            #ifdef USE_CUDA
            sigmoid_grad_gpu(grad_output.data, input_cache.data, grad_input.data, n);
            #else
            sigmoid_grad_cpu(grad_output.data, input_cache.data, grad_input.data, n);
            #endif
            break;
        case ActivationType::SOFTMAX:
            // Gradient passes through (already combined with loss)
            std::memcpy(grad_input.data, grad_output.data, n * sizeof(float));
            break;
        default:
            relu_grad_cpu(grad_output.data, input_cache.data, grad_input.data, n);
    }
    
    return grad_input;
}

void ActivationLayer::print_info() const {
    const char* names[] = {"ReLU", "Sigmoid", "Tanh", "LeakyReLU", "Softmax"};
    printf("  Layer %s: %s\n", name.c_str(), names[(int)type]);
}

// CPU implementations
void ActivationLayer::relu_cpu(const float* input, float* output, int n) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        output[i] = input[i] > 0 ? input[i] : 0.0f;
    }
}

void ActivationLayer::relu_grad_cpu(const float* grad_out, const float* input,
                                     float* grad_in, int n) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        grad_in[i] = input[i] > 0 ? grad_out[i] : 0.0f;
    }
}

void ActivationLayer::sigmoid_cpu(const float* input, float* output, int n) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        output[i] = 1.0f / (1.0f + expf(-input[i]));
    }
}

void ActivationLayer::sigmoid_grad_cpu(const float* grad_out, const float* output,
                                        float* grad_in, int n) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        float s = output[i];
        grad_in[i] = grad_out[i] * s * (1.0f - s);
    }
}

void ActivationLayer::softmax_cpu(const float* input, float* output,
                                   int batch, int dim) {
    #pragma omp parallel for
    for (int b = 0; b < batch; b++) {
        int offset = b * dim;
        // Find max
        float max_val = *std::max_element(input + offset, input + offset + dim);
        
        // exp and sum
        float sum = 0.0f;
        for (int i = 0; i < dim; i++) {
            output[offset + i] = expf(input[offset + i] - max_val);
            sum += output[offset + i];
        }
        
        // Normalize
        for (int i = 0; i < dim; i++) {
            output[offset + i] /= sum;
        }
    }
}
