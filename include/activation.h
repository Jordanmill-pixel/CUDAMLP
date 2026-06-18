#ifndef ACTIVATION_H
#define ACTIVATION_H

#include "layer.h"
#include <cmath>

enum class ActivationType {
    RELU, SIGMOID, TANH, LEAKY_RELU, SOFTMAX
};

class ActivationLayer : public Layer {
public:
    ActivationType type;
    Tensor input_cache;  // for backward
    
    ActivationLayer(ActivationType t, const std::string& n = "");
    ~ActivationLayer() override {}
    
    Tensor forward(const Tensor& input, int mode = 0) override;
    Tensor backward(const Tensor& grad_output, float lr) override;
    
    int input_size() const override { return 0; }  // doesn't change dims
    int output_size() const override { return 0; }
    void print_info() const override;
    
    // Static functions for CPU and GPU
    static void relu_cpu(const float* input, float* output, int n);
    static void relu_grad_cpu(const float* grad_out, const float* input,
                              float* grad_in, int n);
    
    static void sigmoid_cpu(const float* input, float* output, int n);
    static void sigmoid_grad_cpu(const float* grad_out, const float* output,
                                 float* grad_in, int n);
    
    static void softmax_cpu(const float* input, float* output, int batch, int dim);
    
    #ifdef USE_CUDA
    static void relu_gpu(const float* input, float* output, int n);
    static void relu_grad_gpu(const float* grad_out, const float* input,
                              float* grad_in, int n);
    static void sigmoid_gpu(const float* input, float* output, int n);
    static void sigmoid_grad_gpu(const float* grad_out, const float* output,
                                 float* grad_in, int n);
    static void softmax_gpu(const float* input, float* output, int batch, int dim);
    #endif
};

#endif
