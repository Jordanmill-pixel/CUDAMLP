#ifndef DENSE_H
#define DENSE_H

#include "layer.h"

class DenseLayer : public Layer {
public:
    Tensor weights;   // input_size x output_size
    Tensor bias;      // 1 x output_size
    Tensor input_cache;  // for backward pass
    
    DenseLayer(int in_size, int out_size, const std::string& n = "");
    ~DenseLayer() override {}
    
    Tensor forward(const Tensor& input, int mode = 0) override;
    Tensor backward(const Tensor& grad_output, float lr) override;
    
    std::vector<Tensor*> parameters() override { return {&weights, &bias}; }
    int input_size() const override { return weights.rows; }
    int output_size() const override { return weights.cols; }
    
    // CPU and GPU implementations
    static void forward_cpu(const float* input, const float* W, const float* b,
                            float* output, int batch, int in_dim, int out_dim);
    
    static void backward_cpu(const float* grad_out, const float* input,
                             const float* W, float* grad_in, float* grad_W,
                             float* grad_b, int batch, int in_dim, int out_dim);
    
    #ifdef USE_CUDA
    static void forward_gpu(const float* input, const float* W, const float* b,
                            float* output, int batch, int in_dim, int out_dim);
    static void backward_gpu(const float* grad_out, const float* input,
                             const float* W, float* grad_in, float* grad_W,
                             float* grad_b, int batch, int in_dim, int out_dim);
    #endif
};

#endif
