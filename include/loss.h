#ifndef LOSS_H
#define LOSS_H

#include "tensor.h"
#include <cmath>

enum class LossType {
    CROSS_ENTROPY, MSE
};

class Loss {
public:
    LossType type;
    
    Loss(LossType t = LossType::CROSS_ENTROPY) : type(t) {}
    
    // Returns: loss value + gradient w.r.t input
    float forward(const Tensor& predictions, const Tensor& targets, Tensor& grad_out);
    
    static float cross_entropy_cpu(const float* pred, const float* target,
                                   float* grad, int batch, int dim);
    
    static float mse_cpu(const float* pred, const float* target,
                         float* grad, int batch, int dim);
    
    #ifdef USE_CUDA
    static float cross_entropy_gpu(const float* pred, const float* target,
                                   float* grad, int batch, int dim);
    #endif
};

#endif
