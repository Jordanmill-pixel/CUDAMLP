#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <vector>
#include "tensor.h"

enum class OptimizerType {
    SGD, SGD_MOMENTUM, ADAM
};

class Optimizer {
public:
    OptimizerType type;
    float lr;
    float momentum;
    float beta1, beta2, eps;
    
    Optimizer(OptimizerType t = OptimizerType::SGD, float lr_ = 0.01f,
              float mom = 0.9f, float b1 = 0.9f, float b2 = 0.999f, float ep = 1e-8f)
        : type(t), lr(lr_), momentum(mom), beta1(b1), beta2(b2), eps(ep) {}
    
    void update(const std::vector<Tensor*>& params, 
                const std::vector<Tensor*>& grads, int step = 0);
    
    static void sgd_update(float* param, const float* grad, int n, float lr);
    static void momentum_update(float* param, const float* grad, float* vel,
                                int n, float lr, float mom);
    static void adam_update(float* param, const float* grad, float* m,
                            float* v, int n, float lr, float b1, float b2,
                            float eps, int step);
    
    #ifdef USE_CUDA
    static void sgd_update_gpu(float* param, const float* grad, int n, float lr);
    static void adam_update_gpu(float* param, const float* grad, float* m,
                                float* v, int n, float lr, float b1, float b2,
                                float eps, int step);
    #endif
};

#endif
