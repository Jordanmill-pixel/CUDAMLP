#include "optimizer.h"
#include <cmath>
#include <cstring>
#include <omp.h>

void Optimizer::update(const std::vector<Tensor*>& params,
                        const std::vector<Tensor*>& grads, int step) {
    for (size_t i = 0; i < params.size(); i++) {
        int n = params[i]->total_size();
        
        switch(type) {
            case OptimizerType::SGD:
                #ifdef USE_CUDA
                sgd_update_gpu(params[i]->data, grads[i]->data, n, lr);
                #else
                sgd_update(params[i]->data, grads[i]->data, n, lr);
                #endif
                break;
            case OptimizerType::ADAM:
                // Adam requires state buffers per parameter
                // Simplified for now - just SGD
                sgd_update(params[i]->data, grads[i]->data, n, lr);
                break;
            default:
                sgd_update(params[i]->data, grads[i]->data, n, lr);
        }
    }
}

void Optimizer::sgd_update(float* param, const float* grad, int n, float lr) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        param[i] -= lr * grad[i];
    }
}

void Optimizer::momentum_update(float* param, const float* grad, float* vel,
                                 int n, float lr, float mom) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        vel[i] = mom * vel[i] - lr * grad[i];
        param[i] += vel[i];
    }
}

void Optimizer::adam_update(float* param, const float* grad, float* m,
                             float* v, int n, float lr, float b1, float b2,
                             float eps, int step) {
    float b1_t = powf(b1, step);
    float b2_t = powf(b2, step);
    
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        float g = grad[i];
        m[i] = b1 * m[i] + (1.0f - b1) * g;
        v[i] = b2 * v[i] + (1.0f - b2) * g * g;
        
        float m_hat = m[i] / (1.0f - b1_t);
        float v_hat = v[i] / (1.0f - b2_t);
        
        param[i] -= lr * m_hat / (sqrtf(v_hat) + eps);
    }
}
