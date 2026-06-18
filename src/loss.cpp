#include "loss.h"
#include <cmath>
#include <algorithm>
#include <cfloat>
#include <omp.h>

float Loss::forward(const Tensor& predictions, const Tensor& targets, Tensor& grad_out) {
    int batch = predictions.batch > 0 ? predictions.batch : 1;
    int dim = predictions.cols;
    
    // Ensure gradient tensor has the right shape
    if (grad_out.rows != predictions.rows || grad_out.cols != predictions.cols) {
        grad_out = Tensor(predictions.rows, predictions.cols, predictions.batch);
    }
    
    switch(type) {
        case LossType::CROSS_ENTROPY:
            #ifdef USE_CUDA
            return cross_entropy_gpu(predictions.data, targets.data, grad_out.data, batch, dim);
            #else
            return cross_entropy_cpu(predictions.data, targets.data, grad_out.data, batch, dim);
            #endif
        case LossType::MSE:
            return mse_cpu(predictions.data, targets.data, grad_out.data, batch, dim);
    }
    return 0.0f;
}

float Loss::cross_entropy_cpu(const float* pred, const float* target,
                               float* grad, int batch, int dim) {
    float total_loss = 0.0f;
    
    #pragma omp parallel for reduction(+:total_loss)
    for (int b = 0; b < batch; b++) {
        int offset = b * dim;
        
        // Find max for numerical stability
        float max_val = -FLT_MAX;
        for (int i = 0; i < dim; i++) {
            max_val = std::max(max_val, pred[offset + i]);
        }
        
        // Softmax: exp(x - max) / sum(exp(x - max))
        float sum_exp = 0.0f;
        for (int i = 0; i < dim; i++) {
            grad[offset + i] = expf(pred[offset + i] - max_val);
            sum_exp += grad[offset + i];
        }
        
        // Normalize and compute loss & gradient
        for (int i = 0; i < dim; i++) {
            float soft = grad[offset + i] / sum_exp;
            // dL/dx = softmax - target
            grad[offset + i] = soft - target[offset + i];
            
            // Cross-entropy loss contribution
            if (target[offset + i] > 0.5f) {
                total_loss -= logf(std::max(soft, FLT_MIN));
            }
        }
    }
    
    return total_loss / batch;
}

float Loss::mse_cpu(const float* pred, const float* target,
                     float* grad, int batch, int dim) {
    float total_loss = 0.0f;
    int n = batch * dim;
    
    #pragma omp parallel for reduction(+:total_loss)
    for (int i = 0; i < n; i++) {
        float diff = pred[i] - target[i];
        grad[i] = 2.0f * diff / n;
        total_loss += diff * diff;
    }
    
    return total_loss / n;
}
