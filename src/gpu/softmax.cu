#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>

// Cross-entropy loss + gradient computation on GPU
// Combines softmax + cross-entropy into one kernel for numerical stability

__global__ void cross_entropy_kernel(
    const float* pred, const float* target,
    float* grad, float* loss_out,
    int batch, int dim
) {
    extern __shared__ float shared[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    
    int offset = b * dim;
    const float* p = pred + offset;
    float* g = grad + offset;
    
    // Find max (numerical stability)
    float max_val = -1e20f;
    for (int i = tid; i < dim; i += blockDim.x) {
        max_val = fmaxf(max_val, p[i]);
    }
    shared[tid] = max_val;
    __syncthreads();
    
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        __syncthreads();
    }
    float m = shared[0];
    __syncthreads();
    
    // Compute softmax + log sum
    float sum_exp = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        g[i] = expf(p[i] - m);
        sum_exp += g[i];
    }
    shared[tid] = sum_exp;
    __syncthreads();
    
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    float total = shared[0];
    __syncthreads();
    
    // Normalize and compute gradient
    float loss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float soft = g[i] / total;
        g[i] = soft - target[offset + i];  // dL/dlogit = softmax - target
        loss += target[offset + i] * logf(fmaxf(soft, 1e-10f));
    }
    
    // Reduce loss
    shared[tid] = loss;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(loss_out, -shared[0]);
    }
}

extern "C" {
float cross_entropy_gpu(const float* pred, const float* target,
                        float* grad, int batch, int dim) {
    float *d_loss;
    float h_loss = 0.0f;
    cudaMalloc(&d_loss, sizeof(float));
    cudaMemcpy(d_loss, &h_loss, sizeof(float), cudaMemcpyHostToDevice);
    
    int threads = min(dim, 256);
    cross_entropy_kernel<<<batch, threads, threads*sizeof(float)>>>(
        pred, target, grad, d_loss, batch, dim);
    cudaDeviceSynchronize();
    
    cudaMemcpy(&h_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_loss);
    return h_loss / batch;
}
}

// SGD update on GPU
__global__ void sgd_update_kernel(float* param, const float* grad, int n, float lr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        param[idx] -= lr * grad[idx];
    }
}

// Adam update on GPU
__global__ void adam_update_kernel(float* param, const float* grad,
                                    float* m, float* v,
                                    int n, float lr, float b1, float b2,
                                    float eps, float step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = grad[idx];
        m[idx] = b1 * m[idx] + (1.0f - b1) * g;
        v[idx] = b2 * v[idx] + (1.0f - b2) * g * g;
        
        float m_hat = m[idx] / (1.0f - powf(b1, step));
        float v_hat = v[idx] / (1.0f - powf(b2, step));
        
        param[idx] -= lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

extern "C" {
void sgd_update_gpu(float* param, const float* grad, int n, float lr) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    sgd_update_kernel<<<blocks, threads>>>(param, grad, n, lr);
    cudaDeviceSynchronize();
}

void adam_update_gpu(float* param, const float* grad, float* m, float* v,
                     int n, float lr, float b1, float b2, float eps, int step) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    adam_update_kernel<<<blocks, threads>>>(param, grad, m, v, n, lr, b1, b2, eps, (float)step);
    cudaDeviceSynchronize();
}
}
