#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>

__global__ void relu_kernel(const float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = input[idx] > 0 ? input[idx] : 0.0f;
    }
}

__global__ void relu_grad_kernel(const float* grad_out, const float* input,
                                 float* grad_in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        grad_in[idx] = input[idx] > 0 ? grad_out[idx] : 0.0f;
    }
}

__global__ void sigmoid_kernel(const float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = 1.0f / (1.0f + expf(-input[idx]));
    }
}

__global__ void sigmoid_grad_kernel(const float* grad_out, const float* output,
                                    float* grad_in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float s = output[idx];
        grad_in[idx] = grad_out[idx] * s * (1.0f - s);
    }
}

__global__ void tanh_kernel(const float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = tanhf(input[idx]);
    }
}

// Stable softmax: subtract max, then exp + normalize
__global__ void softmax_kernel(const float* input, float* output,
                               int batch, int dim) {
    extern __shared__ float shared[];
    
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int offset = b * dim;
    const float* x = input + offset;
    float* y = output + offset;
    
    // Find max
    float max_val = -1e20f;
    for (int i = tid; i < dim; i += blockDim.x) {
        max_val = fmaxf(max_val, x[i]);
    }
    shared[tid] = max_val;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        __syncthreads();
    }
    float global_max = shared[0];
    __syncthreads();
    
    // exp(x - max)
    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        y[i] = expf(x[i] - global_max);
        sum += y[i];
    }
    shared[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    float total_sum = shared[0];
    __syncthreads();
    
    // Normalize
    for (int i = tid; i < dim; i += blockDim.x) {
        y[i] /= total_sum;
    }
}

// Batched matmul backward: compute dW and dA^T = dY * W^T
__global__ void matmul_backward_weight_kernel(
    const float* grad_out, const float* input,
    float* grad_weights, int batch, int in_dim, int out_dim
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x; // input neuron
    int k = blockIdx.y;  // output neuron
    
    if (j >= in_dim || k >= out_dim) return;
    
    float sum = 0.0f;
    for (int b = 0; b < batch; b++) {
        sum += input[b * in_dim + j] * grad_out[b * out_dim + k];
    }
    grad_weights[j * out_dim + k] = sum / batch;
}

__global__ void matmul_backward_bias_kernel(
    const float* grad_out, float* grad_bias, int batch, int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;
    
    float sum = 0.0f;
    for (int b = 0; b < batch; b++) {
        sum += grad_out[b * dim + idx];
    }
    grad_bias[idx] = sum / batch;
}

extern "C" {
void relu_gpu(const float* input, float* output, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    relu_kernel<<<blocks, threads>>>(input, output, n);
    cudaDeviceSynchronize();
}

void relu_grad_gpu(const float* grad_out, const float* input,
                   float* grad_in, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    relu_grad_kernel<<<blocks, threads>>>(grad_out, input, grad_in, n);
    cudaDeviceSynchronize();
}

void sigmoid_gpu(const float* input, float* output, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    sigmoid_kernel<<<blocks, threads>>>(input, output, n);
    cudaDeviceSynchronize();
}

void sigmoid_grad_gpu(const float* grad_out, const float* output,
                      float* grad_in, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    sigmoid_grad_kernel<<<blocks, threads>>>(grad_out, output, grad_in, n);
    cudaDeviceSynchronize();
}

void softmax_gpu(const float* input, float* output, int batch, int dim) {
    int threads = std::min(dim, 256);
    softmax_kernel<<<batch, threads, threads * sizeof(float)>>>(input, output, batch, dim);
    cudaDeviceSynchronize();
}

void matmul_backward_gpu(const float* grad_out, const float* input,
                          float* grad_weights, float* grad_bias,
                          int batch, int in_dim, int out_dim) {
    // dW
    dim3 block(16, 16);
    dim3 grid((in_dim + 15) / 16, (out_dim + 15) / 16);
    matmul_backward_weight_kernel<<<grid, block>>>(grad_out, input, grad_weights,
                                                    batch, in_dim, out_dim);
    // db
    int threads = 256;
    int blocks = (out_dim + 255) / 256;
    matmul_backward_bias_kernel<<<blocks, threads>>>(grad_out, grad_bias, batch, out_dim);
    cudaDeviceSynchronize();
}
}
