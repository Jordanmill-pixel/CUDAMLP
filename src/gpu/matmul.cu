#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// Tiled matrix multiply with shared memory
// C = A * B  where A is (M x K), B is (K x N), C is (M x N)
// plus bias broadcast and optional activation

#define TILE_SIZE 16

__global__ void matmul_forward_kernel(
    const float* A, const float* B, const float* bias,
    float* C, int M, int N, int K
) {
    // Shared memory tiles
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    // Loop over tiles
    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        // Load A tile
        if (t * TILE_SIZE + tx < K && row < M)
            As[ty][tx] = A[row * K + t * TILE_SIZE + tx];
        else
            As[ty][tx] = 0.0f;
        
        // Load B tile
        if (t * TILE_SIZE + ty < K && col < N)
            Bs[ty][tx] = B[(t * TILE_SIZE + ty) * N + col];
        else
            Bs[ty][tx] = 0.0f;
        
        __syncthreads();
        
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; i++) {
            sum += As[ty][i] * Bs[i][tx];
        }
        __syncthreads();
    }
    
    // Write result + bias
    if (row < M && col < N) {
        C[row * N + col] = sum + (bias ? bias[col] : 0.0f);
    }
}

// Batched matrix multiply for training with batch dimension
__global__ void batched_matmul_kernel(
    const float* input, const float* weights, const float* bias,
    float* output, int batch, int in_dim, int out_dim
) {
    // Grid: (out_dim/TILE, batch * in_dim/TILE)
    int idx = blockIdx.x * TILE_SIZE + threadIdx.x;  // output neuron
    int b = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    
    if (idx >= out_dim) return;
    
    float sum = 0.0f;
    int row_start = b * in_dim;
    
    for (int k = ty; k < in_dim; k += TILE_SIZE) {
        sum += input[row_start + k] * weights[k * out_dim + idx];
    }
    
    // Parallel reduction in shared memory
    __shared__ float red[TILE_SIZE];
    red[ty] = sum;
    __syncthreads();
    
    #pragma unroll
    for (int s = TILE_SIZE/2; s > 0; s >>= 1) {
        if (ty < s) red[ty] += red[ty + s];
        __syncthreads();
    }
    
    if (ty == 0) {
        output[b * out_dim + idx] = red[0] + (bias ? bias[idx] : 0.0f);
    }
}

extern "C" {
void matmul_forward_gpu(const float* A, const float* B, const float* bias,
                        float* C, int M, int N, int K) {
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    matmul_forward_kernel<<<grid, block>>>(A, B, bias, C, M, N, K);
    cudaDeviceSynchronize();
}

void batched_matmul_gpu(const float* input, const float* weights,
                        const float* bias, float* output,
                        int batch, int in_dim, int out_dim) {
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((out_dim + TILE_SIZE - 1) / TILE_SIZE, batch);
    batched_matmul_kernel<<<grid, block>>>(input, weights, bias, output,
                                           batch, in_dim, out_dim);
    cudaDeviceSynchronize();
}
}
