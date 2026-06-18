#ifndef TENSOR_H
#define TENSOR_H

#include <vector>
#include <string>
#include <cstring>
#include <cmath>

// Minimal tensor class — basically a 2D matrix with batch support
// Dibikin manual, no eigen/armadillo dependency

class Tensor {
public:
    int rows, cols;
    int batch;        // 0 means single matrix
    float* data;      // raw pointer (for CUDA interop)
    bool owns_data;
    
    Tensor() : rows(0), cols(0), batch(0), data(nullptr), owns_data(false) {}
    
    Tensor(int r, int c, int b = 0)
        : rows(r), cols(c), batch(b), owns_data(true) {
        int size = (b > 0 ? b : 1) * r * c;
        data = (float*)aligned_alloc(32, size * sizeof(float));
        if (!data) throw std::bad_alloc();
        memset(data, 0, size * sizeof(float));
    }
    
    // Wrap existing memory (for CUDA interop)
    Tensor(float* d, int r, int c, int b = 0)
        : rows(r), cols(c), batch(b), data(d), owns_data(false) {}
    
    ~Tensor() {
        if (owns_data && data) {
            free(data);
            data = nullptr;
        }
    }
    
    // Copy constructor
    Tensor(const Tensor& other) : rows(other.rows), cols(other.cols), 
        batch(other.batch), owns_data(true) {
        int size = total_size();
        data = (float*)aligned_alloc(32, size * sizeof(float));
        memcpy(data, other.data, size * sizeof(float));
    }
    
    // Move constructor
    Tensor(Tensor&& other) noexcept
        : rows(other.rows), cols(other.cols), batch(other.batch),
          data(other.data), owns_data(other.owns_data) {
        other.data = nullptr;
        other.owns_data = false;
    }
    
    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            if (owns_data && data) free(data);
            rows = other.rows; cols = other.cols;
            batch = other.batch; data = other.data;
            owns_data = other.owns_data;
            other.data = nullptr; other.owns_data = false;
        }
        return *this;
    }
    
    // Disable copy assignment
    Tensor& operator=(const Tensor&) = delete;
    
    int total_size() const {
        return (batch > 0 ? batch : 1) * rows * cols;
    }
    
    float& at(int r, int c, int b = 0) {
        int offset = (b * rows + r) * cols + c;
        return data[offset];
    }
    
    const float& at(int r, int c, int b = 0) const {
        int offset = (b * rows + r) * cols + c;
        return data[offset];
    }
    
    void randomize(float scale = 0.01f) {
        // Xavier-ish init
        float limit = sqrtf(6.0f / (rows + cols));
        for (int i = 0; i < total_size(); i++) {
            data[i] = ((float)rand() / RAND_MAX * 2.0f - 1.0f) * limit;
        }
    }
    
    void zero() {
        memset(data, 0, total_size() * sizeof(float));
    }
    
    void print_shape() const {
        printf("Tensor(%d, %d", rows, cols);
        if (batch > 0) printf(", batch=%d", batch);
        printf(")\n");
    }
};

#endif
