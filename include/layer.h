#ifndef LAYER_H
#define LAYER_H

#include "tensor.h"
#include <string>

// Abstract base class for all layers
class Layer {
public:
    std::string name;
    
    Layer(const std::string& n = "layer") : name(n) {}
    virtual ~Layer() {}
    
    // Forward: input -> output
    // Mode 0 = train, 1 = inference (affects dropout/batchnorm)
    virtual Tensor forward(const Tensor& input, int mode = 0) = 0;
    
    // Backward: gradient w.r.t output -> gradient w.r.t input
    virtual Tensor backward(const Tensor& grad_output, float lr) = 0;
    
    // Get parameters (for optimizer)
    virtual std::vector<Tensor*> parameters() { return {}; }
    
    virtual int input_size() const = 0;
    virtual int output_size() const = 0;
    
    virtual void print_info() const {
        printf("  Layer %s: %d -> %d\n", name.c_str(), input_size(), output_size());
    }
};

#endif
