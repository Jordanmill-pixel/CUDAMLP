#ifndef MODEL_H
#define MODEL_H

#include "layer.h"
#include "loss.h"
#include "optimizer.h"
#include <vector>
#include <memory>

class Model {
public:
    std::vector<std::unique_ptr<Layer>> layers;
    Loss loss_fn;
    Optimizer optim;
    
    // Training state
    float train_loss;
    float train_acc;
    int epoch;
    
    // Adam state buffers
    std::vector<Tensor*> param_grads;
    std::vector<Tensor*> adam_m, adam_v;
    
    Model() : loss_fn(LossType::CROSS_ENTROPY), 
              optim(OptimizerType::ADAM, 0.001f),
              train_loss(0), train_acc(0), epoch(0) {}
    
    void add_layer(std::unique_ptr<Layer> layer);
    Tensor forward(const Tensor& input, int mode = 0);
    float compute_loss(const Tensor& output, const Tensor& targets, Tensor& grad);
    void backward(float lr);
    
    float train_batch(const Tensor& input, const Tensor& targets);
    float evaluate(const Tensor& input, const Tensor& targets);
    
    void save_weights(const std::string& filename);
    void load_weights(const std::string& filename);
    
    void print_summary();
};

#endif
