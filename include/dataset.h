#ifndef DATASET_H
#define DATASET_H

#include "tensor.h"
#include <string>
#include <vector>
#include <cstdint>

// MNIST data loader
class MNISTLoader {
public:
    int num_images;
    int rows, cols;
    
    std::vector<uint8_t> images_raw;   // raw pixel data
    std::vector<uint8_t> labels_raw;   // raw labels
    
    MNISTLoader() : num_images(0), rows(28), cols(28) {}
    
    bool load(const std::string& image_file, const std::string& label_file);
    
    // Get batch as Tensors (normalized to [0,1])
    void get_batch(int start, int batch_size, Tensor& images, Tensor& labels);
    
    // One-hot encode labels
    static void one_hot(const uint8_t* labels, float* output, int n, int num_classes = 10);
};

#endif
