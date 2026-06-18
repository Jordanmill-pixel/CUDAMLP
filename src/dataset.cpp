#include "dataset.h"
#include <cstdio>
#include <cassert>
#include <algorithm>

// Read MNIST in big-endian format

static uint32_t read_be32(FILE* f) {
    uint8_t buf[4];
    fread(buf, 1, 4, f);
    return (buf[0] << 24) | (buf[1] << 16) | (buf[2] << 8) | buf[3];
}

bool MNISTLoader::load(const std::string& image_file, const std::string& label_file) {
    FILE* fi = fopen(image_file.c_str(), "rb");
    FILE* fl = fopen(label_file.c_str(), "rb");
    
    if (!fi || !fl) {
        printf("ERROR: Can't open MNIST files\n");
        if (fi) fclose(fi);
        if (fl) fclose(fl);
        return false;
    }
    
    uint32_t magic_img = read_be32(fi);
    uint32_t num_img = read_be32(fi);
    uint32_t h = read_be32(fi);
    uint32_t w = read_be32(fi);
    
    uint32_t magic_lbl = read_be32(fl);
    uint32_t num_lbl = read_be32(fl);
    
    if (magic_img != 2051 || magic_lbl != 2049) {
        printf("ERROR: Bad magic numbers: img=0x%x lbl=0x%x\n", magic_img, magic_lbl);
        fclose(fi); fclose(fl);
        return false;
    }
    
    num_images = num_img;
    rows = h;
    cols = w;
    
    int img_size = num_images * rows * cols;
    images_raw.resize(img_size);
    labels_raw.resize(num_images);
    
    fread(images_raw.data(), 1, img_size, fi);
    fread(labels_raw.data(), 1, num_images, fl);
    
    printf("Loaded MNIST: %d images, %dx%d\n", num_images, rows, cols);
    
    fclose(fi); fclose(fl);
    return true;
}

void MNISTLoader::get_batch(int start, int batch_size, Tensor& images, Tensor& labels) {
    if (images.rows != batch_size || images.cols != rows * cols) {
        images = Tensor(batch_size, rows * cols, 0);
    }
    if (labels.rows != batch_size || labels.cols != 10) {
        labels = Tensor(batch_size, 10, 0);
    }
    
    int end = std::min(start + batch_size, num_images);
    int actual = end - start;
    
    // Normalize pixel values to [0, 1]
    #pragma omp parallel for
    for (int i = start; i < end; i++) {
        for (int p = 0; p < rows * cols; p++) {
            images.data[(i - start) * rows * cols + p] = images_raw[i * rows * cols + p] / 255.0f;
        }
    }
    
    // Zero-out unused rows
    for (int i = actual; i < batch_size; i++) {
        memset(images.data + i * rows * cols, 0, rows * cols * sizeof(float));
    }
    
    // One-hot labels
    one_hot(labels_raw.data() + start, labels.data, actual, 10);
}

void MNISTLoader::one_hot(const uint8_t* labels, float* output, int n, int num_classes) {
    memset(output, 0, n * num_classes * sizeof(float));
    for (int i = 0; i < n; i++) {
        output[i * num_classes + labels[i]] = 1.0f;
    }
}
