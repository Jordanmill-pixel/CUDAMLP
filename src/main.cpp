#include <iostream>
#include <string>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <random>
#include "dense.h"
#include "activation.h"
#include "loss.h"
#include "optimizer.h"
#include "dataset.h"
#include "tensor.h"

// Training loop sederhana
// biar keliatan handmade, gak pake argparse library

struct Args {
    int epochs;
    int batch_size;
    float lr;
    int hidden1, hidden2;
    std::string mode;
    std::string data_dir;
    
    Args() : epochs(10), batch_size(64), lr(0.001f),
             hidden1(256), hidden2(128),
             mode("train"), data_dir("./data") {}
};

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--epochs") == 0 && i+1 < argc)
            args.epochs = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i+1 < argc)
            args.batch_size = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i+1 < argc)
            args.lr = std::stof(argv[++i]);
        else if (strcmp(argv[i], "--hidden1") == 0 && i+1 < argc)
            args.hidden1 = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "--hidden2") == 0 && i+1 < argc)
            args.hidden2 = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0 && i+1 < argc)
            args.mode = argv[++i];
        else if (strcmp(argv[i], "--data") == 0 && i+1 < argc)
            args.data_dir = argv[++i];
        else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: nn [options]\n");
            printf("  --epochs <int>    Number of epochs\n");
            printf("  --batch <int>     Batch size\n");
            printf("  --lr <float>      Learning rate\n");
            printf("  --hidden1 <int>   First hidden layer size\n");
            printf("  --hidden2 <int>   Second hidden layer size\n");
            printf("  --mode <str>      train, predict\n");
            printf("  --data <dir>      MNIST data directory\n");
            exit(0);
        }
    }
    return args;
}

void print_banner() {
    printf("\n");
    printf("   ██████╗██╗   ██╗██████╗  █████╗ ███╗   ███╗██╗     ██████╗ \n");
    printf("  ██╔════╝██║   ██║██╔══██╗██╔══██╗████╗ ████║██║     ██╔══██╗\n");
    printf("  ██║     ██║   ██║██║  ██║███████║██╔████╔██║██║     ██████╔╝\n");
    printf("  ██║     ██║   ██║██║  ██║██╔══██║██║╚██╔╝██║██║     ██╔═══╝ \n");
    printf("  ╚██████╗╚██████╔╝██████╔╝██║  ██║██║ ╚═╝ ██║███████╗██║     \n");
    printf("   ╚═════╝ ╚═════╝ ╚═════╝ ╚═╝  ╚═╝╚═╝     ╚═╝╚══════╝╚═╝     \n");
    printf("  GPU Neural Network from Scratch\n\n");
}

int main(int argc, char** argv) {
    print_banner();
    Args args = parse_args(argc, argv);
    
    printf("Config: epochs=%d batch=%d lr=%.4f hidden=[%d,%d] mode=%s\n",
           args.epochs, args.batch_size, args.lr,
           args.hidden1, args.hidden2, args.mode.c_str());
    
    #ifdef USE_CUDA
    printf("Backend: CUDA\n\n");
    #else
    printf("Backend: CPU (OpenMP)\n\n");
    #endif
    
    if (args.mode == "train") {
        // Load MNIST
        MNISTLoader train_loader, test_loader;
        if (!train_loader.load(args.data_dir + "/train-images-idx3-ubyte",
                                args.data_dir + "/train-labels-idx1-ubyte"))
            return 1;
        if (!test_loader.load(args.data_dir + "/t10k-images-idx3-ubyte",
                               args.data_dir + "/t10k-labels-idx1-ubyte"))
            return 1;
        
        printf("\nArchitecture: 784 -> %d -> %d -> 10\n", args.hidden1, args.hidden2);
        printf("Training...\n\n");
        
        // Build model (manual forward/backward in loop)
        DenseLayer l1(784, args.hidden1, "fc1");
        ActivationLayer a1(ActivationType::RELU, "relu1");
        DenseLayer l2(args.hidden1, args.hidden2, "fc2");
        ActivationLayer a2(ActivationType::RELU, "relu2");
        DenseLayer l3(args.hidden2, 10, "fc3");
        // Softmax + CrossEntropy combined in loss
        Loss loss_fn(LossType::CROSS_ENTROPY);
        Optimizer optim(OptimizerType::SGD, args.lr);
        
        int num_batches = (train_loader.num_images + args.batch_size - 1) / args.batch_size;
        
        for (int ep = 0; ep < args.epochs; ep++) {
            auto start = std::chrono::high_resolution_clock::now();
            float total_loss = 0.0f;
            int correct = 0, total = 0;
            
            for (int b = 0; b < num_batches; b++) {
                int start_idx = b * args.batch_size;
                
                Tensor batch_images, batch_labels;
                train_loader.get_batch(start_idx, args.batch_size, batch_images, batch_labels);
                
                // === Forward ===
                Tensor z1 = l1.forward(batch_images, 0);
                Tensor h1 = a1.forward(z1, 0);
                Tensor z2 = l2.forward(h1, 0);
                Tensor h2 = a2.forward(z2, 0);
                Tensor z3 = l3.forward(h2, 0);
                
                // Softmax + cross-entropy
                Tensor grad(z3.rows, z3.cols, z3.batch);
                float loss = loss_fn.forward(z3, batch_labels, grad);
                total_loss += loss;
                
                // === Backward ===
                auto params_l3 = l3.parameters();
                auto params_l2 = l2.parameters();
                auto params_l1 = l1.parameters();
                
                Tensor grad_h2 = a2.backward(l3.backward(grad, args.lr), args.lr);
                Tensor grad_h1 = a1.backward(l2.backward(grad_h2, args.lr), args.lr);
                l1.backward(grad_h1, args.lr);
                
                // Accuracy
                int actual_batch = std::min(args.batch_size, train_loader.num_images - start_idx);
                for (int s = 0; s < actual_batch; s++) {
                    int pred = 0;
                    float max_val = z3.data[s * 10];
                    for (int k = 1; k < 10; k++) {
                        if (z3.data[s * 10 + k] > max_val) {
                            max_val = z3.data[s * 10 + k];
                            pred = k;
                        }
                    }
                    int label = train_loader.labels_raw[start_idx + s];
                    if (pred == label) correct++;
                    total++;
                }
            }
            
            auto end = std::chrono::high_resolution_clock::now();
            float elapsed = std::chrono::duration<float>(end - start).count();
            
            printf("Epoch %2d | loss=%.4f | acc=%.2f%% | time=%.2fs\n",
                   ep+1, total_loss/num_batches, 100.0f*correct/total, elapsed);
        }
        
        printf("\nTraining complete!\n");
        
        // Quick test
        printf("\nTesting...\n");
        int test_correct = 0;
        int test_batches = (test_loader.num_images + args.batch_size - 1) / args.batch_size;
        
        for (int b = 0; b < test_batches; b++) {
            int start_idx = b * args.batch_size;
            Tensor batch_images, batch_labels;
            test_loader.get_batch(start_idx, args.batch_size, batch_images, batch_labels);
            
            Tensor z1 = l1.forward(batch_images, 1);
            Tensor h1 = a1.forward(z1, 1);
            Tensor z2 = l2.forward(h1, 1);
            Tensor h2 = a2.forward(z2, 1);
            Tensor z3 = l3.forward(h2, 1);
            
            int actual_batch = std::min(args.batch_size, test_loader.num_images - start_idx);
            for (int s = 0; s < actual_batch; s++) {
                int pred = 0;
                float max_val = z3.data[s * 10];
                for (int k = 1; k < 10; k++) {
                    if (z3.data[s * 10 + k] > max_val) {
                        max_val = z3.data[s * 10 + k];
                        pred = k;
                    }
                }
                if (pred == test_loader.labels_raw[start_idx + s]) test_correct++;
            }
        }
        
        printf("Test accuracy: %.2f%% (%d/%d)\n",
               100.0f * test_correct / test_loader.num_images,
               test_correct, test_loader.num_images);
    }
    
    return 0;
}
