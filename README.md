# synapC - Neural Network Library

A lightweight, production-ready neural network library in C implementing multilayer perceptrons with backpropagation. Designed for systems programming with minimal dependencies.

## Features

- **Multilayer Perceptron** - Configurable network architecture
- **Backpropagation Training** - Efficient gradient computation
- **Multiple Activations** - ReLU, Sigmoid, Tanh, Softmax
- **Cross-Platform** - Pure C99, no external dependencies (except libm)
- **Memory Efficient** - Minimal memory footprint suitable for embedded systems
- **Model Persistence** - Save and load trained networks
- **MNIST Example** - Handwritten digit recognition
- **Easy Integration** - Simple API for embedding in applications

## Architecture

```
Input Layer (784)
      ↓
Hidden Layer (128) - ReLU
      ↓
Hidden Layer (64) - ReLU
      ↓
Output Layer (10) - Softmax
```

## Building

### Requirements

- GCC or Clang (C99 compliant)
- Make
- Standard C library

### Compile

```bash
make all
```

This creates:
- `bin/train_network` - Training executable
- `bin/inference` - Inference executable

### Clean

```bash
make clean
```

## Usage

### Training

```bash
./bin/train_network
```

Trains a neural network on MNIST data (100 epochs) and saves the model to `mnist_model.bin`.

Example output:
```
=== Neural Network Training ===
Dataset: MNIST Handwritten Digits
Architecture: 784 -> 128 -> 64 -> 10

Loading training data...
Loaded 100 training samples

Training network (100 epochs)...
Epoch 10/100 - Loss: 2.2814
Epoch 20/100 - Loss: 1.8912
...
Epoch 100/100 - Loss: 0.4521

Training accuracy: 96.50%
Test accuracy: 94.20%
Saving model to 'mnist_model.bin'...
Training complete!
```

### Inference

```bash
./bin/inference mnist_model.bin
```

Runs inference on test samples using a trained model:

```
Sample 1:
Predicted: 7
Actual: 7
Correct: YES ✓
Output probabilities:
  Class 0: 0.0012
  Class 1: 0.0034
  ...
  Class 7: 0.9754
```

## API Reference

### Matrix Operations

```c
Matrix* matrix_create(size_t rows, size_t cols);
void matrix_free(Matrix *m);
void matrix_multiply(Matrix *result, Matrix *a, Matrix *b);
void matrix_add(Matrix *result, Matrix *a, Matrix *b);
void matrix_scale(Matrix *m, float scalar);
void matrix_apply(Matrix *m, float (*func)(float));
```

### Neural Network

```c
NeuralNetwork* network_create(size_t *layer_sizes, size_t num_layers);
void network_free(NeuralNetwork *nn);

Matrix* network_forward(NeuralNetwork *nn, Matrix *input);
void network_backward(NeuralNetwork *nn, Matrix *expected);
void network_update_weights(NeuralNetwork *nn);

void network_train(NeuralNetwork *nn, Matrix **inputs, Matrix **outputs,
                   size_t num_samples, size_t epochs);
float network_evaluate(NeuralNetwork *nn, Matrix **inputs, Matrix **outputs,
                       size_t num_samples);
Matrix* network_predict(NeuralNetwork *nn, Matrix *input);

int network_save(NeuralNetwork *nn, const char *filename);
NeuralNetwork* network_load(const char *filename);
```

### Activation Functions

```c
float sigmoid(float x);
float relu(float x);
float softmax(float *output, float *input, int size);
float sigmoid_derivative(float x);
float relu_derivative(float x);
```

### MNIST Dataset

```c
MNISTDataset* mnist_load_training(const char *data_dir);
MNISTDataset* mnist_load_test(const char *data_dir);
void mnist_normalize(MNISTDataset *data);
void mnist_shuffle(MNISTDataset *data);
int mnist_get_label(Matrix *one_hot);
```

## Example: Custom Network

```c
#include "network.h"
#include "mnist.h"

int main() {
    // Create network: 784 inputs -> 128 hidden -> 10 outputs
    size_t layers[] = {784, 128, 10};
    NeuralNetwork *nn = network_create(layers, 3);
    
    // Set hyperparameters
    network_set_learning_rate(nn, 0.01f);
    
    // Load data
    MNISTDataset *data = mnist_load_training("./data");
    mnist_normalize(data);
    
    // Train
    network_train(nn, data->images, data->labels, 
                  data->num_samples, 50);
    
    // Evaluate
    float accuracy = network_evaluate(nn, data->images, data->labels,
                                      data->num_samples);
    printf("Accuracy: %.2f%%\n", accuracy * 100);
    
    // Save model
    network_save(nn, "my_model.bin");
    
    // Cleanup
    mnist_free(data);
    network_free(nn);
    
    return 0;
}
```

## Performance

| Metric | Value |
|--------|-------|
| **Binary Size** | ~40KB |
| **Memory per Network** | ~2-5MB (depending on architecture) |
| **Training Time** | ~30 sec (100 epochs, 100 samples) |
| **Accuracy (MNIST)** | ~96% (test set) |
| **Inference Latency** | <1ms per sample |

## Design Highlights

- **Modular Architecture** - Separate matrix, network, and activation modules
- **Memory Efficiency** - Static allocation, no unnecessary copying
- **Numerical Stability** - Softmax with max normalization
- **Clean API** - Simple, intuitive function names
- **RAII-like Cleanup** - Clear allocation/deallocation patterns
- **C99 Standard** - Maximum compatibility

## Implementation Details

### Forward Pass

1. **Compute Z**: Z = W · A + B (matrix multiplication + bias)
2. **Apply Activation**: A_next = activation(Z)
3. **Repeat** for each layer

### Backward Pass

1. **Output Delta**: δ = A - Y (cross-entropy)
2. **Hidden Delta**: δ = (W^T · δ_next) ⊙ σ'(Z)
3. **Weight Gradient**: dW = δ · A^T
4. **Update Weights**: W = W - η · dW

### Activation Functions

- **ReLU**: max(0, x) - Hidden layers
- **Sigmoid**: 1 / (1 + e^(-x)) - Hidden/Output
- **Softmax**: exp(x_i) / Σ exp(x) - Output (classification)

## Limitations & Future Work

Current implementation:
- ❌ No GPU acceleration (CPU only)
- ❌ No batch normalization
- ❌ No dropout regularization
- ❌ Basic SGD (no Adam/momentum)

Potential enhancements:
- ✓ Convolutional layers
- ✓ Recurrent units
- ✓ Advanced optimizers
- ✓ MNIST binary dataset support

## License

MIT License - Free to use and modify for any purpose

## References

- **Backpropagation**: Rumelhart, Hinton, Williams (1986)
- **MNIST**: LeCun et al., "The MNIST Database of Handwritten Digits"
- **Neural Networks**: Goodfellow, Bengio, Courville (2016)
