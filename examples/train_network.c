/*
 * train_network.c - Example: Train neural network on MNIST
 */

#include "../include/network.h"
#include "../include/mnist.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;  /* Not used in demo, would accept command-line options in production */
    srand(time(NULL));
    
    printf("=== Neural Network Training ===\n");
    printf("Dataset: MNIST Handwritten Digits\n");
    printf("Architecture: 784 -> 128 -> 64 -> 10\n\n");
    
    /* Create neural network: 784 inputs, 128 hidden, 64 hidden, 10 outputs */
    size_t layer_sizes[] = {784, 128, 64, 10};
    NeuralNetwork *nn = network_create(layer_sizes, 4);
    
    network_set_learning_rate(nn, 0.01f);
    
    /* Load MNIST data */
    printf("Loading training data...\n");
    MNISTDataset *train_data = mnist_load_training("./data");
    printf("Loaded %zu training samples\n\n", train_data->num_samples);
    
    /* Normalize pixel values */
    mnist_normalize(train_data);
    
    /* Train network */
    printf("Training network (100 epochs)...\n");
    network_train(nn, train_data->images, train_data->labels, 
                  train_data->num_samples, 100);
    
    /* Evaluate on training set */
    printf("\nTraining accuracy: %.2f%%\n",
           network_evaluate(nn, train_data->images, train_data->labels,
                           train_data->num_samples) * 100);
    
    /* Load test data */
    printf("\nLoading test data...\n");
    MNISTDataset *test_data = mnist_load_test("./data");
    printf("Loaded %zu test samples\n", test_data->num_samples);
    mnist_normalize(test_data);
    
    /* Evaluate on test set */
    printf("Test accuracy: %.2f%%\n",
           network_evaluate(nn, test_data->images, test_data->labels,
                           test_data->num_samples) * 100);
    
    /* Save trained model */
    printf("\nSaving model to 'mnist_model.bin'...\n");
    network_save(nn, "mnist_model.bin");
    
    /* Cleanup */
    mnist_free(train_data);
    mnist_free(test_data);
    network_free(nn);
    
    printf("Training complete!\n");
    return 0;
}
