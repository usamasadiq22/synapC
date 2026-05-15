/*
 * inference.c - Example: Use trained network for inference
 */

#include "../include/network.h"
#include "../include/mnist.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    printf("=== Neural Network Inference ===\n");
    
    if (argc < 2) {
        printf("Usage: %s <model_file>\n", argv[0]);
        printf("Example: %s mnist_model.bin\n", argv[0]);
        return 1;
    }
    
    /* Load trained model */
    printf("Loading model from '%s'...\n", argv[1]);
    NeuralNetwork *nn = network_load(argv[1]);
    
    if (!nn) {
        printf("Error: Could not load model\n");
        return 1;
    }
    
    printf("Model loaded successfully!\n");
    printf("Architecture: 784 -> 128 -> 64 -> 10\n\n");
    
    /* Load test data */
    printf("Loading test data...\n");
    MNISTDataset *test_data = mnist_load_test("./data");
    mnist_normalize(test_data);
    
    /* Run inference on first 5 test samples */
    printf("Running inference on first 5 samples:\n");
    printf("===================================\n\n");
    
    for (int i = 0; i < 5 && i < (int)test_data->num_samples; i++) {
        Matrix *pred = network_predict(nn, test_data->images[i]);
        int predicted_class = mnist_get_label(pred);
        int true_class = mnist_get_label(test_data->labels[i]);
        
        printf("Sample %d:\n", i + 1);
        printf("Predicted: %d\n", predicted_class);
        printf("Actual: %d\n", true_class);
        printf("Correct: %s\n", 
               predicted_class == true_class ? "YES ✓" : "NO ✗");
        
        printf("Output probabilities:\n");
        for (int j = 0; j < 10; j++) {
            printf("  Class %d: %.4f\n", j, pred->data[0][j]);
        }
        printf("\n");
    }
    
    /* Cleanup */
    mnist_free(test_data);
    network_free(nn);
    
    printf("Inference complete!\n");
    return 0;
}
