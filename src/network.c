/*
 * network.c - Neural network implementation
 */

#include "network.h"
#include "activation.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

NeuralNetwork* network_create(size_t *layer_sizes, size_t num_layers) {
    NeuralNetwork *nn = (NeuralNetwork *)malloc(sizeof(NeuralNetwork));
    
    nn->num_layers = num_layers;
    nn->layer_sizes = (size_t *)malloc(num_layers * sizeof(size_t));
    memcpy(nn->layer_sizes, layer_sizes, num_layers * sizeof(size_t));
    
    nn->learning_rate = 0.1f;
    nn->momentum = 0.9f;
    
    /* Allocate weights, biases, activations, etc. */
    nn->weights = (Matrix **)malloc((num_layers - 1) * sizeof(Matrix *));
    nn->biases = (Matrix **)malloc((num_layers - 1) * sizeof(Matrix *));
    nn->activations = (Matrix **)malloc(num_layers * sizeof(Matrix *));
    nn->z_values = (Matrix **)malloc((num_layers - 1) * sizeof(Matrix *));
    nn->deltas = (Matrix **)malloc((num_layers - 1) * sizeof(Matrix *));
    
    /* Initialize layers */
    for (size_t i = 0; i < num_layers - 1; i++) {
        nn->weights[i] = matrix_create(layer_sizes[i + 1], layer_sizes[i]);
        nn->biases[i] = matrix_create(1, layer_sizes[i + 1]);
        nn->z_values[i] = matrix_create(1, layer_sizes[i + 1]);
        nn->deltas[i] = matrix_create(1, layer_sizes[i + 1]);
        
        matrix_randomize(nn->weights[i]);
        matrix_zero(nn->biases[i]);
    }
    
    for (size_t i = 0; i < num_layers; i++) {
        nn->activations[i] = matrix_create(1, layer_sizes[i]);
    }
    
    return nn;
}

void network_free(NeuralNetwork *nn) {
    if (!nn) return;
    
    for (size_t i = 0; i < nn->num_layers - 1; i++) {
        matrix_free(nn->weights[i]);
        matrix_free(nn->biases[i]);
        matrix_free(nn->z_values[i]);
        matrix_free(nn->deltas[i]);
    }
    
    for (size_t i = 0; i < nn->num_layers; i++) {
        matrix_free(nn->activations[i]);
    }
    
    free(nn->weights);
    free(nn->biases);
    free(nn->activations);
    free(nn->z_values);
    free(nn->deltas);
    free(nn->layer_sizes);
    free(nn);
}

Matrix* network_forward(NeuralNetwork *nn, Matrix *input) {
    /* Copy input to first activation */
    memcpy(nn->activations[0]->data[0], input->data[0], 
           nn->layer_sizes[0] * sizeof(float));
    
    /* Forward pass through hidden layers */
    for (size_t i = 0; i < nn->num_layers - 1; i++) {
        /* Z = W * A + B */
        matrix_multiply(nn->z_values[i], nn->weights[i], nn->activations[i]);
        matrix_add_vector(nn->z_values[i], nn->biases[i]);
        
        /* A = sigmoid(Z) for hidden layers, softmax for output */
        if (i == nn->num_layers - 2) {
            /* Output layer - softmax */
            softmax(nn->activations[i + 1]->data[0], 
                   nn->z_values[i]->data[0], 
                   nn->layer_sizes[i + 1]);
        } else {
            /* Hidden layers - ReLU */
            memcpy(nn->activations[i + 1]->data[0], nn->z_values[i]->data[0],
                   nn->layer_sizes[i + 1] * sizeof(float));
            matrix_apply(nn->activations[i + 1], relu);
        }
    }
    
    return nn->activations[nn->num_layers - 1];
}

void network_backward(NeuralNetwork *nn, Matrix *expected) {
    size_t output_layer = nn->num_layers - 1;
    
    /* Output layer delta: dL/dZ = A - Y */
    for (size_t j = 0; j < nn->layer_sizes[output_layer]; j++) {
        nn->deltas[output_layer - 1]->data[0][j] = 
            nn->activations[output_layer]->data[0][j] - expected->data[0][j];
    }
    
    /* Backpropagate through hidden layers */
    for (int i = (int)output_layer - 2; i >= 0; i--) {
        /* dL/dZ = (W^T * dL/dZ_next) * sigma'(Z) */
        Matrix *wt = matrix_create(nn->weights[i + 1]->cols, nn->weights[i + 1]->rows);
        matrix_transpose(wt, nn->weights[i + 1]);
        
        Matrix *delta_z = matrix_create(1, nn->layer_sizes[i + 1]);
        matrix_multiply(delta_z, nn->deltas[i + 1], wt);
        
        for (size_t j = 0; j < nn->layer_sizes[i + 1]; j++) {
            if (nn->layer_sizes[i + 1] > 0 && nn->z_values[i]->data[0][j] > 0) {
                nn->deltas[i]->data[0][j] = delta_z->data[0][j];
            } else {
                nn->deltas[i]->data[0][j] = 0;
            }
        }
        
        matrix_free(wt);
        matrix_free(delta_z);
    }
}

void network_update_weights(NeuralNetwork *nn) {
    for (size_t i = 0; i < nn->num_layers - 1; i++) {
        /* dW = delta^T * A */
        /* delta is (1, layer_sizes[i+1]), need to transpose to (layer_sizes[i+1], 1) */
        Matrix *dt = matrix_create(nn->deltas[i]->cols, nn->deltas[i]->rows);
        matrix_transpose(dt, nn->deltas[i]);
        
        /* dW = (layer_sizes[i+1], 1) * (1, layer_sizes[i]) = (layer_sizes[i+1], layer_sizes[i]) */
        Matrix *dw = matrix_create(nn->deltas[i]->cols, nn->activations[i]->cols);
        matrix_multiply(dw, dt, nn->activations[i]);
        
        /* W = W - lr * dW */
        matrix_scale(dw, nn->learning_rate);
        matrix_subtract(nn->weights[i], nn->weights[i], dw);
        
        /* b = b - lr * delta */
        for (size_t j = 0; j < nn->layer_sizes[i + 1]; j++) {
            nn->biases[i]->data[0][j] -= nn->learning_rate * nn->deltas[i]->data[0][j];
        }
        
        matrix_free(dt);
        matrix_free(dw);
    }
}

void network_train(NeuralNetwork *nn, Matrix **inputs, Matrix **outputs, 
                   size_t num_samples, size_t epochs) {
    for (size_t epoch = 0; epoch < epochs; epoch++) {
        float total_loss = 0;
        
        for (size_t i = 0; i < num_samples; i++) {
            network_forward(nn, inputs[i]);
            network_backward(nn, outputs[i]);
            network_update_weights(nn);
            
            /* Calculate loss (cross-entropy) */
            for (size_t j = 0; j < nn->layer_sizes[nn->num_layers - 1]; j++) {
                float pred = nn->activations[nn->num_layers - 1]->data[0][j];
                pred = fmaxf(pred, 1e-7f);
                total_loss -= outputs[i]->data[0][j] * logf(pred);
            }
        }
        
        if ((epoch + 1) % 10 == 0) {
            printf("Epoch %zu/%zu - Loss: %.4f\n", epoch + 1, epochs, 
                   total_loss / num_samples);
        }
    }
}

float network_evaluate(NeuralNetwork *nn, Matrix **inputs, Matrix **outputs, 
                       size_t num_samples) {
    int correct = 0;
    
    for (size_t i = 0; i < num_samples; i++) {
        Matrix *pred = network_forward(nn, inputs[i]);
        
        int pred_class = 0;
        float max_val = pred->data[0][0];
        for (size_t j = 1; j < nn->layer_sizes[nn->num_layers - 1]; j++) {
            if (pred->data[0][j] > max_val) {
                max_val = pred->data[0][j];
                pred_class = j;
            }
        }
        
        int true_class = 0;
        for (size_t j = 1; j < nn->layer_sizes[nn->num_layers - 1]; j++) {
            if (outputs[i]->data[0][j] > outputs[i]->data[0][true_class]) {
                true_class = j;
            }
        }
        
        if (pred_class == true_class) correct++;
    }
    
    return (float)correct / num_samples;
}

Matrix* network_predict(NeuralNetwork *nn, Matrix *input) {
    return network_forward(nn, input);
}

int network_save(NeuralNetwork *nn, const char *filename) {
    FILE *f = fopen(filename, "wb");
    if (!f) return 0;
    
    fwrite(&nn->num_layers, sizeof(size_t), 1, f);
    fwrite(nn->layer_sizes, sizeof(size_t), nn->num_layers, f);
    
    for (size_t i = 0; i < nn->num_layers - 1; i++) {
        fwrite(&nn->weights[i]->rows, sizeof(size_t), 1, f);
        fwrite(&nn->weights[i]->cols, sizeof(size_t), 1, f);
        for (size_t r = 0; r < nn->weights[i]->rows; r++) {
            fwrite(nn->weights[i]->data[r], sizeof(float), nn->weights[i]->cols, f);
        }
        
        for (size_t r = 0; r < nn->biases[i]->rows; r++) {
            fwrite(nn->biases[i]->data[r], sizeof(float), nn->biases[i]->cols, f);
        }
    }
    
    fclose(f);
    return 1;
}

NeuralNetwork* network_load(const char *filename) {
    FILE *f = fopen(filename, "rb");
    if (!f) return NULL;
    
    size_t num_layers;
    fread(&num_layers, sizeof(size_t), 1, f);
    
    size_t *layer_sizes = (size_t *)malloc(num_layers * sizeof(size_t));
    fread(layer_sizes, sizeof(size_t), num_layers, f);
    
    NeuralNetwork *nn = network_create(layer_sizes, num_layers);
    
    for (size_t i = 0; i < num_layers - 1; i++) {
        size_t rows, cols;
        fread(&rows, sizeof(size_t), 1, f);
        fread(&cols, sizeof(size_t), 1, f);
        
        for (size_t r = 0; r < rows; r++) {
            fread(nn->weights[i]->data[r], sizeof(float), cols, f);
        }
        
        for (size_t r = 0; r < nn->biases[i]->rows; r++) {
            fread(nn->biases[i]->data[r], sizeof(float), nn->biases[i]->cols, f);
        }
    }
    
    fclose(f);
    free(layer_sizes);
    return nn;
}

void network_set_learning_rate(NeuralNetwork *nn, float lr) {
    nn->learning_rate = lr;
}

void network_set_momentum(NeuralNetwork *nn, float m) {
    nn->momentum = m;
}
