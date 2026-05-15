/*
 * network.h - Neural network structure and operations
 * Implements a multilayer perceptron with backpropagation
 */

#ifndef NETWORK_H
#define NETWORK_H

#include "matrix.h"

typedef struct {
    Matrix **weights;        /* Layer weights */
    Matrix **biases;         /* Layer biases */
    Matrix **activations;    /* Layer activations (forward pass) */
    Matrix **z_values;       /* Pre-activation values */
    Matrix **deltas;         /* Error deltas (backpropagation) */
    
    size_t *layer_sizes;     /* Size of each layer */
    size_t num_layers;       /* Number of layers */
    
    float learning_rate;
    float momentum;
} NeuralNetwork;

/* Network creation and destruction */
NeuralNetwork* network_create(size_t *layer_sizes, size_t num_layers);
void network_free(NeuralNetwork *nn);

/* Forward and backward propagation */
Matrix* network_forward(NeuralNetwork *nn, Matrix *input);
void network_backward(NeuralNetwork *nn, Matrix *expected);
void network_update_weights(NeuralNetwork *nn);

/* Training */
void network_train(NeuralNetwork *nn, Matrix **inputs, Matrix **outputs, 
                   size_t num_samples, size_t epochs);
float network_evaluate(NeuralNetwork *nn, Matrix **inputs, Matrix **outputs, 
                       size_t num_samples);

/* Prediction */
Matrix* network_predict(NeuralNetwork *nn, Matrix *input);

/* Model persistence */
int network_save(NeuralNetwork *nn, const char *filename);
NeuralNetwork* network_load(const char *filename);

/* Configuration */
void network_set_learning_rate(NeuralNetwork *nn, float lr);
void network_set_momentum(NeuralNetwork *nn, float m);

#endif
