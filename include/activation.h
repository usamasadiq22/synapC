/*
 * activation.h - Activation functions for neural network
 */

#ifndef ACTIVATION_H
#define ACTIVATION_H

typedef enum {
    ACTIVATION_SIGMOID,
    ACTIVATION_RELU,
    ACTIVATION_SOFTMAX,
    ACTIVATION_TANH
} ActivationType;

/* Forward activation */
float sigmoid(float x);
float relu(float x);
float tanh_activation(float x);

/* Activation derivatives */
float sigmoid_derivative(float x);
float relu_derivative(float x);
float tanh_derivative(float x);

/* Vector operations */
void softmax(float *output, float *input, int size);

#endif
