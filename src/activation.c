/*
 * activation.c - Activation functions implementation
 */

#include "activation.h"
#include <math.h>

float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float relu(float x) {
    return x > 0 ? x : 0;
}

float tanh_activation(float x) {
    return tanhf(x);
}

float sigmoid_derivative(float x) {
    float s = sigmoid(x);
    return s * (1 - s);
}

float relu_derivative(float x) {
    return x > 0 ? 1 : 0;
}

float tanh_derivative(float x) {
    float t = tanhf(x);
    return 1 - t * t;
}

void softmax(float *output, float *input, int size) {
    float max = input[0];
    for (int i = 1; i < size; i++) {
        if (input[i] > max) max = input[i];
    }
    
    float sum = 0;
    for (int i = 0; i < size; i++) {
        output[i] = expf(input[i] - max);
        sum += output[i];
    }
    
    for (int i = 0; i < size; i++) {
        output[i] /= sum;
    }
}
