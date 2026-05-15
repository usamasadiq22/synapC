/*
 * mnist.h - MNIST dataset loading and handling
 */

#ifndef MNIST_H
#define MNIST_H

#include "matrix.h"

typedef struct {
    Matrix **images;   /* 28x28 pixel images flattened to 784 */
    Matrix **labels;   /* One-hot encoded labels (10 classes) */
    size_t num_samples;
} MNISTDataset;

/* Dataset loading */
MNISTDataset* mnist_load_training(const char *data_dir);
MNISTDataset* mnist_load_test(const char *data_dir);
void mnist_free(MNISTDataset *data);

/* Data preprocessing */
void mnist_normalize(MNISTDataset *data);
void mnist_shuffle(MNISTDataset *data);

/* Utility */
int mnist_get_label(Matrix *one_hot);
void mnist_print_image(Matrix *image);

#endif
