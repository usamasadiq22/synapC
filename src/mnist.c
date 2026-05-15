/*
 * mnist.c - MNIST dataset implementation
 */

#include "mnist.h"
#include <stdlib.h>
#include <stdio.h>

/* Simplified MNIST dataset creation for demo */
/* In production, would load actual MNIST binary files */

MNISTDataset* mnist_create_dummy(size_t num_samples) {
    MNISTDataset *data = (MNISTDataset *)malloc(sizeof(MNISTDataset));
    data->num_samples = num_samples;
    
    data->images = (Matrix **)malloc(num_samples * sizeof(Matrix *));
    data->labels = (Matrix **)malloc(num_samples * sizeof(Matrix *));
    
    for (size_t i = 0; i < num_samples; i++) {
        data->images[i] = matrix_create(1, 784);  /* 28x28 */
        data->labels[i] = matrix_create(1, 10);   /* 10 classes */
        matrix_randomize(data->images[i]);
        matrix_zero(data->labels[i]);
        
        /* Random label */
        int label = rand() % 10;
        data->labels[i]->data[0][label] = 1.0f;
    }
    
    return data;
}

MNISTDataset* mnist_load_training(const char *data_dir) {
    /* For this implementation, return dummy data */
    /* Production version would load actual MNIST files from data_dir */
    (void)data_dir;  /* Suppress unused parameter warning */
    printf("Loading MNIST training data (using dummy data for demo)...\n");
    return mnist_create_dummy(100);
}

MNISTDataset* mnist_load_test(const char *data_dir) {
    /* For this implementation, return dummy data */
    /* Production version would load actual MNIST files from data_dir */
    (void)data_dir;  /* Suppress unused parameter warning */
    printf("Loading MNIST test data (using dummy data for demo)...\n");
    return mnist_create_dummy(20);
}

void mnist_free(MNISTDataset *data) {
    if (!data) return;
    
    for (size_t i = 0; i < data->num_samples; i++) {
        matrix_free(data->images[i]);
        matrix_free(data->labels[i]);
    }
    
    free(data->images);
    free(data->labels);
    free(data);
}

void mnist_normalize(MNISTDataset *data) {
    for (size_t i = 0; i < data->num_samples; i++) {
        for (size_t j = 0; j < 784; j++) {
            data->images[i]->data[0][j] /= 255.0f;
        }
    }
}

void mnist_shuffle(MNISTDataset *data) {
    for (size_t i = 0; i < data->num_samples; i++) {
        size_t j = rand() % data->num_samples;
        
        Matrix *temp_img = data->images[i];
        Matrix *temp_lbl = data->labels[i];
        
        data->images[i] = data->images[j];
        data->labels[i] = data->labels[j];
        
        data->images[j] = temp_img;
        data->labels[j] = temp_lbl;
    }
}

int mnist_get_label(Matrix *one_hot) {
    int label = 0;
    float max_val = one_hot->data[0][0];
    
    for (size_t i = 1; i < 10; i++) {
        if (one_hot->data[0][i] > max_val) {
            max_val = one_hot->data[0][i];
            label = i;
        }
    }
    
    return label;
}

void mnist_print_image(Matrix *image) {
    printf("28x28 Image:\n");
    for (int i = 0; i < 28; i++) {
        for (int j = 0; j < 28; j++) {
            float val = image->data[0][i * 28 + j];
            if (val > 0.5f) printf("██");
            else printf("  ");
        }
        printf("\n");
    }
}
