/*
 * matrix.h - Matrix operations for neural network
 * Handles allocation, deallocation, and basic linear algebra
 */

#ifndef MATRIX_H
#define MATRIX_H

#include <stddef.h>

typedef struct {
    float **data;
    size_t rows;
    size_t cols;
} Matrix;

/* Matrix creation and destruction */
Matrix* matrix_create(size_t rows, size_t cols);
void matrix_free(Matrix *m);
Matrix* matrix_copy(Matrix *src);

/* Matrix operations */
void matrix_zero(Matrix *m);
void matrix_randomize(Matrix *m);
void matrix_add(Matrix *result, Matrix *a, Matrix *b);
void matrix_subtract(Matrix *result, Matrix *a, Matrix *b);
void matrix_multiply(Matrix *result, Matrix *a, Matrix *b);
void matrix_scale(Matrix *m, float scalar);
void matrix_transpose(Matrix *result, Matrix *src);

/* Vector operations */
void matrix_dot(Matrix *result, Matrix *a, Matrix *b);
void matrix_add_vector(Matrix *m, Matrix *v);

/* Activation function application */
void matrix_apply(Matrix *m, float (*func)(float));

/* Utility functions */
void matrix_print(Matrix *m);
float matrix_get(Matrix *m, size_t row, size_t col);
void matrix_set(Matrix *m, size_t row, size_t col, float value);

#endif
