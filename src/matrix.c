/*
 * matrix.c - Matrix implementation
 */

#include "matrix.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

Matrix* matrix_create(size_t rows, size_t cols) {
    Matrix *m = (Matrix *)malloc(sizeof(Matrix));
    m->rows = rows;
    m->cols = cols;
    
    m->data = (float **)malloc(rows * sizeof(float *));
    for (size_t i = 0; i < rows; i++) {
        m->data[i] = (float *)calloc(cols, sizeof(float));
    }
    
    return m;
}

void matrix_free(Matrix *m) {
    if (!m) return;
    for (size_t i = 0; i < m->rows; i++) {
        free(m->data[i]);
    }
    free(m->data);
    free(m);
}

Matrix* matrix_copy(Matrix *src) {
    Matrix *dest = matrix_create(src->rows, src->cols);
    for (size_t i = 0; i < src->rows; i++) {
        memcpy(dest->data[i], src->data[i], src->cols * sizeof(float));
    }
    return dest;
}

void matrix_zero(Matrix *m) {
    for (size_t i = 0; i < m->rows; i++) {
        memset(m->data[i], 0, m->cols * sizeof(float));
    }
}

void matrix_randomize(Matrix *m) {
    for (size_t i = 0; i < m->rows; i++) {
        for (size_t j = 0; j < m->cols; j++) {
            m->data[i][j] = (float)rand() / RAND_MAX - 0.5f;
        }
    }
}

void matrix_add(Matrix *result, Matrix *a, Matrix *b) {
    for (size_t i = 0; i < a->rows; i++) {
        for (size_t j = 0; j < a->cols; j++) {
            result->data[i][j] = a->data[i][j] + b->data[i][j];
        }
    }
}

void matrix_subtract(Matrix *result, Matrix *a, Matrix *b) {
    for (size_t i = 0; i < a->rows; i++) {
        for (size_t j = 0; j < a->cols; j++) {
            result->data[i][j] = a->data[i][j] - b->data[i][j];
        }
    }
}

void matrix_multiply(Matrix *result, Matrix *a, Matrix *b) {
    if (a->cols != b->rows) return;
    
    for (size_t i = 0; i < a->rows; i++) {
        for (size_t j = 0; j < b->cols; j++) {
            result->data[i][j] = 0;
            for (size_t k = 0; k < a->cols; k++) {
                result->data[i][j] += a->data[i][k] * b->data[k][j];
            }
        }
    }
}

void matrix_scale(Matrix *m, float scalar) {
    for (size_t i = 0; i < m->rows; i++) {
        for (size_t j = 0; j < m->cols; j++) {
            m->data[i][j] *= scalar;
        }
    }
}

void matrix_transpose(Matrix *result, Matrix *src) {
    for (size_t i = 0; i < src->rows; i++) {
        for (size_t j = 0; j < src->cols; j++) {
            result->data[j][i] = src->data[i][j];
        }
    }
}

void matrix_dot(Matrix *result, Matrix *a, Matrix *b) {
    matrix_multiply(result, a, b);
}

void matrix_add_vector(Matrix *m, Matrix *v) {
    for (size_t i = 0; i < m->rows; i++) {
        for (size_t j = 0; j < m->cols; j++) {
            m->data[i][j] += v->data[0][j];
        }
    }
}

void matrix_apply(Matrix *m, float (*func)(float)) {
    for (size_t i = 0; i < m->rows; i++) {
        for (size_t j = 0; j < m->cols; j++) {
            m->data[i][j] = func(m->data[i][j]);
        }
    }
}

void matrix_print(Matrix *m) {
    printf("Matrix (%zu x %zu):\n", m->rows, m->cols);
    for (size_t i = 0; i < m->rows; i++) {
        for (size_t j = 0; j < m->cols; j++) {
            printf("%.4f ", m->data[i][j]);
        }
        printf("\n");
    }
}

float matrix_get(Matrix *m, size_t row, size_t col) {
    return m->data[row][col];
}

void matrix_set(Matrix *m, size_t row, size_t col, float value) {
    m->data[row][col] = value;
}
