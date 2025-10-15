#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define D 2     // dimension
#define N 11    // number of data points
#define T 100   // number of iterations

// not a general matmul
float *matmul(float w[D + 1], float x[D + 1][N]) {
    float *result = (float *)calloc(N, sizeof(float));    
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < D + 1; j++) {
            result[i] += w[j] * x[j][i];
        }
    }
    return result;
}

int randomInt() { return rand() % N; }

void initWeights(float *w) {
    for (size_t i = 0; i < D + 1; i++)
        w[i] = randomInt() + 1;
}

void updateWeights(float *w, int y, float x_misc[D + 1]) {
    for (size_t i = 0; i < D + 1; i++)
        w[i] += x_misc[i] * y;
}

int main() {
    srand(time(NULL));
    int firstMisc = -1;
    float w[D + 1];
    initWeights(w);
    float x[D + 1][N] = {
        {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0},
        {2.0, 4.0, 5.2, 4.2, -2.3, 1.0, 3.0, 7.0, 100.0, -79.2, 5.0},
        {2.0, 5.2, -1.0, -5.83, -100.9, -134.1, 0.1, -0.001, 3.5, -1.1, 5.0}
    };
    int y[N] = {1, 1, -1, -1, -1, -1, 1, -1, 1, -1, 1};  // labels
    int misc_i[N] = {0};  // index of the misclassified (0->false, 1->true). initially all classified correctly
    int pred[N];
    float x_update[D + 1];

    float *result;

    // learning loop
    size_t t = 0;
    for (; t < T; t++) {
        result = matmul(w, x);
        for (size_t i = 0; i < N; i++)
            if (y[i] * result[i] < 0) misc_i[i] = 1;
        for (size_t i = 0; i < N; i++) {
            if (misc_i[i] == 1) {
                firstMisc = i;
                break;
            }
        }
        for (size_t i = 0; i < N; i++) misc_i[i] = 0;
        if (firstMisc < 0) break;
        for (size_t i = 0; i < D + 1; i++)
            x_update[i] = x[i][firstMisc];
        updateWeights(w, y[firstMisc], x_update);
        firstMisc = -1;
        free(result);
    }

    printf("t: %d\n", t);

    // predictions
    for (size_t i = 0; i < N; i++) {
        if (result[i] < 0) pred[i] = -1;
        else pred[i] = 1;
    }

    printf("************ Original vs Predictions ************\n");
    for (size_t i = 0; i < N; i++) {
        printf("%d ", y[i]);
        printf(" %d", pred[i]);
        printf("\n");
    }

    printf("************ Weights ************\n");
    for (size_t i = 0; i < D + 1; i++) {
        printf("%f ", w[i]);
    }
    printf("\n");
    
    return 0;
}
