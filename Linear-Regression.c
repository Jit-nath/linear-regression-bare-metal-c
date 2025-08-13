#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <float.h>
#include <unistd.h>

#define LOSS_THRESHOLD 0.001f
#define LR_PATIENCE 5
#define MIN_LR 1e-12

// ===== Loader =====
void Loader(const char *fileName, float ***x, float **y, int *rowCount, int *colCount) {
    FILE *fp = fopen(fileName, "r");
    if (!fp) {
        printf("Error: Cannot open %s\n", fileName);
        exit(1);
    }

    char line[2000];

    if (!fgets(line, sizeof(line), fp)) {
        printf("Error: Empty file\n");
        fclose(fp);
        exit(1);
    }

    int totalCols = 1;
    for (char *p = line; *p; p++) {
        if (*p == ';' || *p == ',') totalCols++;
    }
    *colCount = totalCols - 1;

    int rows = 0;
    while (fgets(line, sizeof(line), fp)) rows++;
    *rowCount = rows;

    // Allocate memory
    float *xdata = malloc(rows * (*colCount + 1) * sizeof(float));
    *x = malloc(rows * sizeof(float*));
    for (int i = 0; i < rows; i++) (*x)[i] = &xdata[i * (*colCount + 1)];
    *y = malloc(rows * sizeof(float));

    rewind(fp);
    fgets(line, sizeof(line), fp); // skip header

    int r = 0;
    while (fgets(line, sizeof(line), fp)) {
        (*x)[r][0] = 1.0f; // bias
        char *saveptr;
        char *token = strtok_r(line, ";,\n", &saveptr);
        int c = 1;
        while (token) {
            if (c <= *colCount) (*x)[r][c] = atof(token);
            else (*y)[r] = atof(token);
            token = strtok_r(NULL, ";,\n", &saveptr);
            c++;
        }
        r++;
    }

    *colCount = *colCount + 1; // include bias
    fclose(fp);
}

// ===== Scale using train stats =====
void computeMinMax(float **x, int rowCount, int colCount, float *minVals, float *maxVals) {
    for (int j = 1; j < colCount; j++) {
        float min = x[0][j], max = x[0][j];
        for (int i = 1; i < rowCount; i++) {
            if (x[i][j] < min) min = x[i][j];
            if (x[i][j] > max) max = x[i][j];
        }
        minVals[j] = min; maxVals[j] = max;
    }
}

void Scale(float **x, int rowCount, int colCount, float *minVals, float *maxVals) {
    for (int j = 1; j < colCount; j++) {
        for (int i = 0; i < rowCount; i++) {
            if (maxVals[j] - minVals[j] != 0)
                x[i][j] = (x[i][j] - minVals[j]) / (maxVals[j] - minVals[j]);
            else
                x[i][j] = 0.0f;
        }
    }
}

// ===== Split =====
void split(float **x, float *y, int rowCount, int colCount,
           float ***xTrain, float **yTrain, int *trainCount,
           float ***xTest, float **yTest, int *testCount,
           float testRatio) {

    int *indices = malloc(rowCount * sizeof(int));
    for (int i = 0; i < rowCount; i++) indices[i] = i;

    srand((unsigned)time(NULL) ^ getpid());
    for (int i = rowCount - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
    }

    *testCount = (int)(rowCount * testRatio);
    *trainCount = rowCount - *testCount;

    *xTrain = malloc(*trainCount * sizeof(float*));
    *yTrain = malloc(*trainCount * sizeof(float));
    *xTest = malloc(*testCount * sizeof(float*));
    *yTest = malloc(*testCount * sizeof(float));

    for (int i = 0; i < *trainCount; i++) {
        (*xTrain)[i] = malloc(colCount * sizeof(float));
        for (int j = 0; j < colCount; j++) (*xTrain)[i][j] = x[indices[i]][j];
        (*yTrain)[i] = y[indices[i]];
    }

    for (int i = 0; i < *testCount; i++) {
        (*xTest)[i] = malloc(colCount * sizeof(float));
        for (int j = 0; j < colCount; j++) (*xTest)[i][j] = x[indices[*trainCount + i]][j];
        (*yTest)[i] = y[indices[*trainCount + i]];
    }

    free(indices);
}

// ===== Init weights =====
void initWeights(int colCount, float **weights) {
    *weights = calloc(colCount, sizeof(float));
}

// ===== Predict =====
float predict(float *features, float *weights, int colCount) {
    float result = 0.0f;
    for (int j = 0; j < colCount; j++) result += features[j] * weights[j];
    return result;
}

// ===== Compute Loss =====
float computeLoss(float **x, float *y, float *weights, int rowCount, int colCount) {
    float loss = 0.0f;
    for (int i = 0; i < rowCount; i++) {
        float err = predict(x[i], weights, colCount) - y[i];
        loss += err * err;
    }
    return loss / rowCount;
}

// ===== Gradient descent step =====
void gradientDescentStep(float **x, float *y, float *weights, int rowCount, int colCount, float lr) {
    float *grad = calloc(colCount, sizeof(float));
    for (int i = 0; i < rowCount; i++) {
        float err = predict(x[i], weights, colCount) - y[i];
        for (int j = 0; j < colCount; j++) grad[j] += err * x[i][j];
    }
    for (int j = 0; j < colCount; j++) weights[j] -= lr * grad[j] / rowCount;
    free(grad);
}

// ===== Save weights =====
void saveWeights(float *weights, int colCount) {
    FILE *file = fopen("weights.txt", "w");
    if (!file) { perror("Failed to open weights file"); return; }
    for (int i = 0; i < colCount; i++) fprintf(file, "w%d: %.4f\n", i, weights[i]);
    fclose(file);
}

// ===== LR Scheduler =====
void LRScheduler(float currentLoss, float *prevLoss, float *lr, int *patienceCounter) {
    if (fabsf(*prevLoss - currentLoss) < LOSS_THRESHOLD) (*patienceCounter)++;
    else *patienceCounter = 0;

    if (*patienceCounter >= LR_PATIENCE) {
        *lr *= 0.5f;
        if (*lr < MIN_LR) *lr = MIN_LR;
        printf("Learning rate reduced to: %.12f\n", *lr);
        *patienceCounter = 0;
    }

    *prevLoss = currentLoss;
}


// ===== Main =====
int main() {
    
    float **x, *y;
    int rowCount, colCount;
    Loader("wine.csv", &x, &y, &rowCount, &colCount);
    printf("Loaded %d rows, %d features per row (including bias).\n", rowCount, colCount);

    float **xTrain, **xTest, *yTrain, *yTest;
    int trainCount, testCount;
    split(x, y, rowCount, colCount, &xTrain, &yTrain, &trainCount, &xTest, &yTest, &testCount, 0.2f);

    float *minVals = malloc(colCount * sizeof(float));
    float *maxVals = malloc(colCount * sizeof(float));
    computeMinMax(xTrain, trainCount, colCount, minVals, maxVals);
    Scale(xTrain, trainCount, colCount, minVals, maxVals);
    Scale(xTest, testCount, colCount, minVals, maxVals);
    free(minVals); free(maxVals);

    float *weights;
    initWeights(colCount, &weights);

    float lr = 0.01f;
    int epochs = 22000;
    int patienceCounter = 0;
    float prevLoss = FLT_MAX;

    for (int e = 0; e < epochs; e++) {
        gradientDescentStep(xTrain, yTrain, weights, trainCount, colCount, lr);
        if (e % 100 == 0) {
            float loss = computeLoss(xTrain, yTrain, weights, trainCount, colCount);
            LRScheduler(loss, &prevLoss, &lr, &patienceCounter);
            printf("Epoch %d, Loss: %.12f\n", e, loss);
        }
    }

    printf("\nFinal weights:\nBias (w0): %.4f\n", weights[0]);
    for (int i = 1; i < colCount; i++) printf("Feature %d (w%d): %.4f\n", i-1, i, weights[i]);

    printf("\nSample predictions:\n");
    for (int i = 0; i < 10 && i < testCount; i++) {
        float pred = predict(xTest[i], weights, colCount);
        printf("Actual: %.2f, Predicted: %.2f\n", yTest[i], pred);
    }

    // saveWeights(weights, colCount);

    // Free memory
    for (int i = 0; i < trainCount; i++) free(xTrain[i]); free(xTrain); free(yTrain);
    for (int i = 0; i < testCount; i++) free(xTest[i]); free(xTest); free(yTest);
    free(weights);
    free(x[0]); // original xdata block
    free(x); free(y);

    return 0;
}
