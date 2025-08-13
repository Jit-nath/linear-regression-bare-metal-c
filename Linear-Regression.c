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
void Loader(const char *fileName, float ***x, float **y, int *rowCount, int *colCount)
{
    FILE *fp = fopen(fileName, "r");
    if (!fp)
    {
        printf("Error: Cannot open %s\n", fileName);
        exit(1);
    }

    char line[2000];

    if (!fgets(line, sizeof(line), fp))
    {
        printf("Error: Empty file\n");
        fclose(fp);
        exit(1);
    }

    int totalCols = 1;
    for (char *p = line; *p; p++)
    {
        if (*p == ';' || *p == ',')
            totalCols++;
    }
    *colCount = totalCols - 1;

    int rows = 0;
    while (fgets(line, sizeof(line), fp))
        rows++;
    *rowCount = rows;

    // Allocate memory
    float *xdata = malloc(rows * (*colCount + 1) * sizeof(float));
    *x = malloc(rows * sizeof(float *));
    for (int i = 0; i < rows; i++)
        (*x)[i] = &xdata[i * (*colCount + 1)];
    *y = malloc(rows * sizeof(float));

    rewind(fp);
    fgets(line, sizeof(line), fp); // skip header

    int r = 0;
    while (fgets(line, sizeof(line), fp))
    {
        (*x)[r][0] = 1.0f; // bias
        char *saveptr;
        char *token = strtok_r(line, ";,\n", &saveptr);
        int c = 1;
        while (token)
        {
            if (c <= *colCount)
                (*x)[r][c] = atof(token);
            else
                (*y)[r] = atof(token);
            token = strtok_r(NULL, ";,\n", &saveptr);
            c++;
        }
        r++;
    }

    *colCount = *colCount + 1; // include bias
    fclose(fp);
}

//
void min_max_scale(float **data, int rowCount, int colCount)
{
    for (int col = 1; col < colCount; col++)
    { // scale all columns
        float min = data[0][col], max = data[0][col];

        // find min and max for this column
        for (int row = 0; row < rowCount; row++)
        {
            if (data[row][col] < min)
                min = data[row][col];
            if (data[row][col] > max)
                max = data[row][col];
        }

        // scale column values to [0,1]
        for (int row = 0; row < rowCount; row++)
        {
            if (max - min != 0)
                data[row][col] = (data[row][col] - min) / (max - min);
            else
                data[row][col] = 0.0f; // all values are the same
        }
    }
}

// ===== Split =====
void split(float **x, float *y, int rowCount, int colCount,
           float ***xTrain, float **yTrain, int *trainCount,
           float ***xTest, float **yTest, int *testCount,
           float testRatio)
{

    int *indices = malloc(rowCount * sizeof(int));
    for (int i = 0; i < rowCount; i++)
        indices[i] = i;

    srand((unsigned)time(NULL) ^ getpid());
    for (int i = rowCount - 1; i > 0; i--)
    {
        int j = rand() % (i + 1);
        int tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
    }

    *testCount = (int)(rowCount * testRatio);
    *trainCount = rowCount - *testCount;

    *xTrain = malloc(*trainCount * sizeof(float *));
    *yTrain = malloc(*trainCount * sizeof(float));
    *xTest = malloc(*testCount * sizeof(float *));
    *yTest = malloc(*testCount * sizeof(float));

    for (int i = 0; i < *trainCount; i++)
    {
        (*xTrain)[i] = malloc(colCount * sizeof(float));
        for (int j = 0; j < colCount; j++)
            (*xTrain)[i][j] = x[indices[i]][j];
        (*yTrain)[i] = y[indices[i]];
    }

    for (int i = 0; i < *testCount; i++)
    {
        (*xTest)[i] = malloc(colCount * sizeof(float));
        for (int j = 0; j < colCount; j++)
            (*xTest)[i][j] = x[indices[*trainCount + i]][j];
        (*yTest)[i] = y[indices[*trainCount + i]];
    }

    free(indices);
}

// ===== Init weights =====
void initWeights(int colCount, float **weights)
{
    *weights = calloc(colCount, sizeof(float));
}

// ===== Predict =====
float predict(float *features, float *weights, int colCount)
{
    float result = 0.0f;
    for (int j = 0; j < colCount; j++)
        result += features[j] * weights[j];
    return result;
}

// ===== Compute Loss =====
float computeLoss(float **x, float *y, float *weights, int rowCount, int colCount)
{
    float loss = 0.0f;
    for (int i = 0; i < rowCount; i++)
    {
        float err = predict(x[i], weights, colCount) - y[i];
        loss += err * err;
    }
    return loss / rowCount;
}

// ===== Gradient descent step =====
void gradientDescentStep(float **x, float *y, float *weights, int rowCount, int colCount, float lr)
{
    float *grad = calloc(colCount, sizeof(float));
    for (int i = 0; i < rowCount; i++)
    {
        float err = predict(x[i], weights, colCount) - y[i];
        for (int j = 0; j < colCount; j++)
            grad[j] += err * x[i][j];
    }
    for (int j = 0; j < colCount; j++)
        weights[j] -= lr * grad[j] / rowCount;
    free(grad);
}

// ===== Save weights =====
void saveWeights(float *weights, int colCount)
{
    FILE *file = fopen("weights.txt", "w");
    if (!file)
    {
        perror("Failed to open weights file");
        return;
    }
    for (int i = 0; i < colCount; i++)
        fprintf(file, "w%d: %.4f\n", i, weights[i]);
    fclose(file);
}

// ===== LR Scheduler =====
void LRScheduler(float currentLoss, float *prevLoss, float *lr, int *patienceCounter)
{
    if (fabsf(*prevLoss - currentLoss) < LOSS_THRESHOLD)
        (*patienceCounter)++;
    else
        *patienceCounter = 0;

    if (*patienceCounter >= LR_PATIENCE)
    {
        *lr *= 0.5f;
        if (*lr < MIN_LR)
            *lr = MIN_LR;
        *patienceCounter = 0;
    }

    *prevLoss = currentLoss;
}

// ===== Main =====
int main()
{

    float **x, *y;
    int rowCount, colCount;
    float **xTrain, **xTest, *yTrain, *yTest;
    float *weights;
    int trainCount, testCount;

    float lr = 0.01f;
    int epochs = 1000;
    int patienceCounter = 0;
    float prevLoss = FLT_MAX;

    Loader("wine.csv", &x, &y, &rowCount, &colCount);
    printf("Loaded %d rows, %d features per row (including bias).\n", rowCount, colCount);

    min_max_scale(x, rowCount, colCount);

    split(x, y, rowCount, colCount, &xTrain, &yTrain, &trainCount, &xTest, &yTest, &testCount, 0.2f);

    initWeights(colCount, &weights);

    for (int e = 0; e < epochs; e++)
    {
        gradientDescentStep(xTrain, yTrain, weights, trainCount, colCount, lr);

        float loss = computeLoss(xTrain, yTrain, weights, trainCount, colCount);

        LRScheduler(loss, &prevLoss, &lr, &patienceCounter);

        if (e % 100 == 0)
            printf("Epoch %d, Loss: %.12f , LR: %.12f\n", e, loss, lr);
    }

    printf("\nFinal weights:\nBias (w0): %.4f\n", weights[0]);
    for (int i = 1; i < colCount; i++)
        printf("Feature %d (w%d): %.4f\n", i - 1, i, weights[i]);

    printf("\nSample wine quality predictions:\n");
    for (int i = 0; i < 10 && i < testCount; i++)
    {
        float pred = predict(xTest[i], weights, colCount);
        printf("Actual quality: %.2f, Predicted quality: %.2f\n", yTest[i], pred);
    }

    // saveWeights(weights, colCount);

    // Free memory
    for (int i = 0; i < trainCount; i++)
        free(xTrain[i]);
    free(xTrain);
    free(yTrain);
    for (int i = 0; i < testCount; i++)
        free(xTest[i]);
    free(xTest);
    free(yTest);
    free(weights);
    free(x[0]); // original xdata block
    free(x);
    free(y);

    return 0;
}
