#include "ops.h"
#include <math.h>
#include <stddef.h>

void rmsnorm(float *out, const float *x, const float *weight, int size, float eps) {
    if (size <= 0) return;

    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += (double)x[i] * x[i];
    }

    double inv_rms = 1.0 / sqrt(sum / size + eps);
    for (int i = 0; i < size; i++) {
        out[i] = (float)(x[i] * inv_rms * weight[i]);
    }
}

void softmax(float *x, int size) {
    if (size <= 0) return;

    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        x[i] *= inv_sum;
    }
}

void matmul_f32(float *out, const float *x, const float *w, int n, int d) {
    for (int i = 0; i < d; i++) {
        const float *row = w + (size_t)i * (size_t)n;
        float sum = 0.0f;
        for (int j = 0; j < n; j++) {
            sum += row[j] * x[j];
        }
        out[i] = sum;
    }
}

void rope_apply(float *vec, int n_heads, int head_dim, int pos, float theta, RopeType type) {
    if (!vec || n_heads <= 0 || head_dim <= 0 || head_dim % 2 != 0 || theta <= 0.0f || pos < 0) {
        return;
    }
    if (type != ROPE_NORM && type != ROPE_NEOX) return;

    int half = head_dim / 2;

    // outer loop over frequency pairs to compute sin/cos once across all heads
    for (int j = 0; j < half; j++) {
        float freq = 1.0f / powf(theta, (2.0f * (float)j) / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        int idx0 = (type == ROPE_NORM) ? (2 * j) : j;
        int idx1 = (type == ROPE_NORM) ? (2 * j + 1) : (j + half);

        for (int h = 0; h < n_heads; h++) {
            float *head = vec + (size_t)h * (size_t)head_dim;
            float x0 = head[idx0];
            float x1 = head[idx1];
            head[idx0] = x0 * c - x1 * s;
            head[idx1] = x0 * s + x1 * c;
        }
    }
}

void swiglu(float *hb, const float *hb2, int hidden_dim) {
    for (int i = 0; i < hidden_dim; i++) {
        float z = hb[i];
        float silu = z / (1.0f + expf(-z));
        hb[i] = silu * hb2[i];
    }
}
