#ifndef OPS_H
#define OPS_H

typedef enum {
    ROPE_NORM = 0, // Adjacent pairs: (2i, 2i + 1)
    ROPE_NEOX = 1  // Split-half pairs: (i, i + head_dim / 2)
} RopeType;

// Supports in-place execution (out == x).
void rmsnorm(float *out, const float *x, const float *weight, int size, float eps);

// In-place numerically stable softmax.
void softmax(float *x, int size);

// FP32 matrix-vector multiply: w is (d, n) row-major, x is (n,), out is (d,).
void matmul_f32(float *out, const float *x, const float *w, int n, int d);

// In-place RoPE across n_heads contiguous heads of length head_dim.
void rope_apply(float *vec, int n_heads, int head_dim, int pos, float theta, RopeType type);

// In-place SwiGLU: hb[i] = silu(hb[i]) * hb2[i].
void swiglu(float *hb, const float *hb2, int hidden_dim);

#endif // OPS_H
