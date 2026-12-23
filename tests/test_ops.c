#include "ops.h"
#include "tests/test_framework.h"

#include <math.h>
#include <string.h>

TEST_CASE(test_rmsnorm_basic) {
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float out[4] = {0};
    const float eps = 1e-5f;

    rmsnorm(out, x, w, 4, eps);

    float scale = 1.0f / sqrtf(7.5f + eps);
    float expected[4] = {1.0f * scale, 2.0f * scale, 3.0f * scale, 4.0f * scale};
    ASSERT_ARR_NEAR(out, expected, 4, 1e-6f);
}

TEST_CASE(test_rmsnorm_weighted_inplace) {
    float x[2] = {3.0f, -4.0f};
    const float w[2] = {2.0f, 0.5f};
    const float eps = 1e-5f;

    rmsnorm(x, x, w, 2, eps);

    float scale = 1.0f / sqrtf(12.5f + eps);
    float expected[2] = {3.0f * scale * 2.0f, -4.0f * scale * 0.5f};
    ASSERT_ARR_NEAR(x, expected, 2, 1e-6f);
}

TEST_CASE(test_rmsnorm_zeros) {
    const float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float w[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float out[4] = {99.0f, 99.0f, 99.0f, 99.0f};

    rmsnorm(out, x, w, 4, 1e-5f);

    float expected[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ASSERT_ARR_NEAR(out, expected, 4, 1e-6f);
}

TEST_CASE(test_softmax_basic) {
    float x[3] = {1.0f, 2.0f, 3.0f};
    softmax(x, 3);

    float expected[3] = {0.09003057f, 0.24472847f, 0.66524096f};
    ASSERT_ARR_NEAR(x, expected, 3, 1e-6f);
    ASSERT_NEAR(x[0] + x[1] + x[2], 1.0f, 1e-6f);
}

TEST_CASE(test_softmax_numerical_stability) {
    float big[3] = {1000.0f, 1001.0f, 1002.0f};
    softmax(big, 3);
    float expected_big[3] = {0.09003057f, 0.24472847f, 0.66524096f};
    ASSERT_ARR_NEAR(big, expected_big, 3, 1e-6f);

    float neg[2] = {-1000.0f, -1000.0f};
    softmax(neg, 2);
    float expected_neg[2] = {0.5f, 0.5f};
    ASSERT_ARR_NEAR(neg, expected_neg, 2, 1e-6f);
}

TEST_CASE(test_matmul_f32_small) {
    const float w[6] = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f
    };
    const float x[3] = {10.0f, 20.0f, 30.0f};
    float out[2] = {0};

    matmul_f32(out, x, w, 3, 2);

    float expected[2] = {140.0f, 320.0f};
    ASSERT_ARR_NEAR(out, expected, 2, 1e-5f);
}

TEST_CASE(test_matmul_f32_large_deterministic) {
    const int n = 96;
    const int d = 64;
    float w[64 * 96];
    float x[96];
    float out[64];
    float expected[64];

    for (int j = 0; j < n; j++) {
        x[j] = sinf((float)j * 0.13f);
    }
    for (int i = 0; i < d; i++) {
        double acc = 0.0;
        for (int j = 0; j < n; j++) {
            float val = cosf((float)(i * 31 + j) * 0.07f);
            w[i * n + j] = val;
            acc += (double)val * (double)x[j];
        }
        expected[i] = (float)acc;
    }

    matmul_f32(out, x, w, n, d);
    ASSERT_ARR_NEAR(out, expected, d, 1e-4f);
}

static float dot_f32(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

TEST_CASE(test_rope_pos0_identity) {
    float v_norm[8] = {1.0f, -2.0f, 3.0f, 4.0f, -5.0f, 6.0f, -7.0f, 8.0f};
    float v_neox[8];
    float orig[8];
    memcpy(v_neox, v_norm, sizeof(v_norm));
    memcpy(orig, v_norm, sizeof(v_norm));

    rope_apply(v_norm, 2, 4, 0, 10000.0f, ROPE_NORM);
    rope_apply(v_neox, 2, 4, 0, 10000.0f, ROPE_NEOX);

    ASSERT_ARR_NEAR(v_norm, orig, 8, 1e-6f);
    ASSERT_ARR_NEAR(v_neox, orig, 8, 1e-6f);
}

TEST_CASE(test_rope_norm_exact_and_relative) {
    float v[8] = {1.0f, 0.0f, 0.0f, 1.0f, 2.0f, -1.0f, 0.5f, 1.5f};
    float norm_before = dot_f32(v, v, 8);

    rope_apply(v, 2, 4, 3, 10000.0f, ROPE_NORM);

    float c0 = cosf(3.0f), s0 = sinf(3.0f);
    float c1 = cosf(0.03f), s1 = sinf(0.03f);
    float expected[8] = {
        1.0f * c0 - 0.0f * s0, 1.0f * s0 + 0.0f * c0,
        0.0f * c1 - 1.0f * s1, 0.0f * s1 + 1.0f * c1,
        2.0f * c0 - (-1.0f) * s0, 2.0f * s0 + (-1.0f) * c0,
        0.5f * c1 - 1.5f * s1, 0.5f * s1 + 1.5f * c1
    };
    ASSERT_ARR_NEAR(v, expected, 8, 1e-5f);
    ASSERT_NEAR(dot_f32(v, v, 8), norm_before, 1e-4f);

    // Relative position invariance: <R(m)q, R(n)k> == <R(m-n)q, k>
    float q1[4] = {1.2f, -0.7f, 0.4f, 2.1f};
    float k1[4] = {-0.5f, 1.8f, -1.1f, 0.3f};
    float q2[4], k2[4];
    memcpy(q2, q1, sizeof(q1));
    memcpy(k2, k1, sizeof(k1));

    rope_apply(q1, 1, 4, 17, 10000.0f, ROPE_NORM);
    rope_apply(k1, 1, 4, 5, 10000.0f, ROPE_NORM);
    rope_apply(q2, 1, 4, 12, 10000.0f, ROPE_NORM);

    ASSERT_NEAR(dot_f32(q1, k1, 4), dot_f32(q2, k2, 4), 1e-4f);
}

TEST_CASE(test_rope_neox_exact_and_relative) {
    float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    rope_apply(v, 1, 4, 3, 10000.0f, ROPE_NEOX);

    float c0 = cosf(3.0f), s0 = sinf(3.0f);
    float c1 = cosf(0.03f), s1 = sinf(0.03f);
    float expected[4] = {
        1.0f * c0 - 3.0f * s0,
        2.0f * c1 - 4.0f * s1,
        1.0f * s0 + 3.0f * c0,
        2.0f * s1 + 4.0f * c1
    };
    ASSERT_ARR_NEAR(v, expected, 4, 1e-5f);

    float q1[4] = {0.9f, -1.3f, 1.7f, 0.2f};
    float k1[4] = {1.1f, 0.6f, -0.8f, 1.5f};
    float q2[4], k2[4];
    memcpy(q2, q1, sizeof(q1));
    memcpy(k2, k1, sizeof(k1));

    rope_apply(q1, 1, 4, 21, 10000.0f, ROPE_NEOX);
    rope_apply(k1, 1, 4, 9, 10000.0f, ROPE_NEOX);
    rope_apply(q2, 1, 4, 12, 10000.0f, ROPE_NEOX);

    ASSERT_NEAR(dot_f32(q1, k1, 4), dot_f32(q2, k2, 4), 1e-4f);
}

TEST_CASE(test_swiglu_basic) {
    float hb[4] = {0.0f, 1.0f, -2.0f, 5.0f};
    const float hb2[4] = {10.0f, 2.0f, 3.0f, -1.0f};

    swiglu(hb, hb2, 4);

    float expected[4] = {
        0.0f,
        (1.0f / (1.0f + expf(-1.0f))) * 2.0f,
        (-2.0f / (1.0f + expf(2.0f))) * 3.0f,
        (5.0f / (1.0f + expf(-5.0f))) * (-1.0f)
    };
    ASSERT_ARR_NEAR(hb, expected, 4, 1e-6f);
}

int main(void) {
    printf("=== Running ops tests ===\n");
    RUN_TEST(test_rmsnorm_basic);
    RUN_TEST(test_rmsnorm_weighted_inplace);
    RUN_TEST(test_rmsnorm_zeros);
    RUN_TEST(test_softmax_basic);
    RUN_TEST(test_softmax_numerical_stability);
    RUN_TEST(test_matmul_f32_small);
    RUN_TEST(test_matmul_f32_large_deterministic);
    RUN_TEST(test_rope_pos0_identity);
    RUN_TEST(test_rope_norm_exact_and_relative);
    RUN_TEST(test_rope_neox_exact_and_relative);
    RUN_TEST(test_swiglu_basic);
    TEST_SUMMARY("test_ops");
}
