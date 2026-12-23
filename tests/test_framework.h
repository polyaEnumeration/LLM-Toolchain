#ifndef TEST_FRAMEWORK_H
#define TEST_FRAMEWORK_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int tf_tests_run = 0;
static int tf_tests_failed = 0;
static int tf_current_failed = 0;

#define TEST_CASE(name) static void name(void)

#define RUN_TEST(fn)                                                           \
    do {                                                                       \
        tf_tests_run++;                                                        \
        tf_current_failed = 0;                                                 \
        fn();                                                                  \
        if (tf_current_failed == 0) {                                          \
            printf("  [PASS] %s\n", #fn);                                      \
        } else {                                                               \
            tf_tests_failed++;                                                 \
            printf("  [FAIL] %s\n", #fn);                                      \
        }                                                                      \
    } while (0)

#define ASSERT_TRUE(cond)                                                      \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "    %s:%d: ASSERT_TRUE failed: %s\n",             \
                    __FILE__, __LINE__, #cond);                                \
            tf_current_failed = 1;                                             \
            return;                                                            \
        }                                                                      \
    } while (0)

#define ASSERT_EQ_INT(actual, expected)                                        \
    do {                                                                       \
        long long _a = (long long)(actual);                                    \
        long long _e = (long long)(expected);                                  \
        if (_a != _e) {                                                        \
            fprintf(stderr, "    %s:%d: expected %lld, got %lld\n",            \
                    __FILE__, __LINE__, _e, _a);                               \
            tf_current_failed = 1;                                             \
            return;                                                            \
        }                                                                      \
    } while (0)

#define ASSERT_NEAR(actual, expected, tol)                                     \
    do {                                                                       \
        double _a = (double)(actual);                                          \
        double _e = (double)(expected);                                        \
        double _t = (double)(tol);                                             \
        if (isnan(_a) || isinf(_a) || fabs(_a - _e) > _t) {                    \
            fprintf(stderr,                                                    \
                    "    %s:%d: expected %.7f, got %.7f (diff=%.2e > %.2e)\n", \
                    __FILE__, __LINE__, _e, _a, fabs(_a - _e), _t);            \
            tf_current_failed = 1;                                             \
            return;                                                            \
        }                                                                      \
    } while (0)

#define ASSERT_ARR_NEAR(actual, expected, len, tol)                            \
    do {                                                                       \
        double _max_err = 0.0;                                                 \
        int _worst_idx = -1;                                                   \
        for (int _i = 0; _i < (len); _i++) {                                   \
            double _a = (double)(actual)[_i];                                  \
            double _e = (double)(expected)[_i];                                \
            if (isnan(_a) || isinf(_a)) {                                      \
                fprintf(stderr, "    %s:%d: NaN/Inf at index %d\n",            \
                        __FILE__, __LINE__, _i);                               \
                tf_current_failed = 1;                                         \
                return;                                                        \
            }                                                                  \
            double _err = fabs(_a - _e);                                       \
            if (_err > _max_err) {                                             \
                _max_err = _err;                                               \
                _worst_idx = _i;                                               \
            }                                                                  \
        }                                                                      \
        if (_max_err > (double)(tol)) {                                        \
            fprintf(stderr,                                                    \
                    "    %s:%d: max_err=%.2e > tol=%.2e at idx=%d "            \
                    "(expected %.7f, got %.7f)\n",                             \
                    __FILE__, __LINE__, _max_err, (double)(tol), _worst_idx,   \
                    (double)(expected)[_worst_idx],                            \
                    (double)(actual)[_worst_idx]);                             \
            tf_current_failed = 1;                                             \
            return;                                                            \
        }                                                                      \
    } while (0)

#define TEST_SUMMARY(suite_name)                                               \
    do {                                                                       \
        printf("=== %s: %d/%d passed ===\n",                                   \
               (suite_name), tf_tests_run - tf_tests_failed, tf_tests_run);    \
        return tf_tests_failed == 0 ? 0 : 1;                                   \
    } while (0)

#endif // TEST_FRAMEWORK_H
