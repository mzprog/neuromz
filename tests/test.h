/* test.h — a deliberately tiny test harness (no dependencies). */
#ifndef NMZ_TEST_H
#define NMZ_TEST_H

#include <inttypes.h> /* PRId64, for the 64-bit sizes the tests print */
#include <math.h>
#include <stdio.h>

#include "neuromz.h"

extern int g_checks, g_failures;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        g_checks++;                                                                       \
        if (!(cond)) {                                                                    \
            g_failures++;                                                                 \
            fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
        }                                                                                 \
    } while (0)

#define CHECK_MSG(cond, ...)                                                              \
    do {                                                                                  \
        g_checks++;                                                                       \
        if (!(cond)) {                                                                    \
            g_failures++;                                                                 \
            fprintf(stderr, "  FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);             \
            fprintf(stderr, __VA_ARGS__);                                                 \
            fputc('\n', stderr);                                                          \
        }                                                                                 \
    } while (0)

#define CHECK_OK(expr)                                                                    \
    do {                                                                                  \
        nmz_status s_ = (expr);                                                           \
        g_checks++;                                                                       \
        if (s_ != NMZ_OK) {                                                               \
            g_failures++;                                                                 \
            fprintf(stderr, "  FAIL %s:%d: %s -> %s (%s)\n", __FILE__, __LINE__, #expr,   \
                    nmz_status_str(s_), nmz_last_error());                                \
        }                                                                                 \
    } while (0)

#define CHECK_STATUS(expr, want)                                                          \
    do {                                                                                  \
        nmz_status s_ = (expr);                                                           \
        g_checks++;                                                                       \
        if (s_ != (want)) {                                                               \
            g_failures++;                                                                 \
            fprintf(stderr, "  FAIL %s:%d: %s -> %s, expected %s\n", __FILE__, __LINE__,  \
                    #expr, nmz_status_str(s_), nmz_status_str(want));                     \
        }                                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                             \
    CHECK_MSG(fabs((double)(a) - (double)(b)) <= (tol), "%.9g vs %.9g (tol %g)",          \
              (double)(a), (double)(b), (double)(tol))

/* 1 in a build with AddressSanitizer (NMZ_SANITIZE): the heaviest tests run their small models only there, every
 * model in the other builds */
#if defined(__SANITIZE_ADDRESS__)
#define TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TEST_SANITIZED 1
#endif
#endif
#ifndef TEST_SANITIZED
#define TEST_SANITIZED 0
#endif

typedef void (*test_fn)(void);

/* Each test file exposes a table of tests. */
typedef struct test_case {
    const char *name;
    test_fn fn;
} test_case;

extern const test_case core_tests[];
extern const test_case math_tests[];
extern const test_case train_tests[];
extern const test_case io_tests[];
extern const test_case layer_tests[];
extern const test_case decoder_tests[];
extern const test_case optim_tests[];
extern const test_case text_tests[];
extern const test_case seq_tests[];
extern const test_case gated_tests[];
extern const test_case transformer_tests[];
extern const test_case backend_tests[];
extern const test_case thread_tests[];
extern const test_case model_tests[];
extern const test_case memory_tests[];
extern const test_case bpe_tests[];
extern const test_case bpe_review_tests[];
extern const test_case next_units_tests[];
extern const test_case gpt2_tests[];
extern const test_case table_tests[];
extern const test_case cpu_fast_tests[];
extern const test_case parts_tests[];
extern const test_case one_epoch_tests[];
extern const test_case gpu_memory_tests[];
extern const test_case checkpoint_tests[];
extern const test_case predict_tests[];
extern const test_case loss_tests[];
extern const test_case ts_layer_tests[];
extern const test_case join_tests[];
extern const test_case diffusion_tests[];
extern const test_case limits_tests[];
extern const test_case limits_io_tests[];
extern const test_case limits_text_tests[];
extern const test_case formats64_tests[];
extern const test_case explore_tests[];
extern const test_case collection_tests[];

/* test_limits.c: fn(arg) in a child process whose address space may grow by `extra` bytes past this one's: 1 when it
 * returned non-zero, 0 when it returned 0 or died, -1 when the case cannot run here (AddressSanitizer, not Linux) */
int test_limited(size_t extra, int (*fn)(void *), void *arg);

/* run fn(args[i]) for i < n, each in its own thread; wait for all (1 = ok) */
typedef void (*test_thread_fn)(void *arg);
int test_run_threads(int n, test_thread_fn fn, void **args);

/* Create a scratch directory (test_threads_util.c); 1 = it exists now. */
int test_mkdir(const char *path);
/* Scratch file path inside the build directory. */
const char *test_path(const char *name);
/* A long generation, timed (test_long_gen.c): a decoder of 4 blocks (6 query heads of 32 over 2 key | value heads,
 * SwiGLU, rotary positions up to 1024) with weights at random over the characters of a short text (NULL: it could
 * not be made), its options (greedy, `length` characters after "the cat ", its cache growing to length + 8
 * positions: TEST_LONG_LEN on the CPU, TEST_LONG_GPU_LEN on the GPU), and up to TEST_LONG_RUNS timed generations
 * (the same text each time, *text the first; *runs: how many ran) until one's shortest step among its last
 * TEST_LONG_WIN tokens takes at most `limit` times the shortest among its first (after the first token, which
 * includes the prime): the least such ratio, *start and *end its two steps. */
enum { TEST_LONG_LEN = 200, TEST_LONG_GPU_LEN = 992, TEST_LONG_WIN = 32, TEST_LONG_RUNS = 3 };
nmz_net *test_long_decoder(void);
nmz_gen_opts test_long_opts(int64_t length);
/* a long prompt: TEST_PROMPT_LEN characters of the decoder's text (more than a block of the cache's 512 positions),
 * then TEST_PROMPT_GEN greedy characters; free the prime */
enum { TEST_PROMPT_LEN = 600, TEST_PROMPT_GEN = 12 };
nmz_gen_opts test_prompt_opts(void);
double test_long_timing(nmz_net *net, int64_t length, double limit, char **text, double *start, double *end,
                        int *runs);

/* Print an informational line (shown in the test log). */
void test_note(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;

#endif
