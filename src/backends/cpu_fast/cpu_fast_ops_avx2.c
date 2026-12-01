/* cpu_fast_ops_avx2.c — the kernels of cpu_fast_ops.h with AVX2 intrinsics (this file gets -mavx2 -mfma, or
 * /arch:AVX2; used only on a CPU that has them) (DESIGN decisions 208, 217) */
#include "internal.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define FAST(x) x##_avx2
#if defined(__AVX2__)
#define NMZ_FAST_V8_AVX2 1 /* v8 is a __m256 and its operations AVX2 intrinsics */
#include "cpu_fast_ops.h"
#else
/* no AVX2 build here: the portable table stands in (cpu_fast.c never picks it then) */
const nmz_fast_ops nmz__fast_ops_table_avx2 = {0};
#endif
