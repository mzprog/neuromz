/* cpu_fast_ops_avx2.c — the kernels of cpu_fast_ops.h, compiled for AVX2 + FMA (this file gets -mavx2 -mfma; used only on a CPU that has them) (DESIGN decision 208) */
#include "internal.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define FAST(x) x##_avx2
#if defined(__AVX2__) || defined(NMZ_FAST_OPS_ANY)
#include "cpu_fast_ops.h"
#else
/* no AVX2 build here: the portable table stands in (cpu_fast.c never picks it then) */
const nmz_fast_ops nmz__fast_ops_table_avx2 = {0};
#endif
