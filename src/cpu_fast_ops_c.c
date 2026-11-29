/* cpu_fast_ops_c.c — the kernels of cpu_fast_ops.h, compiled for any CPU (DESIGN decision 208) */
#include "internal.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define FAST(x) x##_c

#include "cpu_fast_ops.h"

