/* cpu_fast_ops_c.c — the kernels of cpu_fast_ops.h for any CPU: v8 is eight floats and loops (DESIGN decisions 208, 217) */
#include "internal.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define FAST(x) x##_c

#include "cpu_fast_ops.h"

