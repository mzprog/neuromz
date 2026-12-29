/* golden_models.h — the models and tables of tests/data/pre5b, built as the library at f562ff6 built them
 * (golden_models.c) */
#ifndef NMZ_GOLDEN_MODELS_H
#define NMZ_GOLDEN_MODELS_H

#include <stddef.h>

#include "neuromz.h"

/* model i built, trained a little and saved into dir (its files' names appended to list, one a line) */
int golden_model_count(void);
const char *golden_model_name(int i);
nmz_status golden_model_write(int i, const char *dir, char *list, size_t ln);
/* table i saved into dir as .nmzd */
int golden_table_count(void);
const char *golden_table_name(int i);
nmz_status golden_table_write(int i, const char *dir, char *list, size_t ln);

#endif
