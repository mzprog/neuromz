/* table_internal.h — private to the table sources (table.c, csv.c, nmzd.c):
 * the table itself and the helpers they share. */
#ifndef NMZ_TABLE_INTERNAL_H
#define NMZ_TABLE_INTERNAL_H

#include "internal.h"

#include <stdlib.h>
#include <string.h>

/* no fixed counts: a table's columns, a column's classes, a .nmzd string's length and its sections are bounded by
 * memory (and a .nmzd file by its own bytes) since 2.3.0 */

struct nmz_table {
    int64_t rows, cols; /* rows include an undecided first row */
    float *v;         /* rows × cols; label columns hold class ids; NaN where row 0 is no number */
    double **v64;     /* cols: the column's values in double precision (rows), or NULL */
    int undecided;    /* row 0 is a CSV's first row, maybe a header */
    char **names;     /* cols: the names, when decided (else computed per selection) */
    char **row0;      /* undecided: row 0's texts */
    int *nclass;      /* cols: classes (0 = a numeric column) */
    char ***classes;  /* cols × nclass names, in the order of their ids */
    int64_t *bad_line; /* cols: the first field that is no number (rows >= 1 when undecided), 0 = none */
    char **bad_text;  /* its text */
    int64_t *empty_line; /* label columns: the first empty label, 0 = none */
    unsigned char *digits; /* cols: the most significant digits a number of the column was written with (CSV) */
    int64_t *line;    /* rows: CSV line numbers, or NULL */
    int64_t broken_line; /* a CSV row with another number of fields (its line), 0 = none: */
    int64_t broken_n; /* reported when a dataset is made, after the checks the loader makes first */
    char *path;
};

static inline void free_strs(char **v, int64_t n) {
    int64_t i;
    if (!v) return;
    for (i = 0; i < n; i++) free(v[i]);
    free(v);
}

static inline int class_of(char **names, int n, const char *s) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(names[i], s)) return i;
    return -1;
}

/* 1 = row 0's field of column c is a number (the loader's test, on its text) */
static inline int row0_number(const nmz_table *t, int64_t c) {
    float tmp;
    return nmz__csv_number(t->row0[c], &tmp);
}

/* 1 = row 0's field of column c is a number or a missing one (empty, nan: NaN): data, not a label */
static inline int row0_value(const nmz_table *t, int64_t c) {
    float tmp;
    return nmz__csv_value(t->row0[c], &tmp);
}

/* the per-column arrays, all zero (table.c) */
nmz_status nmz__table_alloc(nmz_table **out, int64_t rows, int64_t cols, const char *path);
/* a CSV file as a table (csv.c) */
nmz_status nmz__table_load_csv(nmz_table **out, const char *path, const nmz_table_opts *o);
/* the class order with row 0 as data: first appearance, row 0 first.
 * map[old id] = new id; *first0 = row 0's new id (or -1 if it is new and
 * must be added: then it is id 0 and every old id moves up by one). */
nmz_status nmz__table_remap_with_row0(const nmz_table *t, int64_t c, int *map, char ***names, int *n_out);

#endif
