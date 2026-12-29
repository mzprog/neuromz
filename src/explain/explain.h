/* explain.h — the views of a recorded pass in words (trace, step, the gates and the attention of a text model),
 * shared by the explain files. They write through ex_printf and its kin into the calling thread's view: whole
 * lines go to the caller's nmz_line_fn, so a program and a server print the same lines, and several threads
 * (a server's requests) print at once. */
#ifndef NMZ_EXPLAIN_H
#define NMZ_EXPLAIN_H

#include "internal.h"

#include <stdarg.h>
#include <stdio.h>

typedef nmz_explain_opts print_opts;

/* the texts a view formats for one line (labels of units, padded): a ring of growing buffers, so several can be
 * passed to one ex_printf; how many at once, never how long */
#define NMZ__EX_RING 32

typedef struct nmz__ex_view {
    nmz_explain_opts o;
    nmz_line_fn print;
    void *user;
    char *line; /* the line being written */
    size_t len, cap;
    int oom;
    char *ring[NMZ__EX_RING];
    size_t ring_cap[NMZ__EX_RING];
    int ring_k;
    int64_t *focus;   /* per layer: known, channel, row, column (conv.c), for any number of layers */
    size_t focus_n;   /* layers in focus */
} nmz__ex_view;

/* the calling thread's view: begun with the caller's options and line function, ended (the last partial line
 * sent) when the view is written */
void nmz__ex_begin(nmz__ex_view *v, const nmz_explain_opts *o, nmz_line_fn print, void *user);
nmz_status nmz__ex_end(nmz__ex_view *v);
nmz__ex_view *nmz__ex(void);

void nmz__ex_printf(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
void nmz__ex_putchar(int c);
void nmz__ex_puts(const char *s); /* and a newline, as puts */
void nmz__ex_fputs(const char *s);
#define ex_printf nmz__ex_printf
#define ex_putchar nmz__ex_putchar
#define ex_puts nmz__ex_puts
#define ex_fputs nmz__ex_fputs

/* what the program's flags were: ASCII symbols, the legends */
#define print_is_ascii() (nmz__ex()->o.ascii)
#define cli_explain() (nmz__ex()->o.legend)
const char *nmz__ex_char_label(uint32_t cp, char *buf, size_t n);
#define cli_char_label nmz__ex_char_label
/* a text model's unit as the view shows it (nmz__unit_label in the view's ASCII mode), and the display columns of
 * a label (one per character) */
const char *nmz__ex_unit_label(const nmz__units *u, int id, char *buf, size_t n);
/* the next of the view's ring buffers, of n bytes at least (NULL: no memory, or no view; the view then reports
 * NMZ_ERR_NOMEM) */
char *nmz__ex_ring(size_t n);
/* a unit's label whole (nmz__ex_unit_label, however long its token), in the view's ring ("?" without memory) */
const char *nmz__ex_label(const nmz__units *u, int id);
int nmz__ex_cols(const char *s);
#define unit_label nmz__ex_unit_label
#define ex_cols nmz__ex_cols

/* the views' functions across the explain files (prefixed: none is the program's) */
#define sym nmz__ex_sym
#define fmt_num nmz__ex_fmt_num
#define print_rule nmz__ex_print_rule
#define print_matrix nmz__ex_print_matrix
#define print_matrix_cols nmz__ex_print_matrix_cols
#define update_summary nmz__ex_update_summary
#define fmt_index_shape nmz__ex_fmt_index_shape
#define print_sgd_update nmz__ex_print_sgd_update
#define print_trace_all nmz__ex_print_trace_all
#define pr_focus_reset nmz__ex_focus_reset
#define heat_char nmz__ex_heat_char
#define print_heatmap nmz__ex_print_heatmap
#define pr_normalize nmz__ex_normalize
#define pr_conv_forward nmz__ex_conv_forward
#define pr_conv_backward nmz__ex_conv_backward
#define pr_pool_forward nmz__ex_pool_forward
#define pr_pool_backward nmz__ex_pool_backward
#define pr_flatten nmz__ex_flatten
#define pr_dropout nmz__ex_dropout
#define is_map nmz__ex_is_map
#define pr_act_map_forward nmz__ex_act_map_forward
#define pr_act_map_backward nmz__ex_act_map_backward
#define fmt_index nmz__ex_fmt_index
#define pr_adam_header nmz__ex_adam_header
#define pr_adam_update nmz__ex_adam_update
#define seq_is_recurrent_type nmz__ex_is_recurrent_type
#define print_seq_trace nmz__ex_print_seq_trace
#define print_update_section nmz__ex_print_update_section
#define attn_put_char nmz__ex_attn_put_char
#define attn_line_start nmz__ex_attn_line_start
#define attn_stats_print nmz__ex_attn_stats_print
#define attn_heatmap nmz__ex_attn_heatmap
#define print_attn_trace nmz__ex_print_attn_trace

const char *sym(const char *utf8, const char *ascii);
const char *fmt_num(char *buf, size_t n, double v);
void print_rule(void);
void print_matrix(const char *title, const nmz_tensor *t, int64_t max_rows);
void print_matrix_cols(const char *title, const nmz_tensor *t, int64_t max_rows, int64_t max_cols);
/* a weight's update table: its rows (kept: the recorder's, else chosen in own; NULL: out of memory), an item's value
 * at row r, the line over the table */
const nmz__trace_rows *nmz__ex_update_rows(const nmz_trace_event *ev, const nmz__trace_rows *kept, const print_opts *o,
                                           nmz__trace_rows *own);
double nmz__ex_row_value(const nmz_tensor *t, const nmz__trace_rows *rs, size_t r);
void update_summary(const nmz__trace_rows *rs);
void print_sgd_update(const nmz_trace_event *ev, const nmz__trace_rows *kept, const print_opts *o);
void print_trace_all(const nmz_trace_recorder *rec, const print_opts *o, int applied);
void pr_focus_reset(void);
char heat_char(double v, double lo, double hi);
void print_heatmap(const float *v, int64_t h, int64_t w, int64_t stride_row, const char *indent, int cell);
void pr_normalize(const nmz_trace_event *ev, const print_opts *o);
void pr_conv_forward(const nmz_trace_event *ev, const print_opts *o);
void pr_conv_backward(const nmz_trace_event *ev, const print_opts *o);
void pr_pool_forward(const nmz_trace_event *ev, const print_opts *o);
void pr_pool_backward(const nmz_trace_event *ev, const print_opts *o);
void pr_flatten(const nmz_trace_event *ev, int backward);
void pr_dropout(const nmz_trace_event *ev, int backward);
int is_map(const nmz_tensor *t);
void pr_act_map_forward(const nmz_trace_event *ev, const print_opts *o);
void pr_act_map_backward(const nmz_trace_event *ev, const print_opts *o);
void fmt_index(char *buf, size_t n, const nmz_tensor *t, size_t e);
void fmt_index_shape(char *buf, size_t n, int rank, const int64_t *shape, size_t e);
void pr_adam_header(const nmz_trace_event *ev);
void pr_adam_update(const nmz_trace_event *ev, const nmz__trace_rows *kept, const print_opts *o);
int seq_is_recurrent_type(const char *type);
void print_seq_trace(const nmz_trace_recorder *rec, const nmz__units *u, const print_opts *o, int applied, int unit,
                     int layer, const nmz_survival *sv);
void print_update_section(const nmz_trace_recorder *rec, const print_opts *o, int applied);
/* a unit in one display column (a character; a token's first character), whole (a token's text), and in a cell of
 * attn_cell(u) columns (a token cut to it) */
void attn_put_char(const nmz__units *u, int id);
void attn_line_start(void);
void attn_stats_print(const nmz_attn_stats *ap, const nmz_net *net);
void attn_heatmap(const nmz_tensor *w, int64_t b, int h, const int *ids, const nmz__units *u, int64_t from, int64_t to);
void print_attn_trace(const nmz_trace_recorder *rec, const nmz__units *u, const print_opts *o, int64_t pos, int attn_n,
                      int head, const double *grad_e, const nmz_net *net);

/* keep.c: what a view reads of a recorded pass, as a recorder's filter (nmz__trace_recorder_filter): the trace view
 * of a model of samples (every event), of a recurrent text model, of a Transformer, or the views' pass of a text
 * model (nmz_net_trace_pass) */
enum { NMZ__VIEW_ALL, NMZ__VIEW_SEQ, NMZ__VIEW_ATTN, NMZ__VIEW_PASS };
typedef struct nmz__view_keep {
    int kind, full, attn_n, layer; /* the view and its choices (--full, the attention layer from 1, a layer's index) */
    int recurrent;                 /* the recurrent layer followed (layer < 0: the first one, once met) */
    int attn_layer, attn_seen;     /* the attention layers met so far */
} nmz__view_keep;
int nmz__view_kind(const nmz_net *net);
/* kind < 0: the net's trace view; o, seq NULL: the defaults */
nmz__view_keep nmz__view_keep_make(const nmz_net *net, int kind, const nmz_explain_opts *o, const nmz_explain_seq *seq);
int nmz__view_keep_fn(void *state, const nmz_trace_event *ev, unsigned char *keep, nmz__trace_rows *rows);

#endif
