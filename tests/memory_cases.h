/* memory_cases.h — the models whose training memory the tests compare with
 * nmz_net_train_memory: every family (dense, convolutional, LSTM, GRU,
 * attention, a Llama-family decoder, a series model), small and large (the
 * small ones alone under the sanitizers), with two batches of data each. Shared by the CPU test (test_memory.c) and the
 * GPU test (test_gpu.c). */
#ifndef NMZ_MEMORY_CASES_H
#define NMZ_MEMORY_CASES_H

#include "neuromz.h"

typedef struct mem_case {
    char label[32];
    nmz_net *net;
    nmz_dataset *ds;
    nmz_train_opts o; /* one epoch, no validation */
    int steps;        /* a sequence's steps in one pass of the views */
} mem_case;

int mem_case_count(void);
/* case i built on the backend selected now; 0 = made */
int mem_case_make(int i, mem_case *c);
void mem_case_free(mem_case *c);
/* the training run; *est = what training needs beyond what the net holds, worked out before it as the run
 * checks it (nmz_net_train_memory for data sets of this size), *real = the most memory the run held beyond
 * what it held before (host: the library's allocator; device: its device bytes and workspaces) */
nmz_status mem_case_train(mem_case *c, int device, size_t *est, size_t *real);
/* the bytes of the data set on a device (its inputs, targets and order), which a run keeps there when it fits:
 * not part of what training needs */
size_t mem_case_data(const mem_case *c);

/* the passes behind the views, each on one sample of a case (a text model's: a text of `steps` units): the
 * attention and gate statistics (show attention, show gates), a comparison's survival (compare), a printed trace,
 * a step, a gradient check */
typedef enum mem_pass {
    MEM_ATTENTION,
    MEM_GATES,
    MEM_COMPARE,
    MEM_TRACE,
    MEM_STEP,
    MEM_GRADCHECK,
    MEM_PASSES
} mem_pass;
const char *mem_pass_name(mem_pass k);
/* the cases of the passes: the training cases, then SmolLM's and GPT-2's shapes (two blocks each), then the
 * models NMZ_MEMORY_MODELS names (files, separated by ';') */
int mem_pass_case_count(void);
int mem_pass_case_make(int i, mem_case *c);
/* 1 when the case has the view (attention: an attention layer; gates: an LSTM or GRU; compare: a text model with
 * either; a gradient check: a model of at most 100,000 weights, for its time) */
int mem_case_has_pass(const mem_case *c, mem_pass k);
/* the pass on a model that has run nothing yet (device 1: on the selected device); est and real: [0] the host's
 * bytes, [1] the device's, as mem_case_train counts them */
nmz_status mem_case_pass(mem_case *c, mem_pass k, int device, size_t est[2], size_t real[2]);

#endif
