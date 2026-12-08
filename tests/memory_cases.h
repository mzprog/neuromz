/* memory_cases.h — the models whose training memory the tests compare with
 * nmz_net_train_memory: every family (dense, convolutional, LSTM, GRU,
 * attention, a Llama-family decoder, a series model), small and large, with
 * two batches of data each. Shared by the CPU test (test_memory.c) and the
 * GPU test (test_gpu.c). */
#ifndef NMZ_MEMORY_CASES_H
#define NMZ_MEMORY_CASES_H

#include "neuromz.h"

typedef struct mem_case {
    char label[32];
    nmz_net *net;
    nmz_dataset *ds;
    nmz_train_opts o; /* one epoch, no validation */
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

#endif
