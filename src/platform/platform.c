/* platform.c — the library's portability layer (DESIGN decision 173), the
 * only file with operating-system code:
 *   - file names are UTF-8 on every system; on Windows the C runtime's
 *     narrow functions use the ANSI code page, so names are converted to
 *     UTF-16 for _wfopen and its kin (decision 113);
 *   - the process-wide lock of the backend registry and selection (an SRW
 *     lock on Windows, a pthread mutex elsewhere; decision 158);
 *   - with the CUDA backend, loading a CUDA library at run time (cuBLAS:
 *     LoadLibrary on Windows, dlopen elsewhere), so that a CUDA build
 *     starts on a machine without the library.
 *   - seeking in files larger than 2 GiB (_fseeki64 / fseeko).
 * Everything else in the library is plain C11. */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L /* fseeko, ftello under strict C11 */
#define _FILE_OFFSET_BITS 64    /* 64-bit offsets on 32-bit systems too */
#endif
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wchar.h>
#else
#include <pthread.h>
#if defined(NMZ_HAVE_CUDA)
#include <dlfcn.h>
#endif
#endif

#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------ file names */

#if defined(_WIN32)
/* UTF-8 → UTF-16 with the library's own decoder */
static wchar_t *widen(const char *s) {
    uint32_t *cps = NULL;
    size_t n = 0, i, k = 0;
    wchar_t *w;
    if (nmz_utf8_decode(s, strlen(s), &cps, &n, NULL) != NMZ_OK) return NULL;
    w = malloc((2 * n + 1) * sizeof *w);
    for (i = 0; w && i < n; i++) {
        uint32_t c = cps[i];
        if (c >= 0x10000u) { /* surrogate pair */
            c -= 0x10000u;
            w[k++] = (wchar_t)(0xD800u + (c >> 10));
            w[k++] = (wchar_t)(0xDC00u + (c & 0x3FFu));
        } else {
            w[k++] = (wchar_t)c;
        }
    }
    if (w) w[k] = 0;
    free(cps);
    return w;
}
#endif

FILE *nmz__fopen(const char *path, const char *mode) {
#if defined(_WIN32)
    wchar_t *wp = widen(path), *wm = widen(mode);
    FILE *f = wp && wm ? _wfopen(wp, wm) : NULL;
    free(wp);
    free(wm);
    return f;
#else
    return fopen(path, mode);
#endif
}

int nmz__remove(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = widen(path);
    int r = wp ? _wremove(wp) : -1;
    free(wp);
    return r;
#else
    return remove(path);
#endif
}

int nmz__rename(const char *from, const char *to) {
#if defined(_WIN32)
    wchar_t *a = widen(from), *b = widen(to);
    int r = a && b ? _wrename(a, b) : -1;
    free(a);
    free(b);
    return r;
#else
    return rename(from, to);
#endif
}

/* ------------------------------------------------------ large file offsets */

int nmz__fseek64(FILE *f, int64_t off, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, off, whence);
#else
    return fseeko(f, (off_t)off, whence);
#endif
}

int64_t nmz__ftell64(FILE *f) {
#if defined(_WIN32)
    return _ftelli64(f);
#else
    return (int64_t)ftello(f);
#endif
}

/* -------------------------------------------------------- the global lock */

#if defined(_WIN32)
static SRWLOCK g_lock = SRWLOCK_INIT;
void nmz__lock(void) { AcquireSRWLockExclusive(&g_lock); }
void nmz__unlock(void) { ReleaseSRWLockExclusive(&g_lock); }
#else
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
void nmz__lock(void) { pthread_mutex_lock(&g_lock); }
void nmz__unlock(void) { pthread_mutex_unlock(&g_lock); }
#endif

/* -------------------------------------------------- CUDA libraries at run time */

#if defined(NMZ_HAVE_CUDA)
const char *nmz__cuda_lib_file(const char *stem, int major, char *out, size_t n) {
#if defined(_WIN32)
    snprintf(out, n, "%s64_%d.dll", stem, major); /* cublas64_13.dll */
#else
    snprintf(out, n, "lib%s.so.%d", stem, major); /* libcublas.so.13 */
#endif
    return out;
}

void *nmz__cuda_lib_open(const char *file) {
#if defined(_WIN32)
    HMODULE h = LoadLibraryA(file);
    if (!h) { /* next to the toolkit's DLLs, with their dependencies (cublasLt) */
        char path[1024];
        const char *cp = getenv("CUDA_PATH");
        const char *subs[2] = {"\\bin\\x64\\", "\\bin\\"};
        int i;
        for (i = 0; !h && cp && i < 2; i++) {
            snprintf(path, sizeof path, "%s%s%s", cp, subs[i], file);
            h = LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
    }
    return (void *)h;
#else
    void *h = dlopen(file, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        char path[512];
        snprintf(path, sizeof path, "/usr/local/cuda/lib64/%s", file);
        h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    }
    return h;
#endif
}

/* a library in a directory (cuDNN, decision 210), or by the system's search (dir NULL or ""). On
 * Windows the directory goes first in this process's PATH too: cudnn64_9.dll loads its parts
 * (cudnn_cnn64_9.dll, ...) by name when it first needs them, and finds them there. */
void *nmz__cuda_lib_open_in(const char *dir, const char *file) {
    char path[1200];
    if (!dir || !dir[0]) return nmz__cuda_lib_open(file);
    if (snprintf(path, sizeof path, "%s/%s", dir, file) >= (int)sizeof path) return NULL;
#if defined(_WIN32)
    {
        wchar_t *wd = widen(dir), *wp = widen(path), *old;
        HMODULE h = NULL;
        DWORD n;
        if (wd && wp) {
            n = GetEnvironmentVariableW(L"PATH", NULL, 0);
            old = malloc(((size_t)n + 1) * sizeof *old);
            if (old) {
                size_t ld = wcslen(wd);
                wchar_t *nw;
                old[0] = 0;
                if (n) GetEnvironmentVariableW(L"PATH", old, n);
                nw = malloc((ld + wcslen(old) + 2) * sizeof *nw);
                if (nw) {
                    memcpy(nw, wd, ld * sizeof *nw);
                    nw[ld] = L';';
                    memcpy(nw + ld + 1, old, (wcslen(old) + 1) * sizeof *nw);
                    SetEnvironmentVariableW(L"PATH", nw);
                    free(nw);
                }
                free(old);
            }
            h = LoadLibraryExW(wp, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
        free(wd);
        free(wp);
        return (void *)h;
    }
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

/* an environment variable's value in UTF-8 ("" when unset): Windows' getenv gives the ANSI code page's bytes */
const char *nmz__env_utf8(const char *name, char *buf, size_t n) {
#if defined(_WIN32)
    wchar_t *wn = widen(name), *v;
    buf[0] = '\0';
    v = wn ? _wgetenv(wn) : NULL;
    if (v && WideCharToMultiByte(CP_UTF8, 0, v, -1, buf, (int)n, NULL, NULL) <= 0) buf[0] = '\0';
    free(wn);
#else
    const char *v = getenv(name);
    snprintf(buf, n, "%s", v ? v : "");
#endif
    return buf;
}

void *nmz__cuda_lib_symbol(void *lib, const char *name) {
#if defined(_WIN32)
    return (void *)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}
#endif
