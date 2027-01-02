/* platform.c — the library's portability layer, the
 * only file with operating-system code:
 *   - file names are UTF-8 on every system; on Windows the C runtime's
 *     narrow functions use the ANSI code page, so names are converted to
 *     UTF-16 for _wfopen and its kin;
 *   - the process-wide lock of the backend registry and selection (an SRW
 *     lock on Windows, a pthread mutex elsewhere);
 *   - with the CUDA backend, loading a CUDA library at run time (cuBLAS:
 *     LoadLibrary on Windows, dlopen elsewhere), so that a CUDA build
 *     starts on a machine without the library.
 *   - seeking in files larger than 2 GiB (_fseeki64 / fseeko);
 *   - the memory available now (MemAvailable, the available physical memory).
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
#include <io.h> /* _commit, _chsize_s */
#else
#include <dlfcn.h> /* the CUDA module and the CUDA libraries, loaded at run time */
#if defined(__APPLE__)
#include <mach-o/dyld.h> /* _NSGetExecutablePath: macOS has no /proc/self/exe */
#include <mach/mach.h>   /* host_statistics64: the memory available */
#include <stdint.h>
#endif
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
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

#if defined(_WIN32)
/* a wide text as UTF-8, malloc'd (NULL: no memory, or not convertible) */
static char *narrow_dup(const wchar_t *w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    char *out = n > 0 ? malloc((size_t)n) : NULL;
    if (out && WideCharToMultiByte(CP_UTF8, 0, w, -1, out, n, NULL, NULL) <= 0) {
        free(out);
        out = NULL;
    }
    return out;
}
#else
/* the current folder, malloc'd whatever its length (NULL: unknown, or no memory) */
static char *cwd_dup(void) {
    size_t n = 256;
    for (;;) {
        char *buf = malloc(n);
        if (!buf) return NULL;
        if (getcwd(buf, n)) return buf;
        free(buf);
        if (errno != ERANGE || n > SIZE_MAX / 2) return NULL;
        n *= 2;
    }
}
#endif

/* the absolute form of path, for messages: the current folder joined to a relative path, not resolved further (the
 * file may not exist); path itself when the folder is unknown. Whole: malloc'd, NULL when there is no memory for it
 * (the caller shows path itself) */
char *nmz__abspath_dup(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = widen(path), *full;
    DWORD k = wp ? GetFullPathNameW(wp, 0, NULL, NULL) : 0;
    char *out = NULL;
    full = k ? malloc((size_t)k * sizeof *full) : NULL;
    if (full) {
        DWORD got = GetFullPathNameW(wp, k, full, NULL);
        if (got > 0 && got < k) out = narrow_dup(full);
        free(full);
    }
    free(wp);
    return out ? out : nmz__strdup(path);
#else
    char *cwd;
    const char *rel;
    char *out;
    if (path[0] == '/') return nmz__strdup(path);
    cwd = cwd_dup();
    if (!cwd) return nmz__strdup(path);
    rel = path[0] == '.' && path[1] == '/' ? path + 2 : path;
    out = nmz__aprintf("%s/%s", strcmp(cwd, "/") ? cwd : "", rel);
    free(cwd);
    return out;
#endif
}

/* a file that cannot be opened (err: its errno): "no file /abs/path", or "cannot open /abs/path: why" */
nmz_status nmz__open_fail(const char *path, int err) {
    const char *p = path ? path : "(null)";
    char *abs = nmz__abspath_dup(p);
    nmz_status s = err == ENOENT ? nmz__fail(NMZ_ERR_IO, "no file %s", abs ? abs : p)
                                 : nmz__fail(NMZ_ERR_IO, "cannot open %s: %s", abs ? abs : p, strerror(err));
    free(abs);
    return s;
}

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
    /* (2.3.0's round 6d) over an existing file in one step, as rename() does on POSIX: _wrename refuses it, and the
     * callers' fallback (remove the old, then rename) left a moment with no file at all */
    wchar_t *a = widen(from), *b = widen(to);
    int r = a && b && MoveFileExW(a, b, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : -1;
    if (r) errno = EACCES;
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

/* ------------------------------------------------ an object's own lock (2.3.0, round 6d: a collection's readers) */

#if defined(_WIN32)
struct nmz__mutex {
    SRWLOCK l;
};
nmz__mutex *nmz__mutex_new(void) {
    nmz__mutex *m = malloc(sizeof *m);
    if (m) InitializeSRWLock(&m->l);
    return m;
}
void nmz__mutex_free(nmz__mutex *m) { free(m); }
void nmz__mutex_lock(nmz__mutex *m) { AcquireSRWLockExclusive(&m->l); }
void nmz__mutex_unlock(nmz__mutex *m) { ReleaseSRWLockExclusive(&m->l); }
#else
struct nmz__mutex {
    pthread_mutex_t l;
};
nmz__mutex *nmz__mutex_new(void) {
    nmz__mutex *m = malloc(sizeof *m);
    if (m && pthread_mutex_init(&m->l, NULL) != 0) {
        free(m);
        m = NULL;
    }
    return m;
}
void nmz__mutex_free(nmz__mutex *m) {
    if (!m) return;
    pthread_mutex_destroy(&m->l);
    free(m);
}
void nmz__mutex_lock(nmz__mutex *m) { pthread_mutex_lock(&m->l); }
void nmz__mutex_unlock(nmz__mutex *m) { pthread_mutex_unlock(&m->l); }
#endif

/* what f wrote on the disk (its buffer flushed, then the system's): 0 = done */
int nmz__fsync(FILE *f) {
    if (fflush(f) != 0) return -1;
#if defined(_WIN32)
    return _commit(_fileno(f)) == 0 ? 0 : -1;
#else
    return fsync(fileno(f)) == 0 ? 0 : -1;
#endif
}

/* f's file cut to len bytes (its buffer flushed first): 0 = done */
int nmz__ftruncate(FILE *f, int64_t len) {
    if (fflush(f) != 0) return -1;
#if defined(_WIN32)
    return _chsize_s(_fileno(f), len) == 0 ? 0 : -1;
#else
    return ftruncate(fileno(f), (off_t)len) == 0 ? 0 : -1;
#endif
}

/* ------------------------------------------------- a thread's own text */

/* The calling thread's last-error text: whatever its length, freed when the thread ends (a key's destructor; the
 * main thread's stays until the process ends). */
#if defined(_WIN32)
static INIT_ONCE g_text_once = INIT_ONCE_STATIC_INIT;
static DWORD g_text_key = FLS_OUT_OF_INDEXES;
static void WINAPI free_text(void *p) { free(p); }
static BOOL CALLBACK make_text_key(PINIT_ONCE once, void *param, void **context) {
    (void)once, (void)param, (void)context;
    g_text_key = FlsAlloc(free_text);
    return TRUE;
}
char *nmz__thread_text(void) {
    InitOnceExecuteOnce(&g_text_once, make_text_key, NULL, NULL);
    return g_text_key == FLS_OUT_OF_INDEXES ? NULL : FlsGetValue(g_text_key);
}
int nmz__thread_text_set(char *text) {
    char *old = nmz__thread_text();
    if (g_text_key == FLS_OUT_OF_INDEXES || !FlsSetValue(g_text_key, text)) return -1;
    free(old);
    return 0;
}
#else
static pthread_once_t g_text_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_text_key;
static int g_text_made;
static void make_text_key(void) { g_text_made = pthread_key_create(&g_text_key, free) == 0; }
char *nmz__thread_text(void) {
    pthread_once(&g_text_once, make_text_key);
    return g_text_made ? pthread_getspecific(g_text_key) : NULL;
}
int nmz__thread_text_set(char *text) {
    char *old = nmz__thread_text();
    if (!g_text_made || pthread_setspecific(g_text_key, text) != 0) return -1;
    free(old);
    return 0;
}
#endif

/* -------------------------------------------- files, folders and the program's own */

int nmz__is_file(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = widen(path);
    DWORD a = wp ? GetFileAttributesW(wp) : INVALID_FILE_ATTRIBUTES;
    free(wp);
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
#endif
}

int nmz__is_dir(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = widen(path);
    DWORD a = wp ? GetFileAttributesW(wp) : INVALID_FILE_ATTRIBUTES;
    free(wp);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

/* the folder of the running program, UTF-8 (Windows: the exe's; Linux: /proc/self/exe's; macOS:
 * _NSGetExecutablePath's), malloc'd whatever its length; NULL = not found, or no memory */
char *nmz__exe_dir_dup(void) {
    char *out = NULL, *a, *b;
#if defined(_WIN32)
    DWORD cap = 260, k;
    wchar_t *w = NULL;
    for (;;) { /* GetModuleFileNameW cuts a name that does not fit: a larger buffer until it fits */
        wchar_t *q = realloc(w, (size_t)cap * sizeof *w);
        if (!q) {
            free(w);
            return NULL;
        }
        w = q;
        k = GetModuleFileNameW(NULL, w, cap);
        if (k == 0 || cap > 0x7fffffffu / 2) {
            free(w);
            return NULL;
        }
        if (k < cap) break;
        cap *= 2;
    }
    out = narrow_dup(w);
    free(w);
    if (!out) return NULL;
#elif defined(__APPLE__)
    uint32_t size = 0;
    char probe[1];
    if (_NSGetExecutablePath(probe, &size) == 0 || size == 0) return NULL; /* (it says the size it needs) */
    if (!(out = malloc((size_t)size + 1)) || _NSGetExecutablePath(out, &size) != 0) {
        free(out);
        return NULL;
    }
#else
    size_t cap = 256;
    for (;;) { /* readlink cuts a name that does not fit: a larger buffer until one byte is left */
        ssize_t k;
        char *q = realloc(out, cap);
        if (!q) {
            free(out);
            return NULL;
        }
        out = q;
        k = readlink("/proc/self/exe", out, cap);
        if (k <= 0 || cap > SIZE_MAX / 2) {
            free(out);
            return NULL;
        }
        if ((size_t)k < cap) {
            out[k] = '\0';
            break;
        }
        cap *= 2;
    }
#endif
    a = strrchr(out, '/');
    b = strrchr(out, '\\');
    if (b > a) a = b;
    if (!a) {
        free(out);
        return NULL;
    }
    *a = '\0';
    return out;
}

/* NVIDIA's driver is installed: its library (Windows nvcuda.dll, Linux libcuda.so.1) is in a folder the system
 * loader searches (Windows: the system folder, then PATH; Linux: LD_LIBRARY_PATH, then the usual library folders,
 * WSL's and NVIDIA's container one). Only the file is looked for: nothing of it is loaded. */
int nmz__nvidia_driver_found(void) {
#if defined(_WIN32)
    static const char k_file[] = "nvcuda.dll", k_sep = ';', k_list[] = "PATH";
    static const char *const k_dirs[] = {NULL};
    { /* the system folder, whatever its length */
        UINT k = GetSystemDirectoryW(NULL, 0); /* (its size with the NUL) */
        wchar_t *w = k ? malloc((size_t)k * sizeof *w) : NULL;
        char *sys = w && GetSystemDirectoryW(w, k) > 0 ? narrow_dup(w) : NULL;
        char *file = sys ? nmz__aprintf("%s\\%s", sys, k_file) : NULL;
        int found = file && nmz__is_file(file);
        free(w);
        free(sys);
        free(file);
        if (found) return 1;
    }
#else
    static const char k_file[] = "libcuda.so.1", k_sep = ':', k_list[] = "LD_LIBRARY_PATH";
    static const char *const k_dirs[] = {"/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64",
                                         "/usr/lib", "/usr/lib/wsl/lib", "/usr/local/nvidia/lib64", NULL};
#endif
    char *list = nmz__env_dup(k_list), *file; /* (the list whole, every folder in it whole) */
    const char *p, *q;
    int i, found = 0;
    for (p = list ? list : ""; *p && !found; p = *q ? q + 1 : q) {
        size_t len;
        for (q = p; *q && *q != k_sep; q++) {}
        len = (size_t)(q - p);
        if (len == 0 || len > INT_MAX) continue;
        file = nmz__aprintf("%.*s/%s", (int)len, p, k_file);
        found = file && nmz__is_file(file);
        free(file);
    }
    free(list);
    for (i = 0; k_dirs[i] && !found; i++) {
        file = nmz__aprintf("%s/%s", k_dirs[i], k_file);
        found = file && nmz__is_file(file);
        free(file);
    }
    return found;
}

#if defined(_WIN32)
/* LoadLibraryEx without Windows' error box: a file that is no DLL ("Bad Image") or a damaged one makes the
 * loader show a dialog besides failing, which a server or a test run has no one to answer. The reason comes
 * back as text instead (GetLastError). The calling thread's mode only, put back after. */
static HMODULE quiet_load_w(const wchar_t *path, DWORD flags) {
    DWORD old = 0, e;
    BOOL set = SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &old);
    HMODULE h = LoadLibraryExW(path, NULL, flags);
    e = GetLastError();
    if (set) SetThreadErrorMode(old, NULL);
    SetLastError(e);
    return h;
}

static HMODULE quiet_load_a(const char *path, DWORD flags) {
    DWORD old = 0, e;
    BOOL set = SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &old);
    HMODULE h = LoadLibraryExA(path, NULL, flags);
    e = GetLastError();
    if (set) SetThreadErrorMode(old, NULL);
    SetLastError(e);
    return h;
}
#endif

/* a shared library by its path (the CUDA module); NULL + *why (the system's words, malloc'd; NULL when there was no
 * memory for them) */
void *nmz__lib_load(const char *path, char **why) {
#if defined(_WIN32)
    wchar_t *wp = widen(path);
    HMODULE h = NULL;
    DWORD e = 0;
    *why = NULL;
    if (wp) {
        /* the module's folder first for what it needs (cuBLAS): its own copies, then the system's search */
        h = quiet_load_w(wp, LOAD_WITH_ALTERED_SEARCH_PATH);
        e = GetLastError();
    }
    free(wp);
    if (!h) { /* the system's text whole (it allocates it) */
        wchar_t *msg = NULL;
        DWORD k = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 NULL, e, 0, (LPWSTR)&msg, 0, NULL);
        while (msg && k > 0 && (msg[k - 1] == L'\r' || msg[k - 1] == L'\n' || msg[k - 1] == L'.')) msg[--k] = 0;
        if (msg && k > 0) *why = narrow_dup(msg);
        if (msg) LocalFree(msg);
        if (!*why) *why = nmz__aprintf("Windows error %lu", (unsigned long)e);
    }
    return (void *)h;
#else
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    *why = NULL;
    if (!h) {
        const char *e = dlerror();
        *why = nmz__strdup(e ? e : "the library cannot be loaded");
    }
    return h;
#endif
}

void nmz__lib_free(void *lib) {
#if defined(_WIN32)
    if (lib) FreeLibrary((HMODULE)lib);
#else
    if (lib) dlclose(lib);
#endif
}

/* -------------------------------------------------- CUDA libraries at run time */

const char *nmz__cuda_lib_file(const char *stem, int major, char *out, size_t n) {
#if defined(_WIN32)
    snprintf(out, n, "%s64_%d.dll", stem, major); /* cublas64_13.dll */
#else
    snprintf(out, n, "lib%s.so.%d", stem, major); /* libcublas.so.13 */
#endif
    return out;
}

void *nmz__cuda_lib_open(const char *file) {
    const char *md = nmz__cuda_module_dir();
#if defined(_WIN32)
    HMODULE h = NULL;
    if (md[0]) { /* the CUDA module's folder first: the CUDA package brings cuBLAS with it */
        char *path = nmz__aprintf("%s\\%s", md, file);
        wchar_t *wp = path ? widen(path) : NULL;
        if (wp) h = quiet_load_w(wp, LOAD_WITH_ALTERED_SEARCH_PATH);
        free(wp);
        free(path);
    }
    if (!h) h = quiet_load_a(file, 0);
    if (!h) { /* next to the toolkit's DLLs, with their dependencies (cublasLt) */
        const char *cp = getenv("CUDA_PATH");
        const char *subs[2] = {"\\bin\\x64\\", "\\bin\\"};
        int i;
        for (i = 0; !h && cp && i < 2; i++) {
            char *path = nmz__aprintf("%s%s%s", cp, subs[i], file);
            if (path) h = quiet_load_a(path, LOAD_WITH_ALTERED_SEARCH_PATH);
            free(path);
        }
    }
    return (void *)h;
#else
    void *h = NULL;
    char *path;
    if (md[0] && (path = nmz__aprintf("%s/%s", md, file)) != NULL) { /* the CUDA module's folder first */
        h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        free(path);
    }
    if (!h) h = dlopen(file, RTLD_NOW | RTLD_LOCAL);
    if (!h && (path = nmz__aprintf("/usr/local/cuda/lib64/%s", file)) != NULL) {
        h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        free(path);
    }
    return h;
#endif
}

/* a library in a directory (cuDNN), or by the system's search (dir NULL or ""). On
 * Windows the directory goes first in this process's PATH too: cudnn64_9.dll loads its parts
 * (cudnn_cnn64_9.dll, ...) by name when it first needs them, and finds them there. */
void *nmz__cuda_lib_open_in(const char *dir, const char *file) {
    char *path;
    if (!dir || !dir[0]) return nmz__cuda_lib_open(file);
    if (!(path = nmz__aprintf("%s/%s", dir, file))) return NULL; /* (whatever its length) */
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
            h = quiet_load_w(wp, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
        free(wd);
        free(wp);
        free(path);
        return (void *)h;
    }
#else
    {
        void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        free(path);
        return h;
    }
#endif
}

/* an environment variable's value in UTF-8, whole and malloc'd ("" when unset; NULL: no memory): Windows' getenv
 * gives the ANSI code page's bytes */
char *nmz__env_dup(const char *name) {
#if defined(_WIN32)
    wchar_t *wn = widen(name), *v;
    char *out = NULL;
    v = wn ? _wgetenv(wn) : NULL;
    if (v) out = narrow_dup(v);
    free(wn);
    return out ? out : nmz__strdup("");
#else
    const char *v = getenv(name);
    return nmz__strdup(v ? v : "");
#endif
}

void *nmz__cuda_lib_symbol(void *lib, const char *name) {
#if defined(_WIN32)
    return (void *)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

/* ------------------------------------------------------- memory available */

/* What a program can use now without swapping: on Linux MemAvailable (the free memory plus the page cache
 * and buffers the kernel gives back), on Windows the available physical memory (free, standby and zeroed
 * pages), on macOS the free, inactive and purgeable pages. Never "free" alone: a large page cache leaves
 * little memory free while most of it is available. */
size_t nmz_memory_available(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX m;
    m.dwLength = sizeof m;
    return GlobalMemoryStatusEx(&m) ? (size_t)m.ullAvailPhys : 0;
#elif defined(__APPLE__)
    vm_statistics64_data_t vs;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &n) != KERN_SUCCESS) return 0;
    return (size_t)(vs.free_count + vs.inactive_count + vs.purgeable_count) * (size_t)sysconf(_SC_PAGESIZE);
#else
    char line[160];
    unsigned long long kb = 0;
    int found = 0;
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    while (!found && fgets(line, sizeof line, f)) found = sscanf(line, "MemAvailable: %llu kB", &kb) == 1;
    fclose(f);
    return found ? (size_t)(kb * 1024ULL) : 0;
#endif
}
