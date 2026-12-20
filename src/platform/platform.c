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

/* the absolute form of path, for messages: the current folder joined to a relative path, not
 * resolved further (the file may not exist); path itself when the folder is unknown */
const char *nmz__abspath(const char *path, char *buf, size_t n) {
#if defined(_WIN32)
    wchar_t *wp = widen(path), full[4096];
    DWORD k = wp ? GetFullPathNameW(wp, (DWORD)(sizeof full / sizeof full[0]), full, NULL) : 0;
    free(wp);
    if (k == 0 || k >= sizeof full / sizeof full[0] ||
        WideCharToMultiByte(CP_UTF8, 0, full, -1, buf, (int)n, NULL, NULL) <= 0)
        snprintf(buf, n, "%s", path);
    return buf;
#else
    char cwd[4096];
    if (path[0] == '/' || !getcwd(cwd, sizeof cwd)) snprintf(buf, n, "%s", path);
    else snprintf(buf, n, "%s/%s", strcmp(cwd, "/") ? cwd : "", path[0] == '.' && path[1] == '/' ? path + 2 : path);
    return buf;
#endif
}

/* a file that cannot be opened (err: its errno): "no file /abs/path", or "cannot open /abs/path: why" */
nmz_status nmz__open_fail(const char *path, int err) {
    char abs[4200];
    nmz__abspath(path ? path : "(null)", abs, sizeof abs);
    if (err == ENOENT) return nmz__fail(NMZ_ERR_IO, "no file %s", abs);
    return nmz__fail(NMZ_ERR_IO, "cannot open %s: %s", abs, strerror(err));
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
 * _NSGetExecutablePath's); 0 = found */
int nmz__exe_dir(char *out, size_t n) {
    char *a, *b;
#if defined(_WIN32)
    wchar_t w[4096];
    DWORD k = GetModuleFileNameW(NULL, w, 4096);
    if (k == 0 || k >= 4096 || WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)n, NULL, NULL) <= 0) return -1;
#elif defined(__APPLE__)
    uint32_t size = n > UINT32_MAX ? UINT32_MAX : (uint32_t)n;
    if (n < 2 || _NSGetExecutablePath(out, &size) != 0) return -1;
#else
    ssize_t k = n > 1 ? readlink("/proc/self/exe", out, n - 1) : -1;
    if (k <= 0) return -1;
    out[k] = '\0';
#endif
    a = strrchr(out, '/');
    b = strrchr(out, '\\');
    if (b > a) a = b;
    if (!a) return -1;
    *a = '\0';
    return 0;
}

/* NVIDIA's driver is installed: its library (Windows nvcuda.dll, Linux libcuda.so.1) is in a folder the system
 * loader searches (Windows: the system folder, then PATH; Linux: LD_LIBRARY_PATH, then the usual library folders,
 * WSL's and NVIDIA's container one). Only the file is looked for: nothing of it is loaded. */
int nmz__nvidia_driver_found(void) {
#if defined(_WIN32)
    static const char k_file[] = "nvcuda.dll", k_sep = ';', k_list[] = "PATH";
    static const char *const k_dirs[] = {NULL};
    char sys[1024];
    wchar_t w[1024];
    UINT k = GetSystemDirectoryW(w, 1024);
    if (k > 0 && k < 1024 && WideCharToMultiByte(CP_UTF8, 0, w, -1, sys, (int)sizeof sys, NULL, NULL) > 0) {
        char file[1100];
        snprintf(file, sizeof file, "%s\\%s", sys, k_file);
        if (nmz__is_file(file)) return 1;
    }
#else
    static const char k_file[] = "libcuda.so.1", k_sep = ':', k_list[] = "LD_LIBRARY_PATH";
    static const char *const k_dirs[] = {"/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64",
                                         "/usr/lib", "/usr/lib/wsl/lib", "/usr/local/nvidia/lib64", NULL};
#endif
    char list[8192], file[1100];
    const char *p, *q;
    int i;
    nmz__env_utf8(k_list, list, sizeof list);
    for (p = list; *p; p = *q ? q + 1 : q) {
        size_t len;
        for (q = p; *q && *q != k_sep; q++) {}
        len = (size_t)(q - p);
        if (len == 0 || len >= 1024) continue;
        snprintf(file, sizeof file, "%.*s/%s", (int)len, p, k_file);
        if (nmz__is_file(file)) return 1;
    }
    for (i = 0; k_dirs[i]; i++) {
        snprintf(file, sizeof file, "%s/%s", k_dirs[i], k_file);
        if (nmz__is_file(file)) return 1;
    }
    return 0;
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

/* a shared library by its path (the CUDA module); NULL + why (the system's words) */
void *nmz__lib_load(const char *path, char *why, size_t n) {
#if defined(_WIN32)
    wchar_t *wp = widen(path);
    HMODULE h = NULL;
    DWORD e = 0;
    why[0] = '\0';
    if (wp) {
        /* the module's folder first for what it needs (cuBLAS): its own copies, then the system's search */
        h = quiet_load_w(wp, LOAD_WITH_ALTERED_SEARCH_PATH);
        e = GetLastError();
    }
    free(wp);
    if (!h) {
        wchar_t msg[256];
        DWORD k = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, NULL, e, 0, msg, 256, NULL);
        while (k > 0 && (msg[k - 1] == L'\r' || msg[k - 1] == L'\n' || msg[k - 1] == L'.')) msg[--k] = 0;
        if (k == 0 || WideCharToMultiByte(CP_UTF8, 0, msg, -1, why, (int)n, NULL, NULL) <= 0)
            snprintf(why, n, "Windows error %lu", (unsigned long)e);
    }
    return (void *)h;
#else
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) snprintf(why, n, "%s", dlerror());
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
        char path[1200];
        wchar_t *wp;
        snprintf(path, sizeof path, "%s\\%s", md, file);
        if ((wp = widen(path)) != NULL) {
            h = quiet_load_w(wp, LOAD_WITH_ALTERED_SEARCH_PATH);
            free(wp);
        }
    }
    if (!h) h = quiet_load_a(file, 0);
    if (!h) { /* next to the toolkit's DLLs, with their dependencies (cublasLt) */
        char path[1024];
        const char *cp = getenv("CUDA_PATH");
        const char *subs[2] = {"\\bin\\x64\\", "\\bin\\"};
        int i;
        for (i = 0; !h && cp && i < 2; i++) {
            snprintf(path, sizeof path, "%s%s%s", cp, subs[i], file);
            h = quiet_load_a(path, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
    }
    return (void *)h;
#else
    void *h = NULL;
    char path[1200];
    if (md[0]) { /* the CUDA module's folder first */
        snprintf(path, sizeof path, "%s/%s", md, file);
        h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    }
    if (!h) h = dlopen(file, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        snprintf(path, sizeof path, "/usr/local/cuda/lib64/%s", file);
        h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    }
    return h;
#endif
}

/* a library in a directory (cuDNN), or by the system's search (dir NULL or ""). On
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
            h = quiet_load_w(wp, LOAD_WITH_ALTERED_SEARCH_PATH);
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
