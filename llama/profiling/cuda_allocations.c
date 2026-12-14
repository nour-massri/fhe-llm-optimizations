/* Process-local allocation observations. Managed bytes are logical capacity. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static int ledger_fd = -1;
static pthread_once_t open_once = PTHREAD_ONCE_INIT;
static _Thread_local int writing;

static void open_ledger(void) {
    const char *path = getenv("CERIUM_ALLOCATION_LEDGER");
    if (path != NULL) {
        ledger_fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0600);
    }
}

static void record(const char *op, const void *ptr, size_t bytes, int status) {
    if (writing) {
        return;
    }
    writing = 1;
    pthread_once(&open_once, open_ledger);
    if (ledger_fd != -1) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        unsigned long long ns = 1000000000ULL * now.tv_sec + now.tv_nsec;
        char line[4096];
        int pos = snprintf(line, sizeof(line), "%llu\t%s\t%p\t%zu\t%d",
                           ns, op, ptr, bytes, status);
        void *frames[14];
        int depth = backtrace(frames, 14);
        for (int i = 2; i < depth && pos < (int)sizeof(line) - 256; i++) {
            Dl_info info;
            if (dladdr(frames[i], &info) && info.dli_fname != NULL) {
                const char *symbol = info.dli_sname ? info.dli_sname : "?";
                unsigned long offset = (uintptr_t)frames[i] - (uintptr_t)info.dli_fbase;
                int count = snprintf(line + pos, sizeof(line) - pos, "\t%s@%lx:%s",
                                     info.dli_fname, offset, symbol);
                if (count < 0 || count >= (int)sizeof(line) - pos) {
                    break;
                }
                pos += count;
            }
        }
        line[pos++] = '\n';
        (void)write(ledger_fd, line, (size_t)pos);
    }
    writing = 0;
}

#define WRAP_ALLOC(name, args, call)                           \
    int name args {                                           \
        int (*fn) args = dlsym(RTLD_NEXT, #name);                \
        int status = fn == NULL ? 801 : fn call;                \
        record(#name, status == 0 ? *ptr : NULL, size, status); \
        return status;                                         \
    }

#define WRAP_FREE(name, args, call)                            \
    int name args {                                           \
        int (*fn) args = dlsym(RTLD_NEXT, #name);                \
        int status = fn == NULL ? 801 : fn call;                \
        record(#name, ptr, 0, status);                          \
        return status;                                         \
    }

WRAP_ALLOC(cudaMalloc, (void **ptr, size_t size), (ptr, size))
WRAP_ALLOC(cudaMallocAsync, (void **ptr, size_t size, void *stream), (ptr, size, stream))
WRAP_ALLOC(cudaMallocFromPoolAsync, (void **ptr, size_t size, void *pool, void *stream), (ptr, size, pool, stream))
WRAP_ALLOC(cudaMallocManaged, (void **ptr, size_t size, unsigned int flags), (ptr, size, flags))
WRAP_ALLOC(cudaMallocHost, (void **ptr, size_t size), (ptr, size))
WRAP_ALLOC(cudaHostAlloc, (void **ptr, size_t size, unsigned int flags), (ptr, size, flags))
WRAP_FREE(cudaFree, (void *ptr), (ptr))
WRAP_FREE(cudaFreeAsync, (void *ptr, void *stream), (ptr, stream))
WRAP_FREE(cudaFreeHost, (void *ptr), (ptr))
