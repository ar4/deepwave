/* dw_cuda_driver.c — Pure C11 CUDA Driver API shim + lazy .dwfb fatbin loader.
 *
 * Loads libcuda.so.1 (POSIX) or nvcuda.dll (Windows) at first use with zero
 * libcudart/libstdc++ dependency. Modules are loaded lazily per device from a
 * sibling deepwave_cuda.dwfb bundle (auto-discovered via dladdr /
 * GetModuleHandleExA or DEEPWAVE_CUDA_FATBIN env override).
 */
#ifndef _WIN32
#ifndef _GNU_SOURCE
#define _GNU_SOURCE /* NOLINT(bugprone-reserved-identifier) */
#endif
#include <dlfcn.h>
#include <pthread.h>
#else
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dw_abi.h"
#include "dw_cuda_driver.h"

#define DW_MAX_DEV 32
#define DW_MAX_MODS 64

/* --- Cross-platform mutex ------------------------------------------------ */
#ifdef _WIN32
static SRWLOCK g_cu_lock = SRWLOCK_INIT;
static void cu_lock(void) { AcquireSRWLockExclusive(&g_cu_lock); }
static void cu_unlock(void) { ReleaseSRWLockExclusive(&g_cu_lock); }
#else
static pthread_mutex_t g_cu_lock = PTHREAD_MUTEX_INITIALIZER;
static void cu_lock(void) { pthread_mutex_lock(&g_cu_lock); }
static void cu_unlock(void) { pthread_mutex_unlock(&g_cu_lock); }
#endif

/* --- Driver API function pointers ---------------------------------------- */
static int g_cu_init_state = 0; /* 0=untried, 1=ok, -1=failed */
static void* g_cu_lib = NULL;

static dw_curesult (*p_cuInit)(unsigned);
static dw_curesult (*p_cuCtxGetCurrent)(dw_cucontext*);
static dw_curesult (*p_cuDevicePrimaryCtxRetain)(dw_cucontext*, int);
static dw_curesult (*p_cuCtxSetCurrent)(dw_cucontext);
static dw_curesult (*p_cuModuleLoadData)(dw_cumodule*, const void*);
static dw_curesult (*p_cuModuleUnload)(dw_cumodule);
static dw_curesult (*p_cuModuleGetFunction)(dw_cufunction*, dw_cumodule,
                                            const char*);
static dw_curesult (*p_cuLaunchKernel)(dw_cufunction, unsigned, unsigned,
                                       unsigned, unsigned, unsigned, unsigned,
                                       unsigned, dw_custream, void**, void**);
static dw_curesult (*p_cuMemcpyDtoHAsync)(void*, uint64_t, size_t, dw_custream);
static dw_curesult (*p_cuMemcpyHtoDAsync)(uint64_t, const void*, size_t,
                                          dw_custream);
static dw_curesult (*p_cuMemcpyDtoDAsync)(uint64_t, uint64_t, size_t,
                                          dw_custream);
static dw_curesult (*p_cuMemsetD8Async)(uint64_t, unsigned char, size_t,
                                        dw_custream);
static dw_curesult (*p_cuStreamCreate)(dw_custream*, unsigned);
static dw_curesult (*p_cuStreamDestroy)(dw_custream);
static dw_curesult (*p_cuEventCreate)(dw_cuevent*, unsigned);
static dw_curesult (*p_cuEventDestroy)(dw_cuevent);
static dw_curesult (*p_cuEventRecord)(dw_cuevent, dw_custream);
static dw_curesult (*p_cuStreamWaitEvent)(dw_custream, dw_cuevent, unsigned);
static dw_curesult (*p_cuEventSynchronize)(dw_cuevent);
static dw_curesult (*p_cuStreamSynchronize)(dw_custream);
static dw_curesult (*p_cuGetErrorString)(dw_curesult, const char**);

static void* load_sym(const char* name, const char* v2_name) {
  void* s = NULL;
#ifdef _WIN32
  if (v2_name) s = (void*)GetProcAddress((HMODULE)g_cu_lib, v2_name);
  if (!s) s = (void*)GetProcAddress((HMODULE)g_cu_lib, name);
#else
  if (v2_name) s = dlsym(g_cu_lib, v2_name);
  if (!s) s = dlsym(g_cu_lib, name);
#endif
  return s;
}

#define RESOLVE_V2(fn)                             \
  do {                                             \
    *(void**)(&p_##fn) = load_sym(#fn, #fn "_v2"); \
    if (!p_##fn) goto fail_lib;                    \
  } while (0)

#define RESOLVE_PLAIN(fn)                     \
  do {                                        \
    *(void**)(&p_##fn) = load_sym(#fn, NULL); \
    if (!p_##fn) goto fail_lib;               \
  } while (0)

/* --- Fatbin bundle state ------------------------------------------------- */
typedef struct {
  char name[32];
  const uint8_t* data;
  uint64_t size;
} DwBundleMod;

static uint8_t* g_bundle_buf = NULL;
static int g_bundle_nmods = 0;
static DwBundleMod g_bundle_mods[DW_MAX_MODS];
static int g_bundle_loaded = 0; /* 0=untried, 1=ok, -1=failed */

/* Per-device loaded CUmodules & retained primary contexts */
static dw_cumodule g_dev_mods[DW_MAX_DEV][DW_MAX_MODS];
static dw_cucontext g_primary_ctx[DW_MAX_DEV];

/* Open-addressed hash table for O(1) lock-free CUfunction lookup after warmup.
 * Each table instance is write-once per slot (0 -> 1 with release store under
 * g_cu_lock; slots are NEVER mutated or cleared once published). On bundle
 * reload or >75% load growth (e.g. >8 GPUs), a fresh DwFnTable is allocated
 * and published atomically while retiring the old table so concurrent lock-free
 * readers have ZERO C11 data races (TSan-clean!). */
#define DW_FN_HASH_INIT_CAP 4096u

typedef struct {
  int state; /* 0 = empty, 1 = immutable & populated */
  int dev;
  char mod_name[32];
  char fn_name[64];
  dw_cufunction fn;
} DwFnEntry;

typedef struct DwFnTable {
  uint32_t capacity;
  uint32_t mask;
  uint32_t count; /* guarded by g_cu_lock */
  DwFnEntry* entries;
  struct DwFnTable* retired_next;
} DwFnTable;

static void* g_fn_table = NULL;
static DwFnTable* g_fn_table_retired = NULL;

static DwFnTable* alloc_fn_table_locked(uint32_t cap) {
  DwFnTable* t = (DwFnTable*)calloc(1, sizeof(DwFnTable));
  if (!t) return NULL;
  t->entries = (DwFnEntry*)calloc(cap, sizeof(DwFnEntry));
  if (!t->entries) {
    free(t);
    return NULL;
  }
  t->capacity = cap;
  t->mask = cap - 1u;
  t->count = 0u;
  return t;
}

static void retire_fn_table_locked(DwFnTable* old_tbl) {
  if (!old_tbl) return;
  old_tbl->retired_next = g_fn_table_retired;
  g_fn_table_retired = old_tbl;
}

static uint32_t fn_cache_hash(int dev, const char* mod_name,
                              const char* fn_name) {
  uint32_t h = 2166136261u ^ (uint32_t)dev;
  for (const unsigned char* p = (const unsigned char*)mod_name; *p; ++p) {
    h ^= (uint32_t)(*p);
    h *= 16777619u;
  }
  h ^= 0xFFu;
  h *= 16777619u;
  for (const unsigned char* p = (const unsigned char*)fn_name; *p; ++p) {
    h ^= (uint32_t)(*p);
    h *= 16777619u;
  }
  return h;
}

static inline int atomic_load_int(const int* p) {
#ifdef _MSC_VER
  return (int)InterlockedCompareExchange((volatile LONG*)p, 0, 0);
#else
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void atomic_store_int(int* p, int v) {
#ifdef _MSC_VER
  InterlockedExchange((volatile LONG*)p, (LONG)v);
#else
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline void* atomic_load_ptr(void* const* p) {
#ifdef _MSC_VER
  return InterlockedCompareExchangePointer((volatile PVOID*)p, NULL, NULL);
#else
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void atomic_store_ptr(void** p, void* v) {
#ifdef _MSC_VER
  InterlockedExchangePointer((volatile PVOID*)p, v);
#else
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static void log_cu_err(const char* where, dw_curesult rc) {
  const char* msg = NULL;
  if (p_cuGetErrorString) (void)p_cuGetErrorString(rc, &msg);
  (void)fprintf(stderr, "deepwave CUDA driver error in %s: %d (%s)\n", where,
                rc, msg ? msg : "unknown");
}

static void close_cu_lib_locked(void) {
  if (!g_cu_lib) return;
#ifdef _WIN32
  FreeLibrary((HMODULE)g_cu_lib);
#else
  dlclose(g_cu_lib);
#endif
  g_cu_lib = NULL;
}

static int init_libcuda_locked(void) {
  if (g_cu_init_state != 0) return g_cu_init_state == 1 ? 0 : -1;
#ifdef _WIN32
  g_cu_lib = (void*)LoadLibraryA("nvcuda.dll");
#else
  g_cu_lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!g_cu_lib) g_cu_lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
#endif
  if (!g_cu_lib) {
    atomic_store_int(&g_cu_init_state, -1);
    return -1;
  }
  RESOLVE_PLAIN(cuInit);
  RESOLVE_PLAIN(cuCtxGetCurrent);
  RESOLVE_PLAIN(cuDevicePrimaryCtxRetain);
  RESOLVE_PLAIN(cuCtxSetCurrent);
  RESOLVE_PLAIN(cuModuleLoadData);
  *(void**)(&p_cuModuleUnload) = load_sym("cuModuleUnload", NULL);
  RESOLVE_PLAIN(cuModuleGetFunction);
  RESOLVE_PLAIN(cuLaunchKernel);
  RESOLVE_V2(cuMemcpyDtoHAsync);
  RESOLVE_V2(cuMemcpyHtoDAsync);
  RESOLVE_V2(cuMemcpyDtoDAsync);
  RESOLVE_PLAIN(cuMemsetD8Async);
  RESOLVE_PLAIN(cuStreamCreate);
  RESOLVE_V2(cuStreamDestroy);
  RESOLVE_PLAIN(cuEventCreate);
  RESOLVE_V2(cuEventDestroy);
  RESOLVE_PLAIN(cuEventRecord);
  RESOLVE_PLAIN(cuStreamWaitEvent);
  RESOLVE_PLAIN(cuEventSynchronize);
  RESOLVE_PLAIN(cuStreamSynchronize);
  *(void**)(&p_cuGetErrorString) = load_sym("cuGetErrorString", NULL);

  dw_curesult rc = p_cuInit(0);
  if (rc != 0) goto fail_lib;
  atomic_store_int(&g_cu_init_state, 1);
  return 0;

fail_lib:
  close_cu_lib_locked();
  atomic_store_int(&g_cu_init_state, -1);
  return -1;
}

static FILE* open_bundle_utf8(const char* path) {
#ifdef _WIN32
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
  if (wlen <= 0) return fopen(path, "rb");
  wchar_t* wpath = (wchar_t*)malloc((size_t)wlen * sizeof(wchar_t));
  if (!wpath) return NULL;
  if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, wlen) == 0) {
    free(wpath);
    return fopen(path, "rb");
  }
  FILE* f = _wfopen(wpath, L"rb");
  free(wpath);
  return f;
#else
  return fopen(path, "rb");
#endif
}

static int parse_bundle_locked(const char* path) {
  FILE* f = open_bundle_utf8(path);
  if (!f) return -1;
  if (fseek(f, 0, SEEK_END) != 0) {
    (void)fclose(f);
    return -1;
  }
  long fsz = ftell(f);
  if (fsz < 16 || fseek(f, 0, SEEK_SET) != 0) {
    (void)fclose(f);
    return -1;
  }
  uint8_t* buf = (uint8_t*)malloc((size_t)fsz);
  if (!buf) {
    (void)fclose(f);
    return -1;
  }
  if (fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) {
    free(buf);
    (void)fclose(f);
    return -1;
  }
  (void)fclose(f);

  if (memcmp(buf, DW_FATBIN_MAGIC, 8) != 0) {
    free(buf);
    return -2;
  }
  uint32_t nmods = 0;
  memcpy(&nmods, buf + 8, 4);
  if (nmods == 0 || nmods > DW_MAX_MODS) {
    free(buf);
    return -3;
  }
  /* TOC entry layout: char name[32], uint64_t offset, uint64_t size (48 B) */
  size_t toc_end = 16 + (size_t)nmods * 48;
  if (toc_end > (size_t)fsz) {
    free(buf);
    return -4;
  }
  DwBundleMod tmp_mods[DW_MAX_MODS];
  memset(tmp_mods, 0, sizeof(tmp_mods));
  for (uint32_t i = 0; i < nmods; ++i) {
    const uint8_t* ent = buf + 16 + (size_t)i * 48;
    uint64_t off = 0, sz = 0;
    memcpy(tmp_mods[i].name, ent, 32);
    tmp_mods[i].name[31] = '\0';
    memcpy(&off, ent + 32, 8);
    memcpy(&sz, ent + 40, 8);
    if (off > (uint64_t)fsz || sz > (uint64_t)fsz - off) {
      free(buf);
      return -5;
    }
    tmp_mods[i].data = buf + off;
    tmp_mods[i].size = sz;
  }
  /* Allocate a fresh immutable-slot function cache table before unloading old
   * modules so lock-free readers reading the old table never see torn writes
   * (zero C11 data races). */
  DwFnTable* new_tbl = alloc_fn_table_locked(DW_FN_HASH_INIT_CAP);
  if (!new_tbl) {
    free(buf);
    return -6;
  }
  DwFnTable* old_tbl = (DwFnTable*)atomic_load_ptr(&g_fn_table);
  atomic_store_ptr(&g_fn_table, (void*)new_tbl);
  retire_fn_table_locked(old_tbl);
  if (p_cuModuleUnload && p_cuCtxGetCurrent && p_cuCtxSetCurrent) {
    dw_cucontext saved_ctx = NULL;
    int have_saved = (p_cuCtxGetCurrent(&saved_ctx) == 0);
    int ctx_changed = 0;
    for (int d = 0; d < DW_MAX_DEV; ++d) {
      int has_mod = 0;
      for (int m = 0; m < DW_MAX_MODS; ++m) {
        if (g_dev_mods[d][m]) {
          has_mod = 1;
          break;
        }
      }
      if (!has_mod) continue;
      if (g_primary_ctx[d] && p_cuCtxSetCurrent(g_primary_ctx[d]) == 0) {
        ctx_changed = 1;
        for (int m = 0; m < DW_MAX_MODS; ++m) {
          if (g_dev_mods[d][m]) {
            (void)p_cuModuleUnload(g_dev_mods[d][m]);
            g_dev_mods[d][m] = NULL;
          }
        }
      } else {
        for (int m = 0; m < DW_MAX_MODS; ++m) g_dev_mods[d][m] = NULL;
      }
    }
    if (ctx_changed && have_saved) (void)p_cuCtxSetCurrent(saved_ctx);
  } else {
    memset(g_dev_mods, 0, sizeof(g_dev_mods));
  }
  if (g_bundle_buf) free(g_bundle_buf);
  g_bundle_buf = buf;
  g_bundle_nmods = (int)nmods;
  memcpy(g_bundle_mods, tmp_mods, sizeof(tmp_mods));
  atomic_store_int(&g_bundle_loaded, 1);
  return 0;
}

static int auto_discover_bundle_locked(void) {
  int cur_loaded = atomic_load_int(&g_bundle_loaded);
  if (cur_loaded != 0) return cur_loaded == 1 ? 0 : -1;
  const char* env_path = getenv("DEEPWAVE_CUDA_FATBIN");
  if (env_path && env_path[0] != '\0') {
    if (parse_bundle_locked(env_path) == 0) return 0;
  }
  /* Look next to our own shared library */
  char dir[4096];
  dir[0] = '\0';
#ifdef _WIN32
  HMODULE hm = NULL;
  if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                             GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                         (LPCWSTR)&dw_cuda_load_bundle, &hm)) {
    wchar_t wdir[4096];
    DWORD n = GetModuleFileNameW(hm, wdir, 4096);
    if (n > 0 && n < 4096) {
      int u8len = WideCharToMultiByte(CP_UTF8, 0, wdir, -1, dir,
                                      sizeof(dir) - 64, NULL, NULL);
      if (u8len > 0 && u8len < (int)(sizeof(dir) - 64)) {
        char* sep = strrchr(dir, '\\');
        char* sep2 = strrchr(dir, '/');
        if (sep2 > sep) sep = sep2;
        if (sep) {
          size_t const rem = sizeof(dir) - (size_t)((sep + 1) - dir);
          int const n = snprintf(sep + 1, rem, "%s", "deepwave_cuda.dwfb");
          if (n > 0 && (size_t)n < rem && parse_bundle_locked(dir) == 0)
            return 0;
        }
      }
    }
  }
#else
  Dl_info info;
  if (dladdr((void*)&dw_cuda_load_bundle, &info) && info.dli_fname) {
    size_t len = strlen(info.dli_fname);
    if (len < sizeof(dir) - 64) {
      memcpy(dir, info.dli_fname, len + 1);
      char* sep = strrchr(dir, '/');
      if (sep) {
        size_t const rem = sizeof(dir) - (size_t)((sep + 1) - dir);
        int const n = snprintf(sep + 1, rem, "%s", "deepwave_cuda.dwfb");
        if (n > 0 && (size_t)n < rem && parse_bundle_locked(dir) == 0) return 0;
      }
    }
  }
#endif
  atomic_store_int(&g_bundle_loaded, -1);
  return -1;
}

int dw_cuda_load_bundle(const char* path) {
  if (!path) return -1;
  cu_lock();
  int rc = parse_bundle_locked(path);
  cu_unlock();
  return rc;
}

int dw_cuda_is_available(void) {
  cu_lock();
  int ok = (init_libcuda_locked() == 0 && auto_discover_bundle_locked() == 0);
  cu_unlock();
  return ok;
}

static int find_mod_idx(const char* mod_name) {
  for (int i = 0; i < g_bundle_nmods; ++i) {
    if (strcmp(g_bundle_mods[i].name, mod_name) == 0) return i;
  }
  return -1;
}

static int get_primary_ctx_locked(int device_id, dw_cucontext* out_ctx) {
  if (device_id < 0 || device_id >= DW_MAX_DEV) return -1;
  dw_cucontext pctx = (dw_cucontext)atomic_load_ptr(&g_primary_ctx[device_id]);
  if (!pctx) {
    dw_curesult rc = p_cuDevicePrimaryCtxRetain(&pctx, device_id);
    if (rc != 0) {
      log_cu_err("cuDevicePrimaryCtxRetain", rc);
      return rc;
    }
    atomic_store_ptr(&g_primary_ctx[device_id], pctx);
  }
  *out_ctx = pctx;
  return 0;
}

int dw_cuda_push_ctx(int device_id, dw_cucontext* prev_out, int* switched_out) {
  *prev_out = NULL;
  *switched_out = 0;
  if (device_id < 0 || device_id >= DW_MAX_DEV) return -1;
  if (atomic_load_int(&g_cu_init_state) != 1) {
    cu_lock();
    int rc = init_libcuda_locked();
    cu_unlock();
    if (rc != 0) return -1;
  }
  dw_cucontext pctx = (dw_cucontext)atomic_load_ptr(&g_primary_ctx[device_id]);
  if (!pctx) {
    cu_lock();
    int grc = get_primary_ctx_locked(device_id, &pctx);
    cu_unlock();
    if (grc != 0) return grc;
  }
  dw_cucontext cur = NULL;
  if (p_cuCtxGetCurrent(&cur) == 0 && cur == pctx) {
    return 0;
  }
  dw_curesult rc = p_cuCtxSetCurrent(pctx);
  if (rc != 0) {
    log_cu_err("cuCtxSetCurrent", rc);
    return rc;
  }
  *prev_out = cur;
  *switched_out = 1;
  return 0;
}

void dw_cuda_pop_ctx(dw_cucontext prev, int switched) {
  if (switched && p_cuCtxSetCurrent) {
    (void)p_cuCtxSetCurrent(prev);
  }
}

static int push_context_locked(int device_id, dw_cucontext* prev_out,
                               int* switched_out) {
  *prev_out = NULL;
  *switched_out = 0;
  dw_cucontext pctx = NULL;
  int grc = get_primary_ctx_locked(device_id, &pctx);
  if (grc != 0) return grc;
  dw_cucontext ctx = NULL;
  if (p_cuCtxGetCurrent(&ctx) == 0 && ctx == pctx) return 0;
  dw_curesult rc = p_cuCtxSetCurrent(pctx);
  if (rc != 0) {
    log_cu_err("cuCtxSetCurrent", rc);
    return rc;
  }
  *prev_out = ctx;
  *switched_out = 1;
  return 0;
}

static DwFnTable* grow_fn_table_locked(DwFnTable* old_tbl) {
  uint32_t const new_cap = old_tbl->capacity * 2u;
  if (new_cap < old_tbl->capacity) return old_tbl;
  DwFnTable* nt = alloc_fn_table_locked(new_cap);
  if (!nt) return old_tbl;
  for (uint32_t i = 0; i < old_tbl->capacity; ++i) {
    const DwFnEntry* src = &old_tbl->entries[i];
    if (src->state == 0) continue;
    uint32_t const h = fn_cache_hash(src->dev, src->mod_name, src->fn_name);
    for (uint32_t probe = 0; probe < new_cap; ++probe) {
      uint32_t const slot = (h + probe) & nt->mask;
      if (nt->entries[slot].state == 0) {
        nt->entries[slot] = *src;
        nt->count++;
        break;
      }
    }
  }
  atomic_store_ptr(&g_fn_table, (void*)nt);
  retire_fn_table_locked(old_tbl);
  return nt;
}

dw_cufunction dw_cuda_get_fn(int device_id, const char* mod_name,
                             const char* fn_name) {
  if (device_id < 0 || device_id >= DW_MAX_DEV || !mod_name || !fn_name)
    return NULL;

  uint32_t const h0 = fn_cache_hash(device_id, mod_name, fn_name);

  /* O(1) race-free lock-free hash lookup after warmup: each slot in `tbl` is
   * immutable once its state transitions 0 -> 1 with a release store. */
  if (atomic_load_int(&g_cu_init_state) == 1 &&
      atomic_load_int(&g_bundle_loaded) == 1) {
    const DwFnTable* tbl = (const DwFnTable*)atomic_load_ptr(&g_fn_table);
    if (tbl) {
      for (uint32_t probe = 0; probe < tbl->capacity; ++probe) {
        uint32_t const slot = (h0 + probe) & tbl->mask;
        int const st = atomic_load_int(&tbl->entries[slot].state);
        if (st == 0) break;
        if (tbl->entries[slot].dev == device_id &&
            strcmp(tbl->entries[slot].mod_name, mod_name) == 0 &&
            strcmp(tbl->entries[slot].fn_name, fn_name) == 0) {
          return tbl->entries[slot].fn;
        }
      }
    }
  }

  cu_lock();
  if (init_libcuda_locked() != 0 || auto_discover_bundle_locked() != 0) {
    cu_unlock();
    return NULL;
  }
  int midx = find_mod_idx(mod_name);
  if (midx < 0) {
    cu_unlock();
    (void)fprintf(stderr, "deepwave CUDA: module '%s' not found in bundle\n",
                  mod_name);
    return NULL;
  }
  dw_cucontext prev_ctx = NULL;
  int switched_ctx = 0;
  if (push_context_locked(device_id, &prev_ctx, &switched_ctx) != 0) {
    cu_unlock();
    return NULL;
  }
  DwFnTable* tbl = (DwFnTable*)atomic_load_ptr(&g_fn_table);
  if (!tbl) {
    tbl = alloc_fn_table_locked(DW_FN_HASH_INIT_CAP);
    if (!tbl) {
      dw_cuda_pop_ctx(prev_ctx, switched_ctx);
      cu_unlock();
      return NULL;
    }
    atomic_store_ptr(&g_fn_table, (void*)tbl);
  }
  /* Grow table when load exceeds 75% so >8-GPU nodes stay O(1). */
  if ((uint64_t)tbl->count * 4u >= (uint64_t)tbl->capacity * 3u) {
    tbl = grow_fn_table_locked(tbl);
  }
  /* Re-check hash table under lock */
  int insert_slot = -1;
  for (uint32_t probe = 0; probe < tbl->capacity; ++probe) {
    uint32_t const slot = (h0 + probe) & tbl->mask;
    if (tbl->entries[slot].state == 0) {
      insert_slot = (int)slot;
      break;
    }
    if (tbl->entries[slot].dev == device_id &&
        strcmp(tbl->entries[slot].mod_name, mod_name) == 0 &&
        strcmp(tbl->entries[slot].fn_name, fn_name) == 0) {
      dw_cufunction fn = tbl->entries[slot].fn;
      dw_cuda_pop_ctx(prev_ctx, switched_ctx);
      cu_unlock();
      return fn;
    }
  }
  if (!g_dev_mods[device_id][midx]) {
    dw_curesult rc = p_cuModuleLoadData(&g_dev_mods[device_id][midx],
                                        (const void*)g_bundle_mods[midx].data);
    if (rc != 0) {
      log_cu_err("cuModuleLoadData", rc);
      dw_cuda_pop_ctx(prev_ctx, switched_ctx);
      cu_unlock();
      return NULL;
    }
  }
  dw_cufunction fn = NULL;
  dw_curesult rc =
      p_cuModuleGetFunction(&fn, g_dev_mods[device_id][midx], fn_name);
  if (rc != 0 || !fn) {
    log_cu_err("cuModuleGetFunction", rc);
    dw_cuda_pop_ctx(prev_ctx, switched_ctx);
    cu_unlock();
    return NULL;
  }
  if (insert_slot >= 0) {
    DwFnEntry* e = &tbl->entries[insert_slot];
    e->dev = device_id;
    strncpy(e->mod_name, mod_name, sizeof(e->mod_name) - 1);
    e->mod_name[sizeof(e->mod_name) - 1] = '\0';
    strncpy(e->fn_name, fn_name, sizeof(e->fn_name) - 1);
    e->fn_name[sizeof(e->fn_name) - 1] = '\0';
    e->fn = fn;
    tbl->count++;
    atomic_store_int(&e->state, 1);
  }
  dw_cuda_pop_ctx(prev_ctx, switched_ctx);
  cu_unlock();
  return fn;
}

int dw_cuda_launch_fn_1(dw_cufunction fn, const char* fn_name, unsigned gx,
                        unsigned gy, unsigned gz, unsigned bx, unsigned by,
                        unsigned bz, dw_custream stream, void* param_struct) {
  if (gx == 0 || gy == 0 || gz == 0) return 0;
  if (!fn || !p_cuLaunchKernel) return -1;
  void* args[1] = {param_struct};
  dw_curesult rc =
      p_cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, stream, args, NULL);
  if (rc != 0) log_cu_err(fn_name ? fn_name : "cuLaunchKernel", rc);
  return rc;
}

int dw_cuda_launch_1(int device_id, const char* mod_name, const char* fn_name,
                     unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                     unsigned by, unsigned bz, dw_custream stream,
                     void* param_struct) {
  if (gx == 0 || gy == 0 || gz == 0) return 0;
  dw_cufunction fn = dw_cuda_get_fn(device_id, mod_name, fn_name);
  if (!fn) return -1;
  return dw_cuda_launch_fn_1(fn, fn_name, gx, gy, gz, bx, by, bz, stream,
                             param_struct);
}

int dw_cuda_memcpy_dtoh_async(void* dst_host, const void* src_dev, size_t bytes,
                              dw_custream stream) {
  if (bytes == 0) return 0;
  if (!p_cuMemcpyDtoHAsync) return -1;
  dw_curesult rc = p_cuMemcpyDtoHAsync(dst_host, (uint64_t)(uintptr_t)src_dev,
                                       bytes, stream);
  if (rc != 0) log_cu_err("cuMemcpyDtoHAsync", rc);
  return rc;
}

int dw_cuda_memcpy_htod_async(void* dst_dev, const void* src_host, size_t bytes,
                              dw_custream stream) {
  if (bytes == 0) return 0;
  if (!p_cuMemcpyHtoDAsync) return -1;
  dw_curesult rc = p_cuMemcpyHtoDAsync((uint64_t)(uintptr_t)dst_dev, src_host,
                                       bytes, stream);
  if (rc != 0) log_cu_err("cuMemcpyHtoDAsync", rc);
  return rc;
}

int dw_cuda_memcpy_dtod_async(void* dst_dev, const void* src_dev, size_t bytes,
                              dw_custream stream) {
  if (bytes == 0) return 0;
  if (!p_cuMemcpyDtoDAsync) return -1;
  dw_curesult rc =
      p_cuMemcpyDtoDAsync((uint64_t)(uintptr_t)dst_dev,
                          (uint64_t)(uintptr_t)src_dev, bytes, stream);
  if (rc != 0) log_cu_err("cuMemcpyDtoDAsync", rc);
  return rc;
}

int dw_cuda_memset_d8_async(void* dst_dev, unsigned char val, size_t bytes,
                            dw_custream stream) {
  if (bytes == 0) return 0;
  if (!p_cuMemsetD8Async) return -1;
  dw_curesult rc =
      p_cuMemsetD8Async((uint64_t)(uintptr_t)dst_dev, val, bytes, stream);
  if (rc != 0) log_cu_err("cuMemsetD8Async", rc);
  return rc;
}

int dw_cuda_create_storage_sync(int device_id, dw_custream* out_storage_stream,
                                dw_cuevent out_ev_compute[2],
                                dw_cuevent out_ev_storage[2]) {
  if (device_id < 0 || device_id >= DW_MAX_DEV || !out_storage_stream ||
      !out_ev_compute || !out_ev_storage)
    return -1;
  if (atomic_load_int(&g_cu_init_state) != 1) {
    cu_lock();
    int rc = init_libcuda_locked();
    cu_unlock();
    if (rc != 0) return -1;
  }
  dw_cucontext prev_ctx = NULL;
  int switched_ctx = 0;
  if (dw_cuda_push_ctx(device_id, &prev_ctx, &switched_ctx) != 0) return -1;
  /* Per-session non-blocking stream + 2 ping-pong event pairs so concurrent
   * threads on the same GPU never race on shared events.
   * CU_STREAM_NON_BLOCKING = 1, CU_EVENT_DISABLE_TIMING = 2. */
  dw_custream st = NULL;
  dw_cuevent ec[2] = {NULL, NULL};
  dw_cuevent es[2] = {NULL, NULL};
  dw_curesult rc = p_cuStreamCreate(&st, 1);
  if (rc == 0) rc = p_cuEventCreate(&ec[0], 2);
  if (rc == 0) rc = p_cuEventCreate(&ec[1], 2);
  if (rc == 0) rc = p_cuEventCreate(&es[0], 2);
  if (rc == 0) rc = p_cuEventCreate(&es[1], 2);
  if (rc != 0) {
    log_cu_err("dw_cuda_create_storage_sync", rc);
    for (int i = 0; i < 2; ++i) {
      if (es[i]) (void)p_cuEventDestroy(es[i]);
      if (ec[i]) (void)p_cuEventDestroy(ec[i]);
    }
    if (st) (void)p_cuStreamDestroy(st);
    dw_cuda_pop_ctx(prev_ctx, switched_ctx);
    return -1;
  }
  dw_cuda_pop_ctx(prev_ctx, switched_ctx);
  *out_storage_stream = st;
  out_ev_compute[0] = ec[0];
  out_ev_compute[1] = ec[1];
  out_ev_storage[0] = es[0];
  out_ev_storage[1] = es[1];
  return 0;
}

void dw_cuda_destroy_storage_sync(dw_custream storage_stream,
                                  dw_cuevent ev_compute[2],
                                  dw_cuevent ev_storage[2]) {
  for (int i = 0; i < 2; ++i) {
    if (ev_storage && ev_storage[i] && p_cuEventDestroy)
      (void)p_cuEventDestroy(ev_storage[i]);
    if (ev_compute && ev_compute[i] && p_cuEventDestroy)
      (void)p_cuEventDestroy(ev_compute[i]);
  }
  if (storage_stream && p_cuStreamDestroy)
    (void)p_cuStreamDestroy(storage_stream);
}

int dw_cuda_event_record(dw_cuevent ev, dw_custream stream) {
  if (!p_cuEventRecord) return -1;
  dw_curesult rc = p_cuEventRecord(ev, stream);
  if (rc != 0) log_cu_err("cuEventRecord", rc);
  return rc;
}

int dw_cuda_stream_wait_event(dw_custream stream, dw_cuevent ev) {
  if (!p_cuStreamWaitEvent) return -1;
  dw_curesult rc = p_cuStreamWaitEvent(stream, ev, 0);
  if (rc != 0) log_cu_err("cuStreamWaitEvent", rc);
  return rc;
}

int dw_cuda_event_synchronize(dw_cuevent ev) {
  if (!p_cuEventSynchronize) return -1;
  dw_curesult rc = p_cuEventSynchronize(ev);
  if (rc != 0) log_cu_err("cuEventSynchronize", rc);
  return rc;
}

int dw_cuda_stream_synchronize(dw_custream stream) {
  if (!p_cuStreamSynchronize) return -1;
  dw_curesult rc = p_cuStreamSynchronize(stream);
  if (rc != 0) log_cu_err("cuStreamSynchronize", rc);
  return rc;
}

DW_EXPORT int dw_cuda_available(void) { return dw_cuda_is_available(); }
DW_EXPORT int dw_cuda_init_fatbin(const char* path) {
  return dw_cuda_load_bundle(path);
}
