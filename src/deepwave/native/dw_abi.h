/* dw_abi.h — Versioned flat C-struct ABI for Deepwave's factored native engine.
 *
 * Zero libtorch, zero Python.h, zero libcudart, zero libstdc++.
 * Every propagator (and every deepwave.ops primitive) crosses the Python/native
 * boundary through one self-describing DwCall struct.
 */
#ifndef DW_ABI_H
#define DW_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DW_ABI_VERSION 2

/* Feature bitmask returned by dw_cpu_features() */
#define DW_CPU_SSE2 (1u << 0)
#define DW_CPU_AVX (1u << 1)
#define DW_CPU_AVX2 (1u << 2)
#define DW_CPU_AVX512F (1u << 3)
#define DW_CPU_BASELINE_AVX2 (1u << 8)
#define DW_CPU_OPENMP (1u << 16)

#ifdef _WIN32
#define DW_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define DW_EXPORT __attribute__((visibility("default")))
#else
#define DW_EXPORT
#endif

/* Spatial kinematic core families */
enum DwCore {
  DW_CORE_SCALAR = 1,           /* Regular 2nd-order nodal grid */
  DW_CORE_STAGGERED_SCALAR = 2, /* Staggered pressure/axial-stress + velocity */
  DW_CORE_ELASTIC = 3 /* Staggered symmetric stress tensor + velocity */
};

/* Pointwise constitutive / rheology families */
enum DwRheology {
  DW_RHEO_SCALAR = 1,
  DW_RHEO_SCALAR_BORN = 2,
  DW_RHEO_ACOUSTIC = 3,
  DW_RHEO_ACOUSTIC_BORN = 4,
  DW_RHEO_ACOUSTIC_VTI = 5,
  DW_RHEO_VISCOACOUSTIC = 6,
  DW_RHEO_ELASTIC = 7,
  DW_RHEO_ELASTIC_PM = 8,
  DW_RHEO_ELASTIC_BORN = 9,
  DW_RHEO_ELASTIC_VTI = 10,
  DW_RHEO_VISCOELASTIC = 11
};

enum DwDtype { DW_F32 = 0, DW_F64 = 1 };

enum DwDirection { DW_FWD = 0, DW_BWD = 1, DW_BWD_SC = 2 };

/* Boundary face codes (axis order: [z0, z1, y0, y1, x0, x1]) */
enum DwBC {
  DW_BC_PML = 0,
  DW_BC_FREE = 1,
  DW_BC_RIGID = 2,
  DW_BC_PERIODIC = 3
};

enum DwStorageMode {
  DW_STORAGE_DEVICE = 0,
  DW_STORAGE_CPU = 1,
  DW_STORAGE_DISK = 2,
  DW_STORAGE_NONE = 3
};

/* Standalone op IDs exposed for deepwave.ops */
enum DwOpId {
  DW_OP_LAPLACIAN_CPML = 1,
  DW_OP_LAPLACIAN_CPML_ADJ = 2,
  DW_OP_STAGGERED_GRAD_CPML = 3,
  DW_OP_STAGGERED_DIV_CPML = 4,
  DW_OP_ELASTIC_STRESS_DIV = 5,
  DW_OP_ELASTIC_STRAIN_RATE = 6,
  DW_OP_APPLY_BC_SCALAR = 10,
  DW_OP_APPLY_BC_STAGGERED_P = 11,
  DW_OP_APPLY_BC_STAGGERED_V = 12,
  DW_OP_APPLY_BC_ELASTIC_S = 13,
  DW_OP_APPLY_BC_ELASTIC_V = 14,
  DW_OP_SCATTER_ADD = 20,
  DW_OP_GATHER = 21
};

/* Grid, timing, PML, boundary, and device metadata.
 * Spatial dimensions are canonicalized to 3 slots (z, y, x):
 *   1D: dims = {1, 1, nx},   pml_lo/hi = {0, 0, px0}/{1, 1, px1}
 *   2D: dims = {1, ny, nx},  pml_lo/hi = {0, py0, px0}/{1, py1, px1}
 *   3D: dims = {nz, ny, nx}
 */
typedef struct DwGrid {
  int32_t ndim;        /* 1, 2, or 3 */
  int32_t accuracy;    /* 2, 4, 6, or 8 */
  int32_t dtype;       /* DwDtype */
  int32_t is_cuda;     /* 0 = CPU, 1 = CUDA */
  int32_t device_id;   /* CUDA ordinal (unused on CPU) */
  int32_t n_threads;   /* OpenMP thread cap (0 = runtime default) */
  int32_t is_mpml;     /* 0 = 1D C-PML profiles, 1 = full-grid M-PML */
  int32_t n_mech;      /* GSLS relaxation mechanisms (1..L, 0 if elastic/iso) */
  int32_t ar_is_1d;    /* 1 if GSLS ar array is 1D[n_mech], 0 if spatial */
  int32_t has_bc;      /* 1 if any bc[0..5] != DW_BC_PML */
  int32_t bc[6];       /* [z0, z1, y0, y1, x0, x1] */
  int64_t dims[3];     /* [nz, ny, nx] */
  int64_t pml_lo[3];   /* interior start per axis [z, y, x] */
  int64_t pml_hi[3];   /* interior end (exclusive) per axis [z, y, x] */
  int64_t pml_b_lo[3]; /* backward PML interior start (for scalar wide PML) */
  int64_t pml_b_hi[3]; /* backward PML interior end (exclusive) */
  int64_t slab_hi_beg[3]; /* compact C-PML slab high-side start per axis */
  int64_t slab_shift[3];  /* compact C-PML slab shift (0 = uncompacted) */
  int64_t slab_len[3];    /* compact C-PML slab length (0 = full dims[a]) */
  int64_t n_shots;
  int64_t nt;         /* steps in this chunk */
  int64_t start_t;    /* global time-step index of chunk start */
  int64_t step_ratio; /* model-gradient sampling interval (>= 1) */
  double dt;
  double rd[3];  /* [1/dz, 1/dy, 1/dx] */
  double rd2[3]; /* [1/dz^2, 1/dy^2, 1/dx^2] */
  void* stream;  /* CUstream (torch.cuda.current_stream().cuda_stream) */
} DwGrid;

/* One sparse source or receiver channel */
typedef struct DwSurveyChannel {
  void* amplitudes; /* [nt, n_shots, n_per_shot] (or [n_shots, nt, n] packed per
                       caller) */
  const int64_t* locations; /* [n_shots, n_per_shot], negative => masked */
  int64_t n_per_shot;
  int32_t field_idx;  /* index into call->state, or -1 for pressure trace */
  int32_t stage_slot; /* propagator-defined injection/recording slot */
  double scale; /* optional scalar multiplier (e.g. -1 for pressure trace) */
} DwSurveyChannel;

/* Snapshot storage compression / dtype encoding in DwStorageSlot.compress */
#define DW_COMPRESS_NONE 0
#define DW_COMPRESS_INT8 1
#define DW_COMPRESS_BF16 2

/* One gradient-checkpoint snapshot slot */
typedef struct DwStorageSlot {
  int32_t active;   /* 1 if this slot needs save/load */
  int32_t compress; /* DW_COMPRESS_NONE(0), DW_COMPRESS_INT8(1),
                       DW_COMPRESS_BF16(2) */
  void* buf_device; /* device buffer: full history (DEVICE uncomp) or 1-step
                       staging */
  void* buf_aux;    /* compressed device history OR uncompressed/compressed CPU
                       host history */
  void* buf_pinned; /* compressed device staging buffer (1 or 2 steps) for
                       CUDA CPU/DISK compressed modes */
  const char* const*
      filenames; /* [n_shots] UTF-8 paths when mode == DW_STORAGE_DISK */
  int64_t shot_bytes_uncomp; /* bytes per shot uncompressed */
  int64_t shot_bytes_comp;   /* bytes per shot compressed */
} DwStorageSlot;

/* Complete execution descriptor */
#define DW_FLAG_SKIP_POST_BC (1u << 0)
#define DW_FLAG_STORAGE_DBL_BUF (1u << 1)
#define DW_FLAG_PRESSURE_CARRIER (1u << 2)
#define DW_FLAG_VELOCITY_CARRIER (1u << 3)

typedef struct DwCall {
  int32_t abi_version; /* must equal DW_ABI_VERSION */
  int32_t core;        /* DwCore */
  int32_t rheology;    /* DwRheology */
  int32_t direction;   /* DwDirection */
  uint32_t flags;      /* propagator-specific option bits */
  DwGrid grid;

  int32_t n_state;
  void** state; /* mutable wavefields + PML + GSLS memory arrays */

  int32_t n_model;
  const void** model;          /* immutable model parameter arrays */
  uint64_t model_batched_mask; /* bit k = 1 if model[k] varies per shot */
  uint64_t model_grad_mask;    /* bit k = 1 if grad_model[k] is requested */
  void** grad_model;           /* [n_model] accumulated parameter gradients */
  void** grad_thread_scratch;  /* [n_model] optional per-shot reduction scratch
                                  (CUDA) */

  int32_t n_profiles;
  const void** profiles; /* PML profiles (1D per-axis or full-grid M-PML) */

  int32_t n_work;
  void** work; /* reusable scratch buffers (dbar/sbar/bbar/q) */

  int32_t n_sources;
  const DwSurveyChannel* sources;
  int32_t n_receivers;
  const DwSurveyChannel* receivers;

  int32_t storage_mode;        /* DwStorageMode */
  int32_t storage_compression; /* DW_COMPRESS_NONE(0), INT8(1), or BF16(2) */
  int32_t n_storage;
  const DwStorageSlot* storage;
} DwCall;

/* Exported C API */
DW_EXPORT int dw_abi_version(void);
DW_EXPORT int dw_cuda_available(void);
DW_EXPORT int dw_cuda_init_fatbin(const char* path);
DW_EXPORT int dw_execute(const DwCall* call);
DW_EXPORT int dw_op_apply(int op_id, const DwCall* call);
DW_EXPORT uint32_t dw_cpu_features(void);

#ifdef __cplusplus
}
#endif

#endif /* DW_ABI_H */
