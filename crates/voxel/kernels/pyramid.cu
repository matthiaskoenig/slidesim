// The levels of a multiscale image at an output time, made on the device (crates/voxel/src/
// transport/pyramid.rs): the host's `store::multiscale::coarse_levels` operation for operation,
// so each level is its bits. The run's one pyramid makes them for every image in turn: a field's
// from the transport's values, and an image whose level 0 another kernel wrote into the
// pyramid's level 0 (a cell state's, the MRI's, the CT's).
//
// A field's level 0 is the concentration of each voxel's blood as a `float` (the value of its
// cell's slot, `f32::NAN`'s bits where the voxel is no cell or its value is NaN); an image's
// level 0 is as written. A coarse voxel holds the weighted mean of the up to 8 voxels of the finer
// level in its block: the weight of a voxel of level 0 is, for a field, its blood volume fraction
// `(float)(porosity * tissue)`, for an image `(float)(share * tissue)` (the share of its
// compartment) or 1 for a plain one (its tissue fraction the bits of its slot's word), none for
// a NaN value or (but plain) no cell; the weight of a coarse voxel is the sum of those of its
// block. The sums run in double over the block in z, then y, then x, as the host's; a level is
// written as `float`, NaN where its weight is 0. Compiled without fused multiply-adds
// (--fmad=false), so each product and sum rounds as the CPU's do. No value is written by two
// threads and there is no atomic: the levels are the same bits on every run.
//
// `top` makes levels 0 (of a field), 1 and 2, a thread per voxel of level 2 (its 4 x 4 x 4
// voxels of level 0), level 1 recomputed by each thread from level 0 and kept in no buffer;
// `coarser` makes each further level from the one before, kept in double.

#ifndef PYRAMID_THREADS
#error "the engine defines PYRAMID_THREADS, the threads of a block of the pyramid's kernels"
#endif

// No cell (`transport::plan::NONE`).
constexpr u32 NONE = 0xffffffffu;

// The NaN of the host's levels: `f32::NAN` and `f64::NAN`, the bits Rust writes, which a
// conversion on the device does not keep (it gives the canonical 0x7fffffff).
__device__ __forceinline__ float nan_f() { return __int_as_float(0x7fc00000); }
__device__ __forceinline__ double nan_d() { return __longlong_as_double(0x7ff8000000000000ll); }

// The arguments of `top`: the Rust `transport::pyramid::TopArg`, field for field, 8 bytes each.
struct Top {
    const REAL* u;     // per slot: the field's concentration, or null for an image
    const float* in0;  // an image's level 0, or null for a field
    const u32* slot;   // per voxel of level 0: its slot, NONE where it is no cell
    const u32* word;   // per slot: a tissue cell's fraction's bits
    double share;      // the share of the tissue fraction a weight is: a field's porosity
    u64 plain;         // 1 where an image's coarse levels are plain means
    u64 nx, ny, nz;    // the voxels of level 0 along x, y and z
    float* out0;       // level 0, or null where it is not written
    float* out1;       // level 1, or null
    float* out2;       // level 2, or null (also where there is none)
    double* v2;        // level 2's means in double, or null where no level follows it
    double* w2;        // level 2's weights in double, or null
};
static_assert(sizeof(Top) == 14 * 8, "the Rust TopArg");

// A mean and its weight.
struct Mean {
    double value;
    double weight;
};

// The voxel (i, j, k) of level 1, from its block of level 0, whose voxels it writes to `out0`
// where that is not null.
__device__ Mean level_one(const Top& a, u64 i, u64 j, u64 k) {
    double sum = 0.0, w = 0.0;
    const u64 kk_end = min(2 * k + 2, a.nz), jj_end = min(2 * j + 2, a.ny),
              ii_end = min(2 * i + 2, a.nx);
    for (u64 kk = 2 * k; kk < kk_end; ++kk) {
        for (u64 jj = 2 * j; jj < jj_end; ++jj) {
            for (u64 ii = 2 * i; ii < ii_end; ++ii) {
                const u64 n = ii + a.nx * (jj + a.ny * kk);
                const u32 s = a.slot[n];
                float value = nan_f();
                double wn = 0.0;
                if (a.in0 != nullptr) {
                    // An image: its level 0 as written, each voxel weighted by its compartment
                    // (none where it holds no cell) or plainly.
                    value = a.in0[n];
                    if (!isnan(value)) {
                        if (a.plain != 0) {
                            wn = 1.0;
                        } else if (s != NONE) {
                            const double tissue = (double)__uint_as_float(a.word[s]);
                            wn = (double)(float)(a.share * tissue);
                        }
                    }
                } else if (s != NONE) {
                    value = (float)a.u[s];
                    const double tissue = (double)__uint_as_float(a.word[s]);
                    // A NaN concentration (a state that diverged) is the host's NaN, unweighted.
                    if (isnan(value)) {
                        value = nan_f();
                    } else {
                        wn = (double)(float)(a.share * tissue);
                    }
                }
                if (a.out0 != nullptr) a.out0[n] = value;
                if (wn > 0.0) {
                    sum += wn * (double)value;
                    w += wn;
                }
            }
        }
    }
    return Mean{w > 0.0 ? sum / w : nan_d(), w};
}

// Levels 0, 1 and 2: a thread per voxel of level 2, over its block of level 1, each of whose
// voxels it makes from level 0 ([`level_one`]) and writes to `out1` where that is not null.
extern "C" __global__ void __launch_bounds__(PYRAMID_THREADS) top(const Top a) {
    const u64 nx1 = (a.nx + 1) / 2, ny1 = (a.ny + 1) / 2, nz1 = (a.nz + 1) / 2;
    const u64 nx2 = (nx1 + 1) / 2, ny2 = (ny1 + 1) / 2, nz2 = (nz1 + 1) / 2;
    const u64 t = (u64)blockIdx.x * PYRAMID_THREADS + threadIdx.x;
    if (t >= nx2 * ny2 * nz2) return;
    const u64 i = t % nx2, j = (t / nx2) % ny2, k = t / (nx2 * ny2);
    double sum = 0.0, w = 0.0;
    const u64 kk_end = min(2 * k + 2, nz1), jj_end = min(2 * j + 2, ny1),
              ii_end = min(2 * i + 2, nx1);
    for (u64 kk = 2 * k; kk < kk_end; ++kk) {
        for (u64 jj = 2 * j; jj < jj_end; ++jj) {
            for (u64 ii = 2 * i; ii < ii_end; ++ii) {
                const Mean m = level_one(a, ii, jj, kk);
                if (a.out1 != nullptr) {
                    a.out1[ii + nx1 * (jj + ny1 * kk)] = m.weight > 0.0 ? (float)m.value : nan_f();
                }
                if (m.weight > 0.0) {
                    sum += m.weight * m.value;
                    w += m.weight;
                }
            }
        }
    }
    const double value = w > 0.0 ? sum / w : nan_d();
    if (a.out2 != nullptr) a.out2[t] = w > 0.0 ? (float)value : nan_f();
    if (a.v2 != nullptr) {
        a.v2[t] = value;
        a.w2[t] = w;
    }
}

// The next level from a level of nx by ny by nz voxels, its means `v` and weights `w` in double:
// a thread per voxel of the next, its mean as `float` to `out` and in double to `cv` and `cw`
// where they are not null (a level follows it).
extern "C" __global__ void __launch_bounds__(PYRAMID_THREADS)
    coarser(const double* v, const double* w, u64 nx, u64 ny, u64 nz, float* out, double* cv,
            double* cw) {
    const u64 cx = (nx + 1) / 2, cy = (ny + 1) / 2, cz = (nz + 1) / 2;
    const u64 t = (u64)blockIdx.x * PYRAMID_THREADS + threadIdx.x;
    if (t >= cx * cy * cz) return;
    const u64 i = t % cx, j = (t / cx) % cy, k = t / (cx * cy);
    double sum = 0.0, ws = 0.0;
    const u64 kk_end = min(2 * k + 2, nz), jj_end = min(2 * j + 2, ny), ii_end = min(2 * i + 2, nx);
    for (u64 kk = 2 * k; kk < kk_end; ++kk) {
        for (u64 jj = 2 * j; jj < jj_end; ++jj) {
            for (u64 ii = 2 * i; ii < ii_end; ++ii) {
                const u64 n = ii + nx * (jj + ny * kk);
                const double wn = w[n];
                if (wn > 0.0) {
                    sum += wn * v[n];
                    ws += wn;
                }
            }
        }
    }
    const double value = ws > 0.0 ? sum / ws : nan_d();
    out[t] = ws > 0.0 ? (float)value : nan_f();
    if (cv != nullptr) {
        cv[t] = value;
        cw[t] = ws;
    }
}
