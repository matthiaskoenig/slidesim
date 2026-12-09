// The levels of a multiscale image at an output time made on the device up to the alignment
// (crates/voxel/src/transport/pyramid.rs): the host's `store::multiscale::coarse_levels`
// operation for operation, so each level is its bits. The run's one pyramid makes them for every
// image in turn, a chunk of blocks at a time (common.cuh's `LevelChunk`), no level 0 held whole:
// a field's level 0 gathered from the transport's values, an image's written by another kernel
// into the chunk (a cell state's, the MRI's, the CT's).
//
// A field's level 0 is the concentration of each voxel's blood as a `float` (the value of its
// cell's slot, `f32::NAN`'s bits where the voxel is no cell or its value is NaN); an image's
// level 0 is as written. A coarse voxel holds the weighted mean of the up to 8 voxels of the finer
// level in its block: the weight of a voxel of level 0 is `(float)(share * tissue)` (a field's
// blood volume fraction, its share the porosity, or an image's share of its compartment) or 1 for
// a plain image (its tissue fraction the bits of its slot's word), none for a NaN value or (but
// plain) no cell; the weight of a coarse voxel is the sum of those of its block. The sums run in
// double over the block in z, then y, then x, as the host's; a level is written as `float`, NaN
// where its weight is 0. Compiled without fused multiply-adds (--fmad=false), so each product and
// sum rounds as the CPU's do. No value is written by two threads and there is no atomic: the
// levels are the same bits on every run.
//
// `level_zero` gathers a field's level 0 of a chunk into a half of the pyramid's staging buffer,
// a thread per value of the chunk. `coarse` makes levels 1 to PYRAMID_LEVELS from the chunk's
// level 0, a block per voxel of level PYRAMID_LEVELS (its 2^PYRAMID_LEVELS voxels of level 0 per
// axis), each level's means and weights in double in the block's shared memory, and writes the
// block's record into the staging buffer: each level's voxels of the block as `float`, then level
// PYRAMID_LEVELS's mean and weight in double. The chunk's level 0 and its records leave the
// device as they are made, the host places each level's voxels and makes the coarser levels from
// level PYRAMID_LEVELS's means and weights.

#ifndef PYRAMID_THREADS
#error "the engine defines PYRAMID_THREADS, the threads of a block of `level_zero`"
#endif
#ifndef PYRAMID_LEVELS
#error "the engine defines PYRAMID_LEVELS, the levels past level 0 the device makes"
#endif
#ifndef PYRAMID_RECORD
#error "the engine defines PYRAMID_RECORD, the floats of a block's record"
#endif

static_assert(PYRAMID_LEVELS >= 2, "levels 1 and at least one after it in a block");
static_assert((1 << PYRAMID_LEVELS) == PARTITION_ALIGN, "a block of `coarse` a chunk's block");

// No cell (`transport::plan::NONE`).
constexpr u32 NONE = 0xffffffffu;

// The voxels of level 0 per axis of a block of `coarse`, and of level 1: a thread per voxel of
// level 1 of the block.
constexpr int SIDE = 1 << PYRAMID_LEVELS;
constexpr int SIDE1 = SIDE / 2;
constexpr int COARSE_THREADS = SIDE1 * SIDE1 * SIDE1;
static_assert(COARSE_THREADS <= 1024, "a block of `coarse` within the threads of a CUDA block");

// The voxels of level `l` (1 to PYRAMID_LEVELS) of a block of `coarse`, and where they start in
// its shared memory (level 1 first).
__host__ __device__ constexpr int block_voxels(int l) {
    return (SIDE >> l) * (SIDE >> l) * (SIDE >> l);
}
__host__ __device__ constexpr int block_start(int l) {
    int start = 0;
    for (int k = 1; k < l; ++k) start += block_voxels(k);
    return start;
}
constexpr int BLOCK_SHARED = block_start(PYRAMID_LEVELS + 1);

// A block's record: the voxels of levels 1 to PYRAMID_LEVELS of the block, each level after the
// one before, then from the next even float level PYRAMID_LEVELS's mean and weight in double
// (`transport::pyramid::record_floats`).
constexpr int RECORD_DOUBLES = (BLOCK_SHARED + 1) / 2 * 2;
static_assert(PYRAMID_RECORD == RECORD_DOUBLES + 4, "the Rust RECORD_FLOATS");

// The NaN of the host's levels: `f32::NAN` and `f64::NAN`, the bits Rust writes, which a
// conversion on the device does not keep (it gives the canonical 0x7fffffff).
__device__ __forceinline__ float nan_f() { return __int_as_float(0x7fc00000); }
__device__ __forceinline__ double nan_d() { return __longlong_as_double(0x7ff8000000000000ll); }

// A field's level 0 of the chunk `c` into `out`: the value of each voxel's slot `slot[n]` in `u`
// as a `float`, `f32::NAN` where it is no cell, its value is NaN or it is outside the grid.
extern "C" __global__ void __launch_bounds__(PYRAMID_THREADS)
    level_zero(const REAL* u, const u32* slot, const LevelChunk c, float* out) {
    const u64 t = (u64)blockIdx.x * PYRAMID_THREADS + threadIdx.x;
    if (t >= c.count * LEVEL_BLOCK) return;
    const u64 n = chunk_voxel(c, t);
    const u32 s = n == NO_VOXEL ? NONE : slot[n];
    float value = nan_f();
    if (s != NONE) {
        value = (float)u[s];
        // A NaN concentration (a state that diverged) is the host's NaN.
        if (isnan(value)) value = nan_f();
    }
    out[t] = value;
}

// The arguments of `coarse`: the Rust `transport::pyramid::CoarseArg`, field for field, 8 bytes
// each.
struct Coarse {
    const float* in0;   // level 0 of the chunk of the launch's blocks (`LevelChunk`)
    const u32* slot;    // per voxel of level 0: its slot, NONE where it is no cell
    const u32* word;    // per slot: a tissue cell's fraction's bits
    double share;       // the share of the tissue fraction a weight is: a field's porosity
    u64 plain;          // 1 where the coarse levels are plain means
    u64 dims[PYRAMID_LEVELS + 1][3];  // the voxels of each level along x, y and z
    u64 first;          // the voxel of level PYRAMID_LEVELS of the launch's first block
    float* records;     // a record per block of the launch
};
static_assert(sizeof(Coarse) == (7 + 3 * (PYRAMID_LEVELS + 1)) * 8, "the Rust CoarseArg");

// The weight of the voxel `n` of level 0 of value `value`.
__device__ __forceinline__ double weight_zero(const Coarse& a, u64 n, float value) {
    if (isnan(value)) return 0.0;
    if (a.plain != 0) return 1.0;
    const u32 s = a.slot[n];
    if (s == NONE) return 0.0;
    return (double)(float)(a.share * (double)slot_tissue(a.word[s]));
}

// Levels 1 to PYRAMID_LEVELS of the block of level 0 of the voxel `first + blockIdx.x` of level
// PYRAMID_LEVELS, into its record: a thread per voxel of level 1 of the block, then fewer per
// level; a voxel outside its level has no weight, as a block's voxel the host leaves out (its
// value in the record NaN, which the host does not read).
extern "C" __global__ void __launch_bounds__(COARSE_THREADS) coarse(const Coarse a) {
    __shared__ double means[BLOCK_SHARED];
    __shared__ double weights[BLOCK_SHARED];
    const u64 tx = a.dims[PYRAMID_LEVELS][0], ty = a.dims[PYRAMID_LEVELS][1];
    const u64 b = a.first + blockIdx.x;
    float* record = a.records + (u64)blockIdx.x * PYRAMID_RECORD;
    const u64 bi = b % tx, bj = (b / tx) % ty, bk = b / (tx * ty);
    const int t = threadIdx.x;
    {
        const int x = t % SIDE1, y = (t / SIDE1) % SIDE1, z = t / (SIDE1 * SIDE1);
        const u64 i = bi * SIDE1 + x, j = bj * SIDE1 + y, k = bk * SIDE1 + z;
        const u64 nx = a.dims[0][0], ny = a.dims[0][1], nz = a.dims[0][2];
        double sum = 0.0, w = 0.0;
        const bool inside = i < a.dims[1][0] && j < a.dims[1][1] && k < a.dims[1][2];
        if (inside) {
            const u64 kk_end = min(2 * k + 2, nz), jj_end = min(2 * j + 2, ny),
                      ii_end = min(2 * i + 2, nx);
            for (u64 kk = 2 * k; kk < kk_end; ++kk) {
                for (u64 jj = 2 * j; jj < jj_end; ++jj) {
                    for (u64 ii = 2 * i; ii < ii_end; ++ii) {
                        const u64 n = ii + nx * (jj + ny * kk);
                        const u64 in = (ii - bi * SIDE) +
                                       SIDE * ((jj - bj * SIDE) + SIDE * (kk - bk * SIDE));
                        const float value = a.in0[(u64)blockIdx.x * LEVEL_BLOCK + in];
                        const double wn = weight_zero(a, n, value);
                        if (wn > 0.0) {
                            sum += wn * (double)value;
                            w += wn;
                        }
                    }
                }
            }
        }
        const double mean = w > 0.0 ? sum / w : nan_d();
        means[t] = mean;
        weights[t] = w;
        record[t] = w > 0.0 ? (float)mean : nan_f();
    }
    for (int l = 2; l <= PYRAMID_LEVELS; ++l) {
        __syncthreads();
        const int side = SIDE >> l, fine = SIDE >> (l - 1);
        if (t < block_voxels(l)) {
            const int x = t % side, y = (t / side) % side, z = t / (side * side);
            double sum = 0.0, w = 0.0;
            for (int c = 0; c < 2; ++c) {
                for (int bb = 0; bb < 2; ++bb) {
                    for (int aa = 0; aa < 2; ++aa) {
                        const int m = block_start(l - 1) + (2 * x + aa) +
                                      fine * ((2 * y + bb) + fine * (2 * z + c));
                        const double wn = weights[m];
                        if (wn > 0.0) {
                            sum += wn * means[m];
                            w += wn;
                        }
                    }
                }
            }
            const double mean = w > 0.0 ? sum / w : nan_d();
            means[block_start(l) + t] = mean;
            weights[block_start(l) + t] = w;
            record[block_start(l) + t] = w > 0.0 ? (float)mean : nan_f();
            if (l == PYRAMID_LEVELS) {
                double* doubles = reinterpret_cast<double*>(record + RECORD_DOUBLES);
                doubles[0] = mean;
                doubles[1] = w;
            }
        }
    }
}
