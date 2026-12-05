// The definitions every kernel source of the voxel engine starts with: the engine prepends this
// file to each source before NVRTC compiles it (NVRTC has no include path of its own here).
//
// REAL is the floating point type of a precision's fields, `float` or `double`, given by the
// compile options (`-DREAL=float` or `-DREAL=double`). The engine's other constants come as
// options too, from the Rust constants they must agree with (crates/voxel/src/cuda/mod.rs):
// DOT_THREADS and DOT_BLOCKS, the shape of the dot product; COARSEST, the most cells along each
// axis of the multigrid's coarsest level; COARSEST_THREADS, the threads of its block;
// TRANSPORT_THREADS, the threads of a block of the transport's kernels.

#if !defined(REAL) || !defined(DOT_THREADS) || !defined(DOT_BLOCKS) || !defined(COARSEST) || \
    !defined(COARSEST_THREADS) || !defined(TRANSPORT_THREADS)
#error "REAL, DOT_THREADS, DOT_BLOCKS, COARSEST, COARSEST_THREADS, TRANSPORT_THREADS: undefined"
#endif

static_assert(COARSEST * COARSEST * COARSEST <= COARSEST_THREADS,
              "a thread per cell of the coarsest level");

typedef unsigned int u32;
typedef unsigned long long u64;

// The 3D kernels run a thread per cell along x (or per second cell, a red-black half sweep),
// a block row per (y, z): blockIdx.y is j and blockIdx.z is k.

// The cell along x of the thread, a linear index of the x row of blocks.
__device__ __forceinline__ u64 row_thread() {
    return (u64)blockIdx.x * blockDim.x + threadIdx.x;
}

// The index of cell (i, j, k) of a grid of nx by ny cells, x fastest.
__device__ __forceinline__ u64 cell(u64 i, u64 j, u64 k, u64 nx, u64 ny) {
    return i + nx * (j + ny * k);
}

// The sum of the conductances times the values `x` of the six neighbours of cell (i, j, k) at
// index `at` of a grid of nx by ny by nz cells, in the order -x, +x, -y, +y, -z, +z (that of the
// CPU): `f0`, `f1` and `f2` the conductances between each cell and its neighbour along +x, +y
// and +z, of the type C, each taken as T, the type of the values and of the sum.
template <typename C, typename T>
__device__ __forceinline__ T off_diagonal(u64 i, u64 j, u64 k, u64 at, u64 nx, u64 ny, u64 nz,
                                          const C* f0, const C* f1, const C* f2, const T* x) {
    const u64 sy = nx, sz = nx * ny;
    T sum = 0;
    if (i > 0) sum += (T)f0[at - 1] * x[at - 1];
    if (i + 1 < nx) sum += (T)f0[at] * x[at + 1];
    if (j > 0) sum += (T)f1[at - sy] * x[at - sy];
    if (j + 1 < ny) sum += (T)f1[at] * x[at + sy];
    if (k > 0) sum += (T)f2[at - sz] * x[at - sz];
    if (k + 1 < nz) sum += (T)f2[at] * x[at + sz];
    return sum;
}
