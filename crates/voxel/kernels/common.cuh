// The definitions every kernel source of the voxel engine starts with: the engine prepends this
// file to each source before NVRTC compiles it (NVRTC has no include path of its own here).
//
// REAL is the floating point type of a precision's fields, `float` or `double`, given by the
// compile options (`-DREAL=float` or `-DREAL=double`). The engine's other constants come as
// options too, from the Rust constants they must agree with (crates/voxel/src/cuda/mod.rs):
// EXTREMUM_BLOCKS, the blocks of a fixed-order extremum's first pass; COARSEST, the most cells
// along each axis of the multigrid's coarsest level; COARSEST_THREADS, the threads of its block;
// BRICK and LANES, the shape of the sums per brick (reduce.cuh).

#if !defined(REAL) || !defined(EXTREMUM_BLOCKS) || !defined(COARSEST) || !defined(COARSEST_THREADS)
#error "REAL, EXTREMUM_BLOCKS, COARSEST, COARSEST_THREADS: undefined"
#endif

static_assert(COARSEST * COARSEST * COARSEST <= COARSEST_THREADS,
              "a thread per cell of the coarsest level");

typedef unsigned int u32;
typedef unsigned long long u64;

// The volume source of the tissue cell of the voxel `v` of the tissue fraction `t` in REAL (the
// host's `VolumeSource::at`): `rate t volume` in double where the voxel's bit of `voxels` is set
// (the bit `v % 64` of the word `v / 64`), else 0, rounded to REAL once. The build of the flows
// takes it into each cell's continuity residual, the sweep into each cell's out-flows: the same
// bits from the same voxel's bit and fraction.
__device__ __forceinline__ REAL volume_source(const u64* voxels, double rate, double volume, u64 v,
                                              float t) {
    const bool on = (voxels[v / 64] >> (v % 64)) & 1;
    return (REAL)(on ? rate * (double)t * volume : 0.0);
}

// A transport slot's word (crates/voxel/src/transport/device_plan.rs): a node's has its top bit
// set; a tissue cell's is the bits of its tissue fraction, a float in (0, 1] whose bit 30 is
// always 0, with SLOT_BEADS (bit 30) set where the cell has bead links, so that a cell without
// loads no record of them. A tissue cell's fraction is `slot_tissue` of its word.
constexpr u32 SLOT_BEADS = 0x40000000u;
__device__ __forceinline__ float slot_tissue(u32 w) { return __uint_as_float(w & ~SLOT_BEADS); }

// The images of a run's output leave the device a chunk of blocks at a time, no image's level 0
// held whole (crates/voxel/src/transport/pyramid.rs): a block is PARTITION_ALIGN voxels of level
// 0 along each axis, the blocks in the order of the voxels of their level (x fastest), and a
// chunk's level 0 is its blocks' voxels block after block, each block's x fastest, LEVEL_BLOCK
// values a block (none read for a voxel outside the grid). The Rust `LevelChunk`, field for field.
struct LevelChunk {
    u64 nx, ny, nz;  // level 0's voxels along x, y and z
    u64 bx, by;      // the blocks along x and y
    u64 first;       // the chunk's first block
    u64 count;       // its blocks
};
constexpr u64 LEVEL_BLOCK = (u64)PARTITION_ALIGN * PARTITION_ALIGN * PARTITION_ALIGN;
// No voxel: the value `t` of a chunk outside the grid.
constexpr u64 NO_VOXEL = ~0ull;

// The voxel of level 0 of the value `t` (below `c.count * LEVEL_BLOCK`) of the chunk `c`, its
// index x fastest, NO_VOXEL where it is outside the grid.
__device__ __forceinline__ u64 chunk_voxel(const LevelChunk& c, u64 t) {
    const u64 b = c.first + t / LEVEL_BLOCK, in = t % LEVEL_BLOCK;
    const u64 side = PARTITION_ALIGN;
    const u64 i = (b % c.bx) * side + in % side;
    const u64 j = ((b / c.bx) % c.by) * side + (in / side) % side;
    const u64 k = (b / (c.bx * c.by)) * side + in / (side * side);
    return i < c.nx && j < c.ny && k < c.nz ? i + c.nx * (j + c.ny * k) : NO_VOXEL;
}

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
// and +z, of the type C, and the values, of the type X (T unless given), each taken as T, the
// type of the sum.
template <typename C, typename T, typename X = T>
__device__ __forceinline__ T off_diagonal(u64 i, u64 j, u64 k, u64 at, u64 nx, u64 ny, u64 nz,
                                          const C* f0, const C* f1, const C* f2, const X* x) {
    const u64 sy = nx, sz = nx * ny;
    T sum = 0;
    if (i > 0) sum += (T)f0[at - 1] * (T)x[at - 1];
    if (i + 1 < nx) sum += (T)f0[at] * (T)x[at + 1];
    if (j > 0) sum += (T)f1[at - sy] * (T)x[at - sy];
    if (j + 1 < ny) sum += (T)f1[at] * (T)x[at + sy];
    if (k > 0) sum += (T)f2[at - sz] * (T)x[at - sz];
    if (k + 1 < nz) sum += (T)f2[at] * (T)x[at + sz];
    return sum;
}
