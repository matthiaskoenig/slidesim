// The perfusion's finest level as the multigrid's (multigrid.cu, which comes before this file):
// the coefficients of the conductance operator (`Fine`, wells.cu): the faces in double whatever
// the precision, each cell's diagonal recomputed from them and its wells, read as REAL. The
// kernels `<name>_fine` are multigrid.cu's `<name>` on the finest level.

// The diagonal of the cell (i, j, k) at `at` of the grid of nx by ny by nz voxels as REAL.
__device__ __forceinline__ REAL diagonal(const Fine& op, u64 i, u64 j, u64 k, u64 at, u64 nx,
                                         u64 ny, u64 nz) {
    if (op.diagonal != nullptr) return op.diagonal[at];
    return (REAL)fine_diagonal(op, i, j, k, at, nx, ny, nz);
}

// Whether the cell (i, j, k) at `at` is an unknown: its diagonal as REAL above 0.
__device__ __forceinline__ bool unknown(const Fine& op, u64 i, u64 j, u64 k, u64 at, u64 nx,
                                        u64 ny, u64 nz) {
    if (op.diagonal != nullptr) return op.diagonal[at] > (REAL)0;
    return fine_unknown<REAL>(op, i, j, k, at, nx, ny, nz);
}

// The sum of the faces' conductances (in double, taken as REAL) times the iterates `x` of the
// neighbours of the cell (i, j, k) at `at`, in REAL.
__device__ __forceinline__ REAL off_of(const Fine& op, u64 i, u64 j, u64 k, u64 at, u64 nx,
                                       u64 ny, u64 nz, const REAL* x) {
    return off_diagonal<double, REAL>(i, j, k, at, nx, ny, nz, op.face[0], op.face[1],
                                      op.face[2], x);
}

extern "C" __global__ void half_sweep_fine(u32 nx, u32 ny, u32 nz, u32 colour, Fine op,
                                           const REAL* b, REAL* x) {
    half_sweep_t(nx, ny, nz, colour, op, b, x);
}

extern "C" __global__ void residual_restrict_fine(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                                  Fine op, const REAL* b, const REAL* x,
                                                  REAL* coarse_b) {
    residual_restrict_t(nx, ny, nz, cx, cy, cz, op, b, x, coarse_b);
}

extern "C" __global__ void prolong_fine(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, Fine op,
                                        const REAL* coarse_x, REAL* x) {
    prolong_t(nx, ny, nz, cx, cy, op, coarse_x, x);
}

extern "C" __global__ void __launch_bounds__(COARSEST_THREADS)
    coarsest_fine(u32 nx, u32 ny, u32 nz, u32 half_sweeps, Fine op, const REAL* b, REAL* x) {
    coarsest_t(nx, ny, nz, half_sweeps, op, b, x);
}

// The finest level as a coarse level is built from it, each value recomputed from `op`: the
// faces that join two unknowns (`open_face`), each voxel's faces to held voxels (`held_sum`) and
// its wells' links (the CPU's `Tissue::held` and `Tissue::well`).
struct FineSource {
    const Fine& op;
    u64 nx, ny, nz;

    __device__ __forceinline__ bool inside(u64 i, u64 j, u64 k) const {
        return i < nx && j < ny && k < nz;
    }
    __device__ __forceinline__ double face(u32 d, u64 i, u64 j, u64 k) const {
        if (!inside(i, j, k)) return 0.0;
        return open_face(op, d, i, j, k, cell(i, j, k, nx, ny), nx, ny, nz);
    }
    __device__ __forceinline__ double held(u64 i, u64 j, u64 k) const {
        if (!inside(i, j, k)) return 0.0;
        return held_sum(op, i, j, k, cell(i, j, k, nx, ny), nx, ny, nz);
    }
    __device__ __forceinline__ double well(u64 i, u64 j, u64 k) const {
        if (!inside(i, j, k)) return 0.0;
        double well, flow;
        well_links(op, (u32)i, (u32)j, (u32)k, cell(i, j, k, nx, ny), nullptr, well, flow);
        return well;
    }
};

extern "C" __global__ void coarsen_fine(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                        double held_scale, Fine op, REAL* c0, REAL* c1, REAL* c2,
                                        REAL* coarse_held, REAL* coarse_well) {
    const FineSource fine{op, nx, ny, nz};
    coarsen_t(cx, cy, cz, held_scale, fine, c0, c1, c2, coarse_held, coarse_well);
}

// The finest level's right-hand side `b` from the conjugate gradient's residual `r` and the
// first tree solve's nodes (`node`, a value per well; none without wells): `b = r`, and at a voxel
// with well links `b = r + sum g node[w]` over its links in the order of the balls, in double and
// then rounded to REAL.
extern "C" __global__ void load_b(u32 nx, u32 ny, u32 nz, Fine op, const double* r,
                                  const double* node, REAL* b) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    double well, flow;
    const bool linked =
        node != nullptr && well_links(op, (u32)i, (u32)j, (u32)k, at, node, well, flow);
    b[at] = linked ? (REAL)(r[at] + flow) : (REAL)r[at];
}

// The finest level's diagonal as REAL into `diagonal`, which the multigrid's kernels then read
// in place of the voxels' faces and wells' links (`Fine::diagonal`): a thread per voxel.
extern "C" __global__ void store_diagonal(u32 nx, u32 ny, u32 nz, Fine op, REAL* diagonal) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    diagonal[at] = (REAL)fine_diagonal(op, i, j, k, at, nx, ny, nz);
}
