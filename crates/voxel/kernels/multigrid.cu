// The geometric multigrid of the perfusion's tissue block on the device: the build of the coarse
// levels and the V-cycle's kernels, the iterates and right-hand sides in REAL. The same rules as
// the CPU's multigrid (crates/voxel/src/perfusion/multigrid.rs), which is their reference: the
// same sums in the same order, red-black Gauss-Seidel in place (a cell's update reads no cell of
// its own colour).
//
// Each level is a grid of cells, x fastest; a coarse cell (ic, jc, kc) has the children
// (2 ic + a, 2 jc + b, 2 kc + c) of the next finer level that lie in it (the last coarse cell of
// an odd side has a single child along it): a child outside the finer level counts 0.
//
// The coefficients of the finest level are the conductance operator's (`Fine`, wells.cu, which
// comes before this file): the faces in double whatever the precision, each cell's diagonal
// recomputed from them and its wells, read as REAL. The kernels of a level are templates on its
// operator: `<name>_fine` takes the finest level's `Fine`, `<name>` a coarse level's diagonal and
// faces in REAL (`Coarse`).

// A coarse level's coefficients: its diagonal and its faces towards +x, +y and +z, in REAL.
struct Coarse {
    typedef REAL Face;
    const REAL* diag;
    const REAL* face[3];
};

// The diagonal of the cell (i, j, k) at `at` of a level of nx by ny by nz cells as REAL.
__device__ __forceinline__ REAL diagonal(const Coarse& op, u64, u64, u64, u64 at, u64, u64, u64) {
    return op.diag[at];
}

__device__ __forceinline__ REAL diagonal(const Fine& op, u64 i, u64 j, u64 k, u64 at, u64 nx,
                                         u64 ny, u64 nz) {
    if (op.diagonal != nullptr) return op.diagonal[at];
    return (REAL)fine_diagonal(op, i, j, k, at, nx, ny, nz);
}

// Whether the cell (i, j, k) at `at` of a level of nx by ny by nz cells is an unknown: its
// diagonal as REAL above 0.
__device__ __forceinline__ bool unknown(const Coarse& op, u64, u64, u64, u64 at, u64, u64, u64) {
    return op.diag[at] > 0;
}

__device__ __forceinline__ bool unknown(const Fine& op, u64 i, u64 j, u64 k, u64 at, u64 nx,
                                        u64 ny, u64 nz) {
    if (op.diagonal != nullptr) return op.diagonal[at] > (REAL)0;
    return fine_unknown<REAL>(op, i, j, k, at, nx, ny, nz);
}

// The Gauss-Seidel update of the unknown cells of `i + j + k` of parity `colour`, in place: a
// thread per second cell along x.
template <typename Op>
__device__ __forceinline__ void half_sweep_t(u32 nx, u32 ny, u32 nz, u32 colour, const Op& op,
                                             const REAL* b, REAL* x) {
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 i = 2 * row_thread() + ((colour + j + k) & 1);
    if (i >= nx) return;
    const u64 at = cell(i, j, k, nx, ny);
    const REAL d = diagonal(op, i, j, k, at, nx, ny, nz);
    if (d > 0) {
        x[at] = (b[at] + off_diagonal<typename Op::Face, REAL>(i, j, k, at, nx, ny, nz, op.face[0],
                                                               op.face[1], op.face[2], x)) /
                d;
    }
}

extern "C" __global__ void half_sweep_fine(u32 nx, u32 ny, u32 nz, u32 colour, Fine op,
                                           const REAL* b, REAL* x) {
    half_sweep_t(nx, ny, nz, colour, op, b, x);
}

extern "C" __global__ void half_sweep(u32 nx, u32 ny, u32 nz, u32 colour, const REAL* diag,
                                      const REAL* f0, const REAL* f1, const REAL* f2,
                                      const REAL* b, REAL* x) {
    half_sweep_t(nx, ny, nz, colour, Coarse{diag, {f0, f1, f2}}, b, x);
}

// The residual `b - A x` of cell (i, j, k) of a level of nx by ny by nz cells, 0 where the cell
// is no unknown or outside the level.
template <typename Op>
__device__ __forceinline__ REAL residual(u64 i, u64 j, u64 k, u64 nx, u64 ny, u64 nz,
                                         const Op& op, const REAL* b, const REAL* x) {
    if (i >= nx || j >= ny || k >= nz) return 0;
    const u64 at = cell(i, j, k, nx, ny);
    const REAL d = diagonal(op, i, j, k, at, nx, ny, nz);
    if (!(d > 0)) return 0;
    return b[at] - (d * x[at] - off_diagonal<typename Op::Face, REAL>(i, j, k, at, nx, ny, nz,
                                                                      op.face[0], op.face[1],
                                                                      op.face[2], x));
}

// The residual of a level of nx by ny by nz cells summed over the children of each cell of the
// coarse level of cx by cy by cz cells into its right-hand side `coarse_b`: a thread per coarse
// cell.
template <typename Op>
__device__ __forceinline__ void residual_restrict_t(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy,
                                                    u32 cz, const Op& op, const REAL* b,
                                                    const REAL* x, REAL* coarse_b) {
    const u64 ic = row_thread();
    if (ic >= cx) return;
    const u64 jc = blockIdx.y, kc = blockIdx.z;
    REAL sum = 0;
    for (u32 c = 0; c < 2; c++) {
        for (u32 bb = 0; bb < 2; bb++) {
            const u64 j = 2 * jc + bb, k = 2 * kc + c;
            if (j < ny && k < nz) {
                sum += residual(2 * ic, j, k, nx, ny, nz, op, b, x) +
                       residual(2 * ic + 1, j, k, nx, ny, nz, op, b, x);
            }
        }
    }
    coarse_b[cell(ic, jc, kc, cx, cy)] = sum;
}

extern "C" __global__ void residual_restrict_fine(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                                  Fine op, const REAL* b, const REAL* x,
                                                  REAL* coarse_b) {
    residual_restrict_t(nx, ny, nz, cx, cy, cz, op, b, x, coarse_b);
}

extern "C" __global__ void residual_restrict(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                             const REAL* diag, const REAL* f0, const REAL* f1,
                                             const REAL* f2, const REAL* b, const REAL* x,
                                             REAL* coarse_b) {
    residual_restrict_t(nx, ny, nz, cx, cy, cz, Coarse{diag, {f0, f1, f2}}, b, x, coarse_b);
}

// The coarse level's iterate `coarse_x` (cx by cy cells in a row and a layer) added to each of
// its cells' children that is an unknown: a thread per cell of the level of nx by ny by nz.
template <typename Op>
__device__ __forceinline__ void prolong_t(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, const Op& op,
                                          const REAL* coarse_x, REAL* x) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    if (!unknown(op, i, j, k, at, nx, ny, nz)) return;
    x[at] += coarse_x[cell(i / 2, j / 2, k / 2, cx, cy)];
}

extern "C" __global__ void prolong_fine(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, Fine op,
                                        const REAL* coarse_x, REAL* x) {
    prolong_t(nx, ny, nz, cx, cy, op, coarse_x, x);
}

extern "C" __global__ void prolong(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, const REAL* diag,
                                   const REAL* coarse_x, REAL* x) {
    prolong_t(nx, ny, nz, cx, cy, Coarse{diag, {nullptr, nullptr, nullptr}}, coarse_x, x);
}

// The coarsest level's solve: `half_sweeps` half sweeps of alternating colours from red, one
// block of COARSEST_THREADS threads, a thread per cell (at most COARSEST^3 cells).
template <typename Op>
__device__ __forceinline__ void coarsest_t(u32 nx, u32 ny, u32 nz, u32 half_sweeps, const Op& op,
                                           const REAL* b, REAL* x) {
    const u64 at = threadIdx.x;
    const bool mine = at < (u64)nx * ny * nz;
    const u64 i = at % nx, j = at / nx % ny, k = at / ((u64)nx * ny);
    const REAL d = mine ? diagonal(op, i, j, k, at, nx, ny, nz) : 0;
    for (u32 h = 0; h < half_sweeps; h++) {
        if (mine && d > 0 && ((i + j + k) & 1) == (h & 1)) {
            x[at] = (b[at] + off_diagonal<typename Op::Face, REAL>(i, j, k, at, nx, ny, nz,
                                                                   op.face[0], op.face[1],
                                                                   op.face[2], x)) /
                    d;
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(COARSEST_THREADS)
    coarsest_fine(u32 nx, u32 ny, u32 nz, u32 half_sweeps, Fine op, const REAL* b, REAL* x) {
    coarsest_t(nx, ny, nz, half_sweeps, op, b, x);
}

extern "C" __global__ void __launch_bounds__(COARSEST_THREADS)
    coarsest(u32 nx, u32 ny, u32 nz, u32 half_sweeps, const REAL* diag, const REAL* f0,
             const REAL* f1, const REAL* f2, const REAL* b, REAL* x) {
    coarsest_t(nx, ny, nz, half_sweeps, Coarse{diag, {f0, f1, f2}}, b, x);
}

// The value of cell (i, j, k) of `v` on a level of nx by ny by nz cells, 0 outside it.
template <typename C>
__device__ __forceinline__ double value(const C* v, u64 i, u64 j, u64 k, u64 nx, u64 ny,
                                        u64 nz) {
    return (i < nx && j < ny && k < nz) ? (double)v[cell(i, j, k, nx, ny)] : 0.0;
}

// The level a coarse level is built from, its cells of nx by ny by nz read as double, 0 outside
// it: a coarse level's faces, held faces and wells from arrays (the held faces and wells in the
// iterate's and right-hand side's arrays while the levels are built).
struct CoarseSource {
    const REAL* f[3];
    const REAL* held_faces;
    const REAL* wells;
    u64 nx, ny, nz;

    __device__ __forceinline__ double face(u32 d, u64 i, u64 j, u64 k) const {
        return value(f[d], i, j, k, nx, ny, nz);
    }
    __device__ __forceinline__ double held(u64 i, u64 j, u64 k) const {
        return value(held_faces, i, j, k, nx, ny, nz);
    }
    __device__ __forceinline__ double well(u64 i, u64 j, u64 k) const {
        return value(wells, i, j, k, nx, ny, nz);
    }
};

// The finest level as a coarse level is built from it, each value recomputed from `op`: the
// faces that join two unknowns (`open_face`), each voxel's faces to bead voxels (`held_sum`) and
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

// The coarse level of cx by cy by cz cells from its finer level `fine`: each coarse face half the
// sum of the fine faces on it (up to 4), the held faces (to bead voxels) as the sum of the
// children's times `held_scale`, the wells as their sum; the sums in double. A thread per coarse
// cell.
template <typename Source>
__device__ __forceinline__ void coarsen_t(u32 cx, u32 cy, u32 cz, double held_scale,
                                          const Source& fine, REAL* c0, REAL* c1, REAL* c2,
                                          REAL* coarse_held, REAL* coarse_well) {
    const u64 ic = row_thread();
    if (ic >= cx) return;
    const u64 jc = blockIdx.y, kc = blockIdx.z;
    const u64 i = 2 * ic, j = 2 * jc, k = 2 * kc;
    double faces[3] = {0.0, 0.0, 0.0};
    for (u32 a = 0; a < 2; a++) {
        for (u32 b = 0; b < 2; b++) {
            // The fine faces on the coarse cell's upper face along each axis.
            faces[0] += fine.face(0, i + 1, j + a, k + b);
            faces[1] += fine.face(1, i + a, j + 1, k + b);
            faces[2] += fine.face(2, i + a, j + b, k + 1);
        }
    }
    double h = 0.0, w = 0.0;
    for (u32 c = 0; c < 2; c++) {
        for (u32 b = 0; b < 2; b++) {
            for (u32 a = 0; a < 2; a++) {
                h += fine.held(i + a, j + b, k + c);
                w += fine.well(i + a, j + b, k + c);
            }
        }
    }
    const u64 at = cell(ic, jc, kc, cx, cy);
    c0[at] = (REAL)(0.5 * faces[0]);
    c1[at] = (REAL)(0.5 * faces[1]);
    c2[at] = (REAL)(0.5 * faces[2]);
    coarse_held[at] = (REAL)(held_scale * h);
    coarse_well[at] = (REAL)w;
}

extern "C" __global__ void coarsen_fine(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                        double held_scale, Fine op, REAL* c0, REAL* c1, REAL* c2,
                                        REAL* coarse_held, REAL* coarse_well) {
    const FineSource fine{op, nx, ny, nz};
    coarsen_t(cx, cy, cz, held_scale, fine, c0, c1, c2, coarse_held, coarse_well);
}

extern "C" __global__ void coarsen(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                   double held_scale, const REAL* f0, const REAL* f1,
                                   const REAL* f2, const REAL* held, const REAL* well, REAL* c0,
                                   REAL* c1, REAL* c2, REAL* coarse_held, REAL* coarse_well) {
    const CoarseSource fine{{f0, f1, f2}, held, well, nx, ny, nz};
    coarsen_t(cx, cy, cz, held_scale, fine, c0, c1, c2, coarse_held, coarse_well);
}

// The diagonal of a coarse level: its held faces and wells plus the faces to its six neighbours.
extern "C" __global__ void coarse_diag(u32 cx, u32 cy, u32 cz, const REAL* c0, const REAL* c1,
                                       const REAL* c2, const REAL* held, const REAL* well,
                                       REAL* diag) {
    const u64 ic = row_thread();
    if (ic >= cx) return;
    const u64 jc = blockIdx.y, kc = blockIdx.z;
    const u64 at = cell(ic, jc, kc, cx, cy);
    const u64 ijk[3] = {ic, jc, kc};
    const u64 stride[3] = {1, (u64)cx, (u64)cx * cy};
    const REAL* face[3] = {c0, c1, c2};
    double sum = (double)held[at] + (double)well[at];
    for (u32 d = 0; d < 3; d++) {
        if (ijk[d] > 0) sum += (double)face[d][at - stride[d]];
        sum += (double)face[d][at];
    }
    diag[at] = (REAL)sum;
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
