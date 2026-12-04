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
// The coefficients (diagonal and faces) of the finest level are the conductance operator's, in
// double whatever the precision, read as REAL: the kernels of a level are templates on the type
// C of its coefficients, `<name>_fine` with C double for the finest level and `<name>` with C
// REAL for the coarse levels, whose coefficients are REAL.

// The Gauss-Seidel update of the unknown cells of `i + j + k` of parity `colour`, in place: a
// thread per second cell along x.
template <typename C>
__device__ __forceinline__ void half_sweep_t(u32 nx, u32 ny, u32 nz, u32 colour, const C* diag,
                                             const C* f0, const C* f1, const C* f2,
                                             const REAL* b, REAL* x) {
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 i = 2 * row_thread() + ((colour + j + k) & 1);
    if (i >= nx) return;
    const u64 at = cell(i, j, k, nx, ny);
    const REAL d = (REAL)diag[at];
    if (d > 0) {
        x[at] = (b[at] + off_diagonal<C, REAL>(i, j, k, at, nx, ny, nz, f0, f1, f2, x)) / d;
    }
}

extern "C" __global__ void half_sweep_fine(u32 nx, u32 ny, u32 nz, u32 colour,
                                           const double* diag, const double* f0,
                                           const double* f1, const double* f2, const REAL* b,
                                           REAL* x) {
    half_sweep_t<double>(nx, ny, nz, colour, diag, f0, f1, f2, b, x);
}

extern "C" __global__ void half_sweep(u32 nx, u32 ny, u32 nz, u32 colour, const REAL* diag,
                                      const REAL* f0, const REAL* f1, const REAL* f2,
                                      const REAL* b, REAL* x) {
    half_sweep_t<REAL>(nx, ny, nz, colour, diag, f0, f1, f2, b, x);
}

// The residual `b - A x` of cell (i, j, k) of a level of nx by ny by nz cells, 0 where the cell
// is no unknown or outside the level.
template <typename C>
__device__ __forceinline__ REAL residual(u64 i, u64 j, u64 k, u64 nx, u64 ny, u64 nz,
                                         const C* diag, const C* f0, const C* f1, const C* f2,
                                         const REAL* b, const REAL* x) {
    if (i >= nx || j >= ny || k >= nz) return 0;
    const u64 at = cell(i, j, k, nx, ny);
    const REAL d = (REAL)diag[at];
    if (!(d > 0)) return 0;
    return b[at] - (d * x[at] - off_diagonal<C, REAL>(i, j, k, at, nx, ny, nz, f0, f1, f2, x));
}

// The residual of a level of nx by ny by nz cells summed over the children of each cell of the
// coarse level of cx by cy by cz cells into its right-hand side `coarse_b`: a thread per coarse
// cell.
template <typename C>
__device__ __forceinline__ void residual_restrict_t(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy,
                                                    u32 cz, const C* diag, const C* f0,
                                                    const C* f1, const C* f2, const REAL* b,
                                                    const REAL* x, REAL* coarse_b) {
    const u64 ic = row_thread();
    if (ic >= cx) return;
    const u64 jc = blockIdx.y, kc = blockIdx.z;
    REAL sum = 0;
    for (u32 c = 0; c < 2; c++) {
        for (u32 bb = 0; bb < 2; bb++) {
            const u64 j = 2 * jc + bb, k = 2 * kc + c;
            if (j < ny && k < nz) {
                sum += residual<C>(2 * ic, j, k, nx, ny, nz, diag, f0, f1, f2, b, x) +
                       residual<C>(2 * ic + 1, j, k, nx, ny, nz, diag, f0, f1, f2, b, x);
            }
        }
    }
    coarse_b[cell(ic, jc, kc, cx, cy)] = sum;
}

extern "C" __global__ void residual_restrict_fine(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                                  const double* diag, const double* f0,
                                                  const double* f1, const double* f2,
                                                  const REAL* b, const REAL* x, REAL* coarse_b) {
    residual_restrict_t<double>(nx, ny, nz, cx, cy, cz, diag, f0, f1, f2, b, x, coarse_b);
}

extern "C" __global__ void residual_restrict(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                             const REAL* diag, const REAL* f0, const REAL* f1,
                                             const REAL* f2, const REAL* b, const REAL* x,
                                             REAL* coarse_b) {
    residual_restrict_t<REAL>(nx, ny, nz, cx, cy, cz, diag, f0, f1, f2, b, x, coarse_b);
}

// The coarse level's iterate `coarse_x` (cx by cy cells in a row and a layer) added to each of
// its cells' children that is an unknown: a thread per cell of the level of nx by ny by nz.
template <typename C>
__device__ __forceinline__ void prolong_t(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, const C* diag,
                                          const REAL* coarse_x, REAL* x) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    const REAL d = (REAL)diag[at];
    if (!(d > 0)) return;
    x[at] += coarse_x[cell(i / 2, j / 2, k / 2, cx, cy)];
}

extern "C" __global__ void prolong_fine(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy,
                                        const double* diag, const REAL* coarse_x, REAL* x) {
    prolong_t<double>(nx, ny, nz, cx, cy, diag, coarse_x, x);
}

extern "C" __global__ void prolong(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, const REAL* diag,
                                   const REAL* coarse_x, REAL* x) {
    prolong_t<REAL>(nx, ny, nz, cx, cy, diag, coarse_x, x);
}

// The coarsest level's solve: `half_sweeps` half sweeps of alternating colours from red, one
// block of COARSEST_THREADS threads, a thread per cell (at most COARSEST^3 cells).
template <typename C>
__device__ __forceinline__ void coarsest_t(u32 nx, u32 ny, u32 nz, u32 half_sweeps,
                                           const C* diag, const C* f0, const C* f1, const C* f2,
                                           const REAL* b, REAL* x) {
    const u64 at = threadIdx.x;
    const bool mine = at < (u64)nx * ny * nz;
    const u64 i = at % nx, j = at / nx % ny, k = at / ((u64)nx * ny);
    const REAL d = mine ? (REAL)diag[at] : 0;
    for (u32 h = 0; h < half_sweeps; h++) {
        if (mine && d > 0 && ((i + j + k) & 1) == (h & 1)) {
            x[at] = (b[at] + off_diagonal<C, REAL>(i, j, k, at, nx, ny, nz, f0, f1, f2, x)) / d;
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(COARSEST_THREADS)
    coarsest_fine(u32 nx, u32 ny, u32 nz, u32 half_sweeps, const double* diag, const double* f0,
                  const double* f1, const double* f2, const REAL* b, REAL* x) {
    coarsest_t<double>(nx, ny, nz, half_sweeps, diag, f0, f1, f2, b, x);
}

extern "C" __global__ void __launch_bounds__(COARSEST_THREADS)
    coarsest(u32 nx, u32 ny, u32 nz, u32 half_sweeps, const REAL* diag, const REAL* f0,
             const REAL* f1, const REAL* f2, const REAL* b, REAL* x) {
    coarsest_t<REAL>(nx, ny, nz, half_sweeps, diag, f0, f1, f2, b, x);
}

// The value of cell (i, j, k) of `v` on a level of nx by ny by nz cells, 0 outside it.
template <typename C>
__device__ __forceinline__ double value(const C* v, u64 i, u64 j, u64 k, u64 nx, u64 ny,
                                        u64 nz) {
    return (i < nx && j < ny && k < nz) ? (double)v[cell(i, j, k, nx, ny)] : 0.0;
}

// The coarse level of cx by cy by cz cells from its finer level of nx by ny by nz: each coarse
// face half the sum of the fine faces on it (up to 4), the held faces `held` (to bead voxels) as
// the sum of the children's times `held_scale`, the wells `well` as their sum; the sums in
// double. A thread per coarse cell.
template <typename C>
__device__ __forceinline__ void coarsen_t(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                          double held_scale, const C* f0, const C* f1,
                                          const C* f2, const C* held, const C* well, REAL* c0,
                                          REAL* c1, REAL* c2, REAL* coarse_held,
                                          REAL* coarse_well) {
    const u64 ic = row_thread();
    if (ic >= cx) return;
    const u64 jc = blockIdx.y, kc = blockIdx.z;
    const u64 i = 2 * ic, j = 2 * jc, k = 2 * kc;
    double faces[3] = {0.0, 0.0, 0.0};
    for (u32 a = 0; a < 2; a++) {
        for (u32 b = 0; b < 2; b++) {
            // The fine faces on the coarse cell's upper face along each axis.
            faces[0] += value(f0, i + 1, j + a, k + b, nx, ny, nz);
            faces[1] += value(f1, i + a, j + 1, k + b, nx, ny, nz);
            faces[2] += value(f2, i + a, j + b, k + 1, nx, ny, nz);
        }
    }
    double h = 0.0, w = 0.0;
    for (u32 c = 0; c < 2; c++) {
        for (u32 b = 0; b < 2; b++) {
            for (u32 a = 0; a < 2; a++) {
                h += value(held, i + a, j + b, k + c, nx, ny, nz);
                w += value(well, i + a, j + b, k + c, nx, ny, nz);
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
                                        double held_scale, const double* f0, const double* f1,
                                        const double* f2, const double* held, const double* well,
                                        REAL* c0, REAL* c1, REAL* c2, REAL* coarse_held,
                                        REAL* coarse_well) {
    coarsen_t<double>(nx, ny, nz, cx, cy, cz, held_scale, f0, f1, f2, held, well, c0, c1, c2,
                      coarse_held, coarse_well);
}

extern "C" __global__ void coarsen(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                   double held_scale, const REAL* f0, const REAL* f1,
                                   const REAL* f2, const REAL* held, const REAL* well, REAL* c0,
                                   REAL* c1, REAL* c2, REAL* coarse_held, REAL* coarse_well) {
    coarsen_t<REAL>(nx, ny, nz, cx, cy, cz, held_scale, f0, f1, f2, held, well, c0, c1, c2,
                    coarse_held, coarse_well);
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

// The finest level's right-hand side `b` from the conjugate gradient's `r`: `b = r`.
extern "C" __global__ void load_b(u64 n, const double* r, REAL* b) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = (REAL)r[i];
}

// At the `m` voxels of the wells, `b = r + w`: the wells' flows `w` from the trees' nodes.
extern "C" __global__ void load_wells(u32 m, const u32* cells, const double* r, const double* w,
                                      REAL* b) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) b[cells[i]] = (REAL)(r[cells[i]] + w[i]);
}

// The finest level's iterate into the conjugate gradient's `z`.
extern "C" __global__ void store_x(u64 n, const REAL* x, double* z) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = (double)x[i];
}
