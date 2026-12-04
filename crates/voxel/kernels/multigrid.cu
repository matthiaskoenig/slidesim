// The geometric multigrid of the perfusion's tissue block on the device, in REAL: the build of
// the levels from the finest and the V-cycle's kernels. The same rules as the CPU's multigrid
// (crates/voxel/src/perfusion/multigrid.rs), which is their reference: the same sums in the same
// order, red-black Gauss-Seidel in place (a cell's update reads no cell of its own colour).
//
// Each level is a grid of cells, x fastest; a coarse cell (ic, jc, kc) has the 8 children
// (2 ic + a, 2 jc + b, 2 kc + c) of the next finer level.

// The most cells of the coarsest level (8 along each axis), a thread each in `coarsest`.
#define COARSEST_THREADS 512

// The double values `src` of a grid of nx by ny by nz voxels as REAL into the padded level
// `dst` of px by py cells in a row and a layer; the padding is left as it is.
extern "C" __global__ void pad_real(u32 nx, u32 ny, u32 nz, u32 px, u32 py, const double* src,
                                    REAL* dst) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    dst[cell(i, j, k, px, py)] = (REAL)src[cell(i, j, k, nx, ny)];
}

// `mask` of a level's faces.
extern "C" __global__ void mask_faces(u32 nx, u32 ny, u32 nz, u32 d, const REAL* diag,
                                      REAL* face) {
    mask<REAL>(nx, ny, nz, d, diag, face);
}

// The coarse level of cx by cy by cz cells from its finer level: each coarse face half the sum
// of the 4 fine faces on it, the held faces `held` (to bead voxels) as the sum of the 8
// children's times `held_scale`, the wells `well` as their sum. A thread per coarse cell.
extern "C" __global__ void coarsen(u32 cx, u32 cy, u32 cz, double held_scale, const REAL* f0,
                                   const REAL* f1, const REAL* f2, const REAL* held,
                                   const REAL* well, REAL* c0, REAL* c1, REAL* c2,
                                   REAL* coarse_held, REAL* coarse_well) {
    const u64 ic = row_thread();
    if (ic >= cx) return;
    const u64 jc = blockIdx.y, kc = blockIdx.z;
    const u64 fx = 2 * (u64)cx, fy = 2 * (u64)cy;
    const u64 i = 2 * ic, j = 2 * jc, k = 2 * kc;
    double faces[3] = {0.0, 0.0, 0.0};
    for (u32 a = 0; a < 2; a++) {
        for (u32 b = 0; b < 2; b++) {
            // The 4 fine faces on the coarse cell's upper face along each axis.
            faces[0] += (double)f0[cell(i + 1, j + a, k + b, fx, fy)];
            faces[1] += (double)f1[cell(i + a, j + 1, k + b, fx, fy)];
            faces[2] += (double)f2[cell(i + a, j + b, k + 1, fx, fy)];
        }
    }
    double h = 0.0, w = 0.0;
    for (u32 c = 0; c < 2; c++) {
        for (u32 b = 0; b < 2; b++) {
            for (u32 a = 0; a < 2; a++) {
                const u64 child = cell(i + a, j + b, k + c, fx, fy);
                h += (double)held[child];
                w += (double)well[child];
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

// At the `m` cells of the wells, `b = r + w`: the wells' flows `w` from the trees' nodes.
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

// The Gauss-Seidel update of the unknown cells of `i + j + k` of parity `colour`, in place: a
// thread per second cell along x.
extern "C" __global__ void half_sweep(u32 nx, u32 ny, u32 nz, u32 colour, const REAL* diag,
                                      const REAL* f0, const REAL* f1, const REAL* f2,
                                      const REAL* b, REAL* x) {
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 i = 2 * row_thread() + ((colour + j + k) & 1);
    if (i >= nx) return;
    const u64 at = cell(i, j, k, nx, ny);
    const REAL d = diag[at];
    if (d > 0) x[at] = (b[at] + off_diagonal<REAL>(i, j, k, at, nx, ny, nz, f0, f1, f2, x)) / d;
}

// The residual `b - A x` of cell (i, j, k), 0 where the cell is no unknown.
__device__ __forceinline__ REAL residual(u64 i, u64 j, u64 k, u64 nx, u64 ny, u64 nz,
                                         const REAL* diag, const REAL* f0, const REAL* f1,
                                         const REAL* f2, const REAL* b, const REAL* x) {
    const u64 at = cell(i, j, k, nx, ny);
    const REAL d = diag[at];
    if (!(d > 0)) return 0;
    return b[at] - (d * x[at] - off_diagonal<REAL>(i, j, k, at, nx, ny, nz, f0, f1, f2, x));
}

// The residual of the fine level summed over the 8 children of each cell of the coarse level of
// cx by cy by cz cells into its right-hand side `coarse_b`: a thread per coarse cell.
extern "C" __global__ void residual_restrict(u32 cx, u32 cy, u32 cz, const REAL* diag,
                                             const REAL* f0, const REAL* f1, const REAL* f2,
                                             const REAL* b, const REAL* x, REAL* coarse_b) {
    const u64 ic = row_thread();
    if (ic >= cx) return;
    const u64 jc = blockIdx.y, kc = blockIdx.z;
    const u64 nx = 2 * (u64)cx, ny = 2 * (u64)cy, nz = 2 * (u64)cz;
    REAL sum = 0;
    for (u32 c = 0; c < 2; c++) {
        for (u32 bb = 0; bb < 2; bb++) {
            const u64 j = 2 * jc + bb, k = 2 * kc + c;
            sum += residual(2 * ic, j, k, nx, ny, nz, diag, f0, f1, f2, b, x) +
                   residual(2 * ic + 1, j, k, nx, ny, nz, diag, f0, f1, f2, b, x);
        }
    }
    coarse_b[cell(ic, jc, kc, cx, cy)] = sum;
}

// The coarse level's iterate `coarse_x` (cx by cy cells in a row and a layer) added to each of
// its cells' children that is an unknown: a thread per fine cell.
extern "C" __global__ void prolong(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, const REAL* diag,
                                   const REAL* coarse_x, REAL* x) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    if (diag[at] > 0) x[at] += coarse_x[cell(i / 2, j / 2, k / 2, cx, cy)];
}

// The coarsest level's solve: `half_sweeps` half sweeps of alternating colours from red, one
// block of COARSEST_THREADS threads, a thread per cell (at most COARSEST_THREADS cells).
extern "C" __global__ void coarsest(u32 nx, u32 ny, u32 nz, u32 half_sweeps, const REAL* diag,
                                    const REAL* f0, const REAL* f1, const REAL* f2, const REAL* b,
                                    REAL* x) {
    const u64 at = threadIdx.x;
    const bool mine = at < (u64)nx * ny * nz;
    const u64 i = at % nx, j = at / nx % ny, k = at / ((u64)nx * ny);
    const REAL d = mine ? diag[at] : 0;
    for (u32 h = 0; h < half_sweeps; h++) {
        if (mine && d > 0 && ((i + j + k) & 1) == (h & 1)) {
            x[at] = (b[at] + off_diagonal<REAL>(i, j, k, at, nx, ny, nz, f0, f1, f2, x)) / d;
        }
        __syncthreads();
    }
}
