// The double precision vectors of the perfusion's conjugate gradient on the device, a value per
// voxel of the grid: the operator of the tissue block, the vector updates, the dot product and
// the moves of values between the grid and the wells' voxels; compiled in double alone.
//
// The dot product has a fixed shape: DOT_BLOCKS blocks of DOT_THREADS threads, each thread
// summing the entries i, i + DOT_BLOCKS * DOT_THREADS, ... in turn, then each block's sums in a
// tree; the second pass adds the DOT_BLOCKS partial sums in a tree. The same shape on every
// device and run: the same bits.

// Closes the faces of the operator along axis `d` of a grid of nx by ny by nz voxels (a thread
// per voxel, the 3D launch) that do not join two unknowns: a face to a voxel of no positive
// diagonal, or on the upper side of the grid.
extern "C" __global__ void mask_faces(u32 nx, u32 ny, u32 nz, u32 d, const double* diag,
                                      double* face) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    const u64 ijk[3] = {i, j, k};
    const u64 n[3] = {nx, ny, nz};
    const u64 stride[3] = {1, (u64)nx, (u64)nx * ny};
    if (ijk[d] + 1 >= n[d] || !(diag[at] > 0.0) || !(diag[at + stride[d]] > 0.0)) face[at] = 0.0;
}

// `y = A x` for the tissue block `A` (the diagonal `diag`, the faces `f0`, `f1`, `f2`): an
// identity row where the voxel is no unknown (no positive diagonal).
extern "C" __global__ void apply(u32 nx, u32 ny, u32 nz, const double* diag, const double* f0,
                                 const double* f1, const double* f2, const double* x, double* y) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    const double d = diag[at];
    if (!(d > 0.0)) {
        y[at] = x[at];
        return;
    }
    y[at] = d * x[at] - off_diagonal<double, double>(i, j, k, at, nx, ny, nz, f0, f1, f2, x);
}

// `y = |A| |x| + |b|` for the tissue block `A` (the diagonal `diag`, the faces `f0`, `f1`,
// `f2`, the latter closed between an unknown and another voxel): the magnitudes each row of the
// residual `b - A x` is computed from; 0 where the voxel is no unknown. The wells' couplings are
// left to the host.
extern "C" __global__ void magnitude_rows(u32 nx, u32 ny, u32 nz, const double* diag,
                                          const double* f0, const double* f1, const double* f2,
                                          const double* x, const double* b, double* y) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    const double d = diag[at];
    if (!(d > 0.0)) {
        y[at] = 0.0;
        return;
    }
    const u64 sy = nx, sz = (u64)nx * ny;
    double sum = d * fabs(x[at]) + fabs(b[at]);
    if (i > 0) sum += f0[at - 1] * fabs(x[at - 1]);
    if (i + 1 < nx) sum += f0[at] * fabs(x[at + 1]);
    if (j > 0) sum += f1[at - sy] * fabs(x[at - sy]);
    if (j + 1 < ny) sum += f1[at] * fabs(x[at + sy]);
    if (k > 0) sum += f2[at - sz] * fabs(x[at - sz]);
    if (k + 1 < nz) sum += f2[at] * fabs(x[at + sz]);
    y[at] = sum;
}

// `y += a x`.
extern "C" __global__ void axpy(u64 n, double a, const double* x, double* y) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// `y = x + b y`.
extern "C" __global__ void xpby(u64 n, const double* x, double b, double* y) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + b * y[i];
}

// The first pass of `a . b`: a partial sum per block into `partial` (DOT_BLOCKS values).
extern "C" __global__ void __launch_bounds__(DOT_THREADS)
    dot_partial(u64 n, const double* a, const double* b, double* partial) {
    __shared__ double s[DOT_THREADS];
    double sum = 0.0;
    for (u64 i = (u64)blockIdx.x * DOT_THREADS + threadIdx.x; i < n;
         i += (u64)DOT_BLOCKS * DOT_THREADS) {
        sum += a[i] * b[i];
    }
    s[threadIdx.x] = sum;
    __syncthreads();
    for (u32 w = DOT_THREADS / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

// The first pass of the sum of `a`, of the dot product's shape: a partial sum per block into
// `partial` (DOT_BLOCKS values), added by `dot_final`.
extern "C" __global__ void __launch_bounds__(DOT_THREADS)
    sum_partial(u64 n, const double* a, double* partial) {
    __shared__ double s[DOT_THREADS];
    double sum = 0.0;
    for (u64 i = (u64)blockIdx.x * DOT_THREADS + threadIdx.x; i < n;
         i += (u64)DOT_BLOCKS * DOT_THREADS) {
        sum += a[i];
    }
    s[threadIdx.x] = sum;
    __syncthreads();
    for (u32 w = DOT_THREADS / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

// The second pass: the DOT_BLOCKS partial sums added in a tree into `out[0]`, one block of
// DOT_BLOCKS threads.
extern "C" __global__ void __launch_bounds__(DOT_BLOCKS)
    dot_final(const double* partial, double* out) {
    __shared__ double s[DOT_BLOCKS];
    s[threadIdx.x] = partial[threadIdx.x];
    __syncthreads();
    for (u32 w = DOT_BLOCKS / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = s[0];
}

// `out[m] = x[cells[m]]` for the `m` voxels of the wells or of the bead faces.
extern "C" __global__ void gather(u32 m, const u32* cells, const double* x, double* out) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) out[i] = x[cells[i]];
}

// `y[cells[m]] -= w[m]` for the `m` voxels of the wells, each voxel once.
extern "C" __global__ void scatter_sub(u32 m, const u32* cells, const double* w, double* y) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) y[cells[i]] -= w[i];
}
