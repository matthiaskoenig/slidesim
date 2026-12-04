// The double precision vectors of the perfusion's conjugate gradient on the device, a value per
// cell of the multigrid's padded grid: the operator of the tissue block, the vector updates, the
// dot product and the moves of values between the grid and the wells' voxels.

// The fixed shape of the dot product's first pass: DOT_BLOCKS blocks of DOT_THREADS threads,
// each thread summing the entries i, i + DOT_BLOCKS * DOT_THREADS, ... in turn, then each block's
// sums in a tree; the second pass adds the DOT_BLOCKS partial sums in a tree. The same shape on
// every device and run: the same bits. The engine's launches use these numbers.
#define DOT_THREADS 256
#define DOT_BLOCKS 1024

// `y = A x` for the tissue block `A` (the diagonal `diag`, the faces `f0`, `f1`, `f2`): an
// identity row where the cell is no unknown (diagonal 0).
extern "C" __global__ void apply(u32 nx, u32 ny, u32 nz, const double* diag, const double* f0,
                                 const double* f1, const double* f2, const double* x, double* y) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    const double d = diag[at];
    if (d <= 0.0) {
        y[at] = x[at];
        return;
    }
    y[at] = d * x[at] - off_diagonal<double>(i, j, k, at, nx, ny, nz, f0, f1, f2, x);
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
extern "C" __global__ void dot_partial(u64 n, const double* a, const double* b, double* partial) {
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

// The second pass: the DOT_BLOCKS partial sums added in a tree into `out[0]`, one block of
// DOT_BLOCKS threads.
extern "C" __global__ void dot_final(const double* partial, double* out) {
    __shared__ double s[DOT_BLOCKS];
    s[threadIdx.x] = partial[threadIdx.x];
    __syncthreads();
    for (u32 w = DOT_BLOCKS / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = s[0];
}

// `out[m] = x[cells[m]]` for the `m` cells of the wells.
extern "C" __global__ void gather(u32 m, const u32* cells, const double* x, double* out) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) out[i] = x[cells[i]];
}

// `y[cells[m]] -= w[m]` for the `m` cells of the wells, each cell once.
extern "C" __global__ void scatter_sub(u32 m, const u32* cells, const double* w, double* y) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) y[cells[i]] -= w[i];
}

// The values `src` of a grid of nx by ny by nz voxels into the padded grid `dst` of px by py
// cells in a row and a layer (the 3D launch over the voxels); the padding is left as it is.
extern "C" __global__ void pad(u32 nx, u32 ny, u32 nz, u32 px, u32 py, const double* src,
                               double* dst) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    dst[cell(i, j, k, px, py)] = src[cell(i, j, k, nx, ny)];
}

// The reverse of `pad`: the voxels' values of the padded grid `src` into `dst`.
extern "C" __global__ void unpad(u32 nx, u32 ny, u32 nz, u32 px, u32 py, const double* src,
                                 double* dst) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    dst[cell(i, j, k, nx, ny)] = src[cell(i, j, k, px, py)];
}

// `mask` of the double precision faces of the operator.
extern "C" __global__ void mask_faces_f64(u32 nx, u32 ny, u32 nz, u32 d, const double* diag,
                                          double* face) {
    mask<double>(nx, ny, nz, d, diag, face);
}
