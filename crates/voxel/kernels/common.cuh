// The definitions every kernel source of the voxel engine starts with: the engine prepends this
// file to each source before NVRTC compiles it (NVRTC has no include path of its own here).
//
// REAL is the floating point type of a precision's fields, `float` or `double`, given by the
// compile options (`-DREAL=float` or `-DREAL=double`).

#ifndef REAL
#error "REAL must be defined: -DREAL=float or -DREAL=double"
#endif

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
// and +z.
template <typename T>
__device__ __forceinline__ T off_diagonal(u64 i, u64 j, u64 k, u64 at, u64 nx, u64 ny, u64 nz,
                                          const T* f0, const T* f1, const T* f2, const T* x) {
    const u64 sy = nx, sz = nx * ny;
    T sum = 0;
    if (i > 0) sum += f0[at - 1] * x[at - 1];
    if (i + 1 < nx) sum += f0[at] * x[at + 1];
    if (j > 0) sum += f1[at - sy] * x[at - sy];
    if (j + 1 < ny) sum += f1[at] * x[at + sy];
    if (k > 0) sum += f2[at - sz] * x[at - sz];
    if (k + 1 < nz) sum += f2[at] * x[at + sz];
    return sum;
}

// Closes the faces along axis `d` of a grid of nx by ny by nz cells (a thread per cell, the 3D
// launch) that do not join two unknowns: a face to a cell of diagonal 0 or on the upper side.
template <typename T>
__device__ __forceinline__ void mask(u32 nx, u32 ny, u32 nz, u32 d, const T* diag, T* face) {
    const u64 i = row_thread();
    if (i >= nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, nx, ny);
    const u64 ijk[3] = {i, j, k};
    const u64 n[3] = {nx, ny, nz};
    const u64 stride[3] = {1, (u64)nx, (u64)nx * ny};
    if (ijk[d] + 1 >= n[d] || !(diag[at] > 0) || !(diag[at + stride[d]] > 0)) face[at] = 0;
}
