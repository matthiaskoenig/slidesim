// The double precision vectors of the perfusion's conjugate gradient on the device, a value per
// voxel of the grid: the operator of the tissue block, the vector updates, the dot product, the
// magnitudes of the imbalance's check and the gather of the bead faces' voxels; compiled in
// double alone.
//
// The dot product is a plain sum per fixed brick of the grid in the shape of reduce.cuh (which the
// engine puts before this file), a warp per brick, its bricks combined in the fixed tree of
// `reduce::tree_combine` by one block: a shape that does not depend on how the grid is cut, the
// same on every device and run, the same bits. The magnitudes are summed in the CPU's order
// instead, so the imbalance's tolerance has the CPU's bits.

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

// The voxels of a block of the magnitudes' sums whose terms a warp stages at a time.
constexpr u32 MAGNITUDE_CHUNK = 8;

// The terms of a voxel's magnitude, in the order they are added.
constexpr u32 MAGNITUDE_TERMS = 7;

// A lane's staged terms, padded so the lanes' reads of them spread over the banks.
constexpr u32 MAGNITUDE_SLOT = MAGNITUDE_CHUNK * MAGNITUDE_TERMS + 1;

// The threads of a block of `magnitude_blocks`: two warps.
constexpr u32 MAGNITUDE_THREADS = 64;

// The magnitudes `|A| |x| + |b|` of the tissue's rows (the diagonal `diag`, the faces `f0`, `f1`,
// `f2`) summed in the CPU's order (`System::magnitude` in crates/voxel/src/perfusion/cpu.rs), per
// block of `block` voxels (a multiple of MAGNITUDE_CHUNK) into `sums`: from 0, at each unknown (a
// voxel of positive diagonal) in the order of the voxels `d |x| + |b|`, then `g |x|` of its faces
// towards -x, +x, -y, +y, -z and +z within the grid, each product and sum rounded on its own
// (`__dmul_rn` and `__dadd_rn`, never fused), so the sum has the CPU's bits. The faces here are
// closed between an unknown and another voxel, where the CPU's are open: the other voxel's value
// is 0, so either adds 0. The wells' couplings are summed apart (`ball_sums` in wells.cu).
//
// A warp sums 32 blocks, a lane each: by chunks of MAGNITUDE_CHUNK voxels of every block, its
// lanes compute the terms of 8 voxels of 4 blocks at a time (the loads of consecutive voxels
// together) into shared memory, 0 for a term the CPU does not add, which leaves a sum of
// non-negative terms from 0 as it is; then each lane adds its block's in order.
extern "C" __global__ void __launch_bounds__(MAGNITUDE_THREADS)
    magnitude_blocks(u32 nx, u32 ny, u32 nz, u32 block, const double* diag, const double* f0,
                     const double* f1, const double* f2, const double* x, const double* b,
                     double* sums) {
    constexpr u32 WARPS = MAGNITUDE_THREADS / 32, GROUPS = 32 / MAGNITUDE_CHUNK;
    __shared__ double staged[WARPS][32][MAGNITUDE_SLOT];
    const u64 n = (u64)nx * ny * nz;
    const u64 sy = nx, sz = (u64)nx * ny;
    const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const u64 first = ((u64)blockIdx.x * WARPS + warp) * 32;
    const u64 blocks = (n + block - 1) / block;
    if (first >= blocks) return;
    double (*slots)[MAGNITUDE_SLOT] = staged[warp];
    const u32 group = lane / MAGNITUDE_CHUNK, offset = lane % MAGNITUDE_CHUNK;
    double sum = 0.0;
    for (u32 chunk = 0; chunk < block; chunk += MAGNITUDE_CHUNK) {
        for (u32 q = 0; q < 32; q += GROUPS) {
            const u32 slot = q + group;
            const u64 at = (first + slot) * block + chunk + offset;
            double* t = &slots[slot][offset * MAGNITUDE_TERMS];
            const double d = at < n ? diag[at] : 0.0;
            if (d > 0.0) {
                const u64 i = at % nx, j = at / nx % ny, k = at / sz;
                t[0] = __dadd_rn(__dmul_rn(d, fabs(x[at])), fabs(b[at]));
                t[1] = i > 0 ? __dmul_rn(f0[at - 1], fabs(x[at - 1])) : 0.0;
                t[2] = i + 1 < nx ? __dmul_rn(f0[at], fabs(x[at + 1])) : 0.0;
                t[3] = j > 0 ? __dmul_rn(f1[at - sy], fabs(x[at - sy])) : 0.0;
                t[4] = j + 1 < ny ? __dmul_rn(f1[at], fabs(x[at + sy])) : 0.0;
                t[5] = k > 0 ? __dmul_rn(f2[at - sz], fabs(x[at - sz])) : 0.0;
                t[6] = k + 1 < nz ? __dmul_rn(f2[at], fabs(x[at + sz])) : 0.0;
            } else {
#pragma unroll
                for (u32 term = 0; term < MAGNITUDE_TERMS; ++term) t[term] = 0.0;
            }
        }
        __syncwarp();
#pragma unroll 8
        for (u32 term = 0; term < MAGNITUDE_CHUNK * MAGNITUDE_TERMS; ++term) {
            sum = __dadd_rn(sum, slots[lane][term]);
        }
        __syncwarp();
    }
    if (first + lane < blocks) sums[first + lane] = sum;
}

// `out[0] = start + a[0] + a[1] + ...`, the `n` values of `a` added one after the other on one
// thread: the order of a sum on the CPU (from -0 as `Iterator::sum`, or from 0).
extern "C" __global__ void sum_in_order(const double* a, u64 n, double start, double* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double sum = start;
    for (u64 i = 0; i < n; ++i) sum = __dadd_rn(sum, a[i]);
    out[0] = sum;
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

// The products `a b` of each brick of the grid of nx by ny by nz voxels summed into
// `partial[brick]`, a warp per brick (the bricks numbered x fastest): a plain sum of every voxel
// of the brick in the shape of reduce.cuh.
extern "C" __global__ void brick_dot(u64 nx, u64 ny, u64 nz, const double* a, const double* b,
                                     Plain* partial) {
    const u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 brick = thread / LANES;
    const u32 lane = (u32)(thread % LANES);
    const u64 bx = (nx + BRICK - 1) / BRICK, by = (ny + BRICK - 1) / BRICK,
              bz = (nz + BRICK - 1) / BRICK;
    // A warp's threads leave together: the launch is of whole warps, a warp per brick.
    if (brick >= bx * by * bz) return;
    const unsigned long long dims[3] = {nx, ny, nz};
    unsigned int origin[3];
    brick_origin(brick, dims, origin);
    const Plain sum = brick_merge_lanes(brick_lane_sum<Plain>(origin, dims, lane,
                                                              [&](u64 v, bool* present) {
                                                                  *present = true;
                                                                  return a[v] * b[v];
                                                              }));
    if (lane == 0) partial[brick] = sum;
}

// The `n` bricks' sums `partial` combined in place in the fixed tree into `out[0]` (0 for none),
// by one block.
extern "C" __global__ void dot_tree(Plain* partial, u64 n, double* out) {
    block_tree_combine(partial, n);
    if (threadIdx.x == 0) out[0] = n > 0 ? partial[0].sum : 0.0;
}

// `out[m] = x[cells[m]]` for the `m` voxels of the bead faces.
extern "C" __global__ void gather(u32 m, const u32* cells, const double* x, double* out) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) out[i] = x[cells[i]];
}

// The pressures of the `n` voxels from the unknowns' `x`, in place: a bead voxel's its bead's
// (`tags` its tag, 0 for a free voxel, none without beads; `bead` the pressures by tag), an
// unknown's (a voxel of positive diagonal) its value, NaN at any other voxel.
extern "C" __global__ void pressures(u64 n, const double* diag, const unsigned char* tags,
                                     double bead1, double bead2, double bead3, double* x) {
    const u64 v = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    const unsigned char tag = tags != nullptr ? tags[v] : 0;
    if (tag != 0) {
        x[v] = tag == 1 ? bead1 : tag == 2 ? bead2 : bead3;
    } else if (!(diag[v] > 0.0)) {
        x[v] = __longlong_as_double(0x7ff8000000000000ll);
    }
}
