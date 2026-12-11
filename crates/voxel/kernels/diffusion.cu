// The implicit diffusion of a transport's field on the device (crates/voxel/src/transport/
// diffusion_gpu.rs), after the sweep of each step: backward Euler on the tissue cells, `(S / h +
// sum D) u'' - sum D u''_nb = (S / h) u' + sum_held D w`, solved by the preconditioned conjugate
// gradient, operation for operation the CPU's (crates/voxel/src/transport/diffusion.rs), which is
// its reference: in double its bits, in single the bits of the CPU's float path (the emulated
// sweep's). Compiled without fused multiply-adds, after sweep.cu (its `Arrays`, the step's
// buffer and the fixed point), multigrid.cu (the V-cycle's templates and coarse levels) and
// reduce.cuh.
//
// Every pass of the solve runs in the order of the voxels (`brick_sums` and `each_brick_cell`, a
// warp per brick of reduce.cuh, the voxels of a lane in ascending order; `dif_direction` a thread
// per voxel), each thread reading its voxel's and its neighbours' values side by side; the passes
// which read or write the slots' values (`dif_gather`, `dif_apply`) run in the order of the slots.
// The vectors of the solve are a value per voxel of the grid in REAL, read only at the tissue
// cells: the iterate `x`, the residual `r`, the search direction `p` and, under the V-cycle, the
// preconditioned residual `z` (under Jacobi `z = r / diag`, recomputed where it is read). The
// iterate lives in the buffer of the values at the step's start, which the sweep is done with
// (`Arrays::step`'s first address, a value per voxel where its field diffuses; its second holds the
// values after the sweep per slot, `u'`): `dif_gather` takes each tissue cell's `u'` to its voxel,
// the first iterate. The right-hand side and the operator's product `A p` are recomputed where they
// are read. The finest level stores no coefficient: each voxel's samples in the lumen
// (`Dif::samples`, with a bit for a cell with held links) give its faces' conductances from a table
// per pair of samples (`open hmean(t, t')` in double rounded to REAL once, the CPU's), its storage
// over the step from a table per samples, and its held links' conductances come from its bead links
// (`Arrays::bound_diffusive`); its diagonal is their sum in REAL, the faces in the order -x, +x,
// -y, +y, -z, +z, then the held links in the order of its row, then its storage over the step (the
// CPU's `diagonal_of`).
//
// Under Jacobi the first pass of a step (`dif_start`) gives the true residual, the search direction
// and the four sums of the first iteration, `b . b`, `r . r`, `r . z` and `p . A p`, the last with
// each neighbour's `p` recomputed from its own row; an iteration that does not converge adds the
// direction's pass and `p . A p`'s. Every value is the one the CPU's separate passes compute, the
// same operations in the same order: fusing passes changes no bit.
//
// The dot products are plain sums in double of the products of two REAL values (exact for float)
// in the brick shape of reduce.cuh (`brick_sums`, a warp per brick; `dif_tree`), the bits of the
// CPU's `reduce::grid_sums`. Each face's flux is applied by both of its cells from the same
// operands; in single each is rounded once to the field's fixed point (`units`), so the amounts
// given and taken are integers and the balance stays exact (R2). Nothing is added by a float
// atomic: every sum has a fixed order.

static_assert(WELL_SAMPLES <= 64, "a voxel's samples in the lumen take six bits");
// `samples_tissue`'s `1 - m (1 / WELL_SAMPLES)` and `dif_samples`' `m` are the host's `1 - m /
// WELL_SAMPLES` (`fractions::tissue_of`) exactly only where `1 / WELL_SAMPLES` is a float exactly.
static_assert((WELL_SAMPLES & (WELL_SAMPLES - 1)) == 0, "WELL_SAMPLES is a power of two");

// A voxel's byte of samples (`Dif::samples`): no tissue cell, or its samples in the lumen with
// HELD where its cell has bead links.
constexpr unsigned char NO_CELL = 0xffu;
constexpr unsigned char HELD = 0x80u;
constexpr unsigned char LUMEN = 0x3fu;

// The threads of the block of `dif_tree` and `dif_floored`.
constexpr u32 DIF_TREE_THREADS = 1024;

// The arrays of the diffusion and its grid, the same for every launch of a step: the Rust
// `transport::diffusion_gpu::DifArg`, field for field, every field 8 bytes.
struct Dif {
    u64 nx, ny, nz;                // the grid's voxels along x, y and z
    u64 bricks;                    // the bricks of the grid (reduce.cuh)
    const unsigned char* samples;  // per voxel: its samples (above)
    const REAL* face;              // per pair of samples (lower, upper): a face's conductance
    const REAL* volume;            // per samples: a tissue cell's storage over the step, S / h
    REAL* r;                       // per voxel: the residual
    REAL* p;                       // per voxel: the search direction
    REAL* z;                       // per voxel: the preconditioned residual (the V-cycle's)
    double* partial;               // per sum and brick: the bricks' sums of a pass
};
static_assert(sizeof(Dif) == 11 * 8, "the Rust DifArg");

// The iterate `x`, a value per voxel, and the values after the sweep `u'`, per slot.
__device__ __forceinline__ REAL* dif_x(const Arrays& a) { return (REAL*)a.step[1]; }
__device__ __forceinline__ REAL* dif_u(const Arrays& a) { return (REAL*)a.step[2]; }

// The inflow concentration at the step's end of the boundary `b` in REAL, as the CPU's solve
// takes it.
__device__ __forceinline__ REAL held_inflow(const Arrays& a, u32 b) {
    if constexpr (SINGLE) {
        return inflow_end_f(a, b);
    } else {
        return inflow_end(a, b);
    }
}

// The conductance of the face between the voxels of the samples `lower` and `upper` (lower and
// upper along its axis, both tissue cells).
__device__ __forceinline__ REAL face_of(const Dif& d, unsigned char lower, unsigned char upper) {
    return d.face[(u32)(lower & LUMEN) * WELL_SAMPLES + (upper & LUMEN)];
}

// The samples of the six neighbours of the voxel (i, j, k) at `at` in the order -x, +x, -y, +y,
// -z, +z, NO_CELL outside the grid.
__device__ __forceinline__ void row_samples(const Dif& d, u64 i, u64 j, u64 k, u64 at,
                                            unsigned char nb[6]) {
    const u64 sy = d.nx, sz = d.nx * d.ny;
    nb[0] = i > 0 ? d.samples[at - 1] : NO_CELL;
    nb[1] = i + 1 < d.nx ? d.samples[at + 1] : NO_CELL;
    nb[2] = j > 0 ? d.samples[at - sy] : NO_CELL;
    nb[3] = j + 1 < d.ny ? d.samples[at + sy] : NO_CELL;
    nb[4] = k > 0 ? d.samples[at - sz] : NO_CELL;
    nb[5] = k + 1 < d.nz ? d.samples[at + sz] : NO_CELL;
}

// The voxel of the neighbour `n` (in the order of `row_samples`) of the voxel at `at`.
__device__ __forceinline__ u64 neighbour_at(const Dif& d, u64 at, int n) {
    const u64 stride = n < 2 ? 1 : n < 4 ? d.nx : d.nx * d.ny;
    return (n & 1) ? at + stride : at - stride;
}

// The conductance of the face to the neighbour `n` (in the order of `row_samples`, a tissue cell)
// of the voxel of the samples `s`.
__device__ __forceinline__ REAL row_face(const Dif& d, unsigned char s, const unsigned char nb[6],
                                         int n) {
    return (n & 1) ? face_of(d, s, nb[n]) : face_of(d, nb[n], s);
}

// The sum in REAL of the conductances of the held links of the voxel `v` of the samples `s`: its
// bead links of a conductance above 0 in the order of its row (the CPU's held part of the
// diagonal).
__device__ __forceinline__ REAL held_of(const Arrays& a, u64 v, unsigned char s) {
    REAL held = 0;
    if (!(s & HELD)) return held;
    u32 first;
    const u32 mask = bead_mask(a, (u32)v, first);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (!(mask >> k & 1u)) continue;
        const REAL c = a.bound_diffusive[bead_link_at(mask, first, k)];
        if (c > (REAL)0) held += c;
    }
    return held;
}

// The diagonal of the tissue cell of the voxel at `at` of the samples `s` and its neighbours' `nb`:
// from 0 the faces to the tissue cells beside it in the order -x, +x, -y, +y, -z, +z, then its
// held links, then its storage over the step, in REAL.
__device__ __forceinline__ REAL diag_of(const Arrays& a, const Dif& d, u64 at, unsigned char s,
                                        const unsigned char nb[6]) {
    REAL sum = 0;
#pragma unroll
    for (int n = 0; n < 6; ++n) {
        if (nb[n] != NO_CELL) sum += row_face(d, s, nb, n);
    }
    sum += held_of(a, at, s);
    sum += d.volume[s & LUMEN];
    return sum;
}

// The sum of the faces' conductances times the values `y` (a value per voxel) of the tissue cells
// beside the voxel at `at` of the samples `s`, in the order -x, +x, -y, +y, -z, +z, in REAL.
__device__ __forceinline__ REAL off_voxels(const Dif& d, u64 at, unsigned char s,
                                           const unsigned char nb[6], const REAL* y) {
    REAL sum = 0;
#pragma unroll
    for (int n = 0; n < 6; ++n) {
        if (nb[n] != NO_CELL) sum += row_face(d, s, nb, n) * y[neighbour_at(d, at, n)];
    }
    return sum;
}

// The right-hand side of the tissue cell of the voxel `v` of the samples `s` and the value `uc`
// after the sweep: `(S / h) uc`, then `D w` of each of its held links in the order of its row, in
// REAL (the CPU's `load`).
__device__ __forceinline__ REAL rhs_of(const Arrays& a, const Dif& d, u64 v, unsigned char s,
                                       REAL uc) {
    REAL rhs = d.volume[s & LUMEN] * uc;
    if (!(s & HELD)) return rhs;
    u32 first;
    const u32 mask = bead_mask(a, (u32)v, first);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (!(mask >> k & 1u)) continue;
        const u32 f = bead_link_at(mask, first, k);
        const REAL c = a.bound_diffusive[f];
        if (c > (REAL)0) rhs += c * held_inflow(a, a.bound_of[f]);
    }
    return rhs;
}

// The row of the tissue cell of the voxel (i, j, k) at `at` of the samples `s`: its neighbours'
// samples (`row_samples`), its faces' conductances in their order (0 to no tissue cell) and its
// diagonal (`diag_of`'s sum).
struct Row {
    unsigned char nb[6];
    REAL g[6];
    REAL diag;
};

__device__ __forceinline__ Row row_of(const Arrays& a, const Dif& d, u64 i, u64 j, u64 k, u64 at,
                                      unsigned char s) {
    Row row;
    row_samples(d, i, j, k, at, row.nb);
    REAL sum = 0;
#pragma unroll
    for (int n = 0; n < 6; ++n) {
        row.g[n] = row.nb[n] != NO_CELL ? row_face(d, s, row.nb, n) : (REAL)0;
        if (row.nb[n] != NO_CELL) sum += row.g[n];
    }
    sum += held_of(a, at, s);
    sum += d.volume[s & LUMEN];
    row.diag = sum;
    return row;
}

// The row's sum of its faces' conductances times the values `y` (a value per voxel) of the tissue
// cells beside the voxel at `at` (`off_voxels`).
__device__ __forceinline__ REAL row_off(const Dif& d, const Row& row, u64 at, const REAL* y) {
    REAL sum = 0;
#pragma unroll
    for (int n = 0; n < 6; ++n) {
        if (row.nb[n] != NO_CELL) sum += row.g[n] * y[neighbour_at(d, at, n)];
    }
    return sum;
}

// The true residual `b - A x` of the tissue cell of the row `row` at `at` of the samples `s`, its
// value after the sweep `uc`, with its right-hand side into `b` (the CPU's `load` and
// `true_residual`).
__device__ __forceinline__ REAL residual_of(const Arrays& a, const Dif& d, const Row& row, u64 at,
                                            unsigned char s, REAL uc, const REAL* x, REAL& b) {
    b = rhs_of(a, d, at, s, uc);
    const REAL q = row.diag * x[at] - row_off(d, row, at, x);
    return b - q;
}

// The (i, j, k) of the neighbour `n` (in the order of `row_samples`) of the voxel (i, j, k).
__device__ __forceinline__ void neighbour_ijk(int n, u64& i, u64& j, u64& k) {
    u64& c = n < 2 ? i : n < 4 ? j : k;
    c = (n & 1) ? c + 1 : c - 1;
}

// Calls `f(at, i, j, k, s)` for each tissue cell of the grid, a warp per brick of reduce.cuh (the
// bricks a warp apart by the warps of the launch), lane j over its voxels j, j + LANES, .. in
// ascending order. The launch is of whole warps.
template <typename F>
__device__ __forceinline__ void each_brick_cell(const Dif& d, F f) {
    const u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 warps = (u64)gridDim.x * blockDim.x / LANES;
    const u32 lane = (u32)(thread % LANES);
    const unsigned long long dims[3] = {d.nx, d.ny, d.nz};
    for (u64 brick = thread / LANES; brick < d.bricks; brick += warps) {
        unsigned int origin[3];
        brick_origin(brick, dims, origin);
        for (u32 q = lane; q < REDUCE_BRICK_VOXELS; q += LANES) {
            unsigned long long at;
            if (!brick_voxel(origin, dims, q, &at)) continue;
            const unsigned char s = d.samples[at];
            if (s == NO_CELL) continue;
            const u64 i = origin[0] + q % BRICK, j = origin[1] + (q / BRICK) % BRICK,
                      k = origin[2] + q / (BRICK * BRICK);
            f(at, i, j, k, s);
        }
    }
}

// The `N` sums over the tissue cells of the grid of `f(at, i, j, k, s, t)`, which sets `t` to a
// voxel's terms (and may write the voxel's own values), into `d.partial[n bricks + brick]` per
// brick: a warp per brick, lane j over the voxels j, j + LANES, .. of the brick in ascending order,
// each lane's sums from 0 merged in the order of the lanes (reduce.cuh's shape, `Plain` sums, the
// CPU's `grid_sums`). The launch is of whole warps.
template <int N, typename F>
__device__ __forceinline__ void brick_sums(const Dif& d, F f) {
    const u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 brick = thread / LANES;
    const u32 lane = (u32)(thread % LANES);
    if (brick >= d.bricks) return;
    const unsigned long long dims[3] = {d.nx, d.ny, d.nz};
    unsigned int origin[3];
    brick_origin(brick, dims, origin);
    double sum[N];
#pragma unroll
    for (int n = 0; n < N; ++n) sum[n] = 0.0;
    for (u32 q = lane; q < REDUCE_BRICK_VOXELS; q += LANES) {
        unsigned long long at;
        if (!brick_voxel(origin, dims, q, &at)) continue;
        const unsigned char s = d.samples[at];
        if (s == NO_CELL) continue;
        const u64 i = origin[0] + q % BRICK, j = origin[1] + (q / BRICK) % BRICK,
                  k = origin[2] + q / (BRICK * BRICK);
        double t[N];
        f(at, i, j, k, s, t);
#pragma unroll
        for (int n = 0; n < N; ++n) sum[n] += t[n];
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
        double total = 0.0;
        for (u32 l = 0; l < LANES; ++l) total += __shfl_sync(FULL, sum[n], l);
        if (lane == 0) d.partial[n * d.bricks + brick] = total;
    }
}

// The bricks' `n` sums of a pass combined in the fixed tree of `reduce::tree_combine` into
// `out[0..n]`, by one block of DIF_TREE_THREADS threads.
extern "C" __global__ void __launch_bounds__(DIF_TREE_THREADS)
    dif_tree(double* partial, u64 bricks, u32 n, double* out) {
    for (u32 m = 0; m < n; ++m) {
        block_tree_combine((Plain*)(partial + m * bricks), bricks);
        if (threadIdx.x == 0) out[m] = bricks > 0 ? partial[m * bricks] : 0.0;
        __syncthreads();
    }
}

// Each voxel's samples (`Dif::samples`) from its slot's word: a thread per voxel of the `n`.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    dif_samples(const Arrays a, u64 n, unsigned char* samples) {
    const u64 v = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (v >= n) return;
    const u32 s = a.voxel_slot[v];
    if (s == NONE) {
        samples[v] = NO_CELL;
        return;
    }
    const u32 w = a.word[s];
    // `t = 1 - m / WELL_SAMPLES` exactly (`fractions::tissue_of`), so `m` is exact.
    const u32 m = (u32)((float)WELL_SAMPLES - (float)WELL_SAMPLES * slot_tissue(w));
    samples[v] = (unsigned char)(m | ((w & SLOT_BEADS) ? HELD : 0u));
}

// The first iterate: each tissue cell's value after the sweep `u'` from its slot to its voxel's
// `x`, a thread per slot (the slots read side by side, the voxels written where they lie).
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS) dif_gather(const Arrays a) {
    const u64 s = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (s >= a.cells) return;
    const u32 v = a.voxel[s];
    if (v == NONE) return;
    dif_x(a)[v] = dif_u(a)[s];
}

// The first pass of a step under Jacobi, from the first iterate `x = u'`: each tissue cell's true
// residual `r = b - A x` and search direction `p = z = r / diag`, and the sums `b . b`, `r . r`,
// `r . z` and `p . A p` (the CPU's `true_residual`, `precondition`, the copy of `z` and the first
// iteration's `p . q`), each neighbour's `p` recomputed from its own row.
extern "C" __global__ void dif_start(const Arrays a, const Dif d) {
    const REAL* x = dif_x(a);
    brick_sums<4>(d, [&](u64 at, u64 i, u64 j, u64 k, unsigned char s, double t[4]) {
        const Row row = row_of(a, d, i, j, k, at, s);
        REAL b;
        const REAL r = residual_of(a, d, row, at, s, x[at], x, b);
        const REAL p = r / row.diag;
        d.r[at] = r;
        d.p[at] = p;
        REAL off = 0;
#pragma unroll
        for (int n = 0; n < 6; ++n) {
            if (row.nb[n] == NO_CELL) continue;
            u64 ni = i, nj = j, nk = k;
            neighbour_ijk(n, ni, nj, nk);
            const u64 m = neighbour_at(d, at, n);
            const Row other = row_of(a, d, ni, nj, nk, m, row.nb[n]);
            REAL bm;
            const REAL rm = residual_of(a, d, other, m, row.nb[n], x[m], x, bm);
            off += row.g[n] * (rm / other.diag);
        }
        const REAL q = row.diag * p - off;
        t[0] = (double)b * (double)b;
        t[1] = (double)r * (double)r;
        t[2] = (double)r * (double)p;
        t[3] = (double)p * (double)q;
    });
}

// The true residual `r = b - A x` of each tissue cell, `b` from its value after the sweep (`first`:
// the first iterate's, else its slot's), and the sums `b . b`, `r . r` and with `seed` (under
// Jacobi) `r . z` of `z = r / diag`, which becomes the search direction `p` (0 without).
extern "C" __global__ void dif_true(const Arrays a, const Dif d, u32 first, u32 seed) {
    const REAL* x = dif_x(a);
    const REAL* u = dif_u(a);
    brick_sums<3>(d, [&](u64 at, u64 i, u64 j, u64 k, unsigned char s, double t[3]) {
        const Row row = row_of(a, d, i, j, k, at, s);
        const REAL uc = first ? x[at] : u[a.voxel_slot[at]];
        REAL b;
        const REAL r = residual_of(a, d, row, at, s, uc, x, b);
        d.r[at] = r;
        t[0] = (double)b * (double)b;
        t[1] = (double)r * (double)r;
        t[2] = 0.0;
        if (seed) {
            const REAL z = r / row.diag;
            d.p[at] = z;
            t[2] = (double)r * (double)z;
        }
    });
}

// The V-cycle's preconditioned residual `z` of each tissue cell, with `seed` the search direction
// `p = z`, and the sum `r . z`.
extern "C" __global__ void dif_seed(const Arrays a, const Dif d, u32 seed) {
    brick_sums<1>(d, [&](u64 at, u64, u64, u64, unsigned char, double t[1]) {
        const REAL r = d.r[at];
        const REAL z = d.z[at];
        if (seed) d.p[at] = z;
        t[0] = (double)r * (double)z;
    });
}

// The sum `p . A p` over the tissue cells.
extern "C" __global__ void dif_pq(const Arrays a, const Dif d) {
    brick_sums<1>(d, [&](u64 at, u64 i, u64 j, u64 k, unsigned char s, double t[1]) {
        unsigned char nb[6];
        row_samples(d, i, j, k, at, nb);
        const REAL p = d.p[at];
        const REAL q = diag_of(a, d, at, s, nb) * p - off_voxels(d, at, s, nb, d.p);
        t[0] = (double)p * (double)q;
    });
}

// The step of the iteration: `x += alpha p` and `r += nalpha A p` (`nalpha` the negated `alpha`
// as REAL), and the sums `r . r` and under Jacobi `r . z` of the new residual (0 under the
// V-cycle).
extern "C" __global__ void dif_update(const Arrays a, const Dif d, REAL alpha, REAL nalpha,
                                      u32 jacobi) {
    REAL* x = dif_x(a);
    brick_sums<2>(d, [&](u64 at, u64 i, u64 j, u64 k, unsigned char s, double t[2]) {
        unsigned char nb[6];
        row_samples(d, i, j, k, at, nb);
        const REAL p = d.p[at];
        const REAL diag = diag_of(a, d, at, s, nb);
        const REAL q = diag * p - off_voxels(d, at, s, nb, d.p);
        x[at] = x[at] + alpha * p;
        const REAL r = d.r[at] + nalpha * q;
        d.r[at] = r;
        t[0] = (double)r * (double)r;
        t[1] = jacobi ? (double)r * (double)(r / diag) : 0.0;
    });
}

// The next search direction `p = z + beta p` of each tissue cell, `z` as `dif_seed`'s: a thread
// per voxel.
extern "C" __global__ void dif_direction(const Arrays a, const Dif d, REAL beta, u32 jacobi) {
    const u64 i = row_thread();
    if (i >= d.nx) return;
    const u64 j = blockIdx.y, k = blockIdx.z;
    const u64 at = cell(i, j, k, d.nx, d.ny);
    const unsigned char s = d.samples[at];
    if (s == NO_CELL) return;
    REAL z;
    if (jacobi) {
        unsigned char nb[6];
        row_samples(d, i, j, k, at, nb);
        z = d.r[at] / diag_of(a, d, at, s, nb);
    } else {
        z = d.z[at];
    }
    d.p[at] = z + beta * d.p[at];
}

// --- The V-cycle's finest level: the operator of the solve. ---

// The finest level of the V-cycle, the solve's operator.
struct DifFine {
    Arrays a;
    Dif d;
};

__device__ __forceinline__ REAL diagonal(const DifFine& op, u64 i, u64 j, u64 k, u64 at, u64,
                                         u64, u64) {
    const unsigned char s = op.d.samples[at];
    if (s == NO_CELL) return 0;
    unsigned char nb[6];
    row_samples(op.d, i, j, k, at, nb);
    return diag_of(op.a, op.d, at, s, nb);
}

__device__ __forceinline__ bool unknown(const DifFine& op, u64, u64, u64, u64 at, u64, u64, u64) {
    return op.d.samples[at] != NO_CELL;
}

__device__ __forceinline__ REAL off_of(const DifFine& op, u64 i, u64 j, u64 k, u64 at, u64, u64,
                                       u64, const REAL* x) {
    unsigned char nb[6];
    row_samples(op.d, i, j, k, at, nb);
    return off_voxels(op.d, at, op.d.samples[at], nb, x);
}

extern "C" __global__ void dif_half_sweep(u32 nx, u32 ny, u32 nz, u32 colour, DifFine op,
                                          const REAL* b, REAL* x) {
    half_sweep_t(nx, ny, nz, colour, op, b, x);
}

extern "C" __global__ void dif_residual_restrict(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, u32 cz,
                                                 DifFine op, const REAL* b, const REAL* x,
                                                 REAL* coarse_b) {
    residual_restrict_t(nx, ny, nz, cx, cy, cz, op, b, x, coarse_b);
}

extern "C" __global__ void dif_prolong(u32 nx, u32 ny, u32 nz, u32 cx, u32 cy, DifFine op,
                                       const REAL* coarse_x, REAL* x) {
    prolong_t(nx, ny, nz, cx, cy, op, coarse_x, x);
}

extern "C" __global__ void __launch_bounds__(COARSEST_THREADS)
    dif_coarsest(u32 nx, u32 ny, u32 nz, u32 half_sweeps, DifFine op, const REAL* b, REAL* x) {
    coarsest_t(nx, ny, nz, half_sweeps, op, b, x);
}

// The finest level as the first coarse level is built from it (the CPU's `open_faces`, held
// part and storages over the step): a face where it joins two tissue cells, else 0.
struct DifSource {
    const DifFine& op;

    __device__ __forceinline__ bool cell_at(u64 i, u64 j, u64 k, u64& at) const {
        const Dif& d = op.d;
        if (i >= d.nx || j >= d.ny || k >= d.nz) return false;
        at = cell(i, j, k, d.nx, d.ny);
        return d.samples[at] != NO_CELL;
    }
    __device__ __forceinline__ double face(u32 axis, u64 i, u64 j, u64 k) const {
        const Dif& d = op.d;
        u64 at;
        if (!cell_at(i, j, k, at)) return 0.0;
        const u64 ijk[3] = {i, j, k}, n[3] = {d.nx, d.ny, d.nz};
        if (ijk[axis] + 1 >= n[axis]) return 0.0;
        const u64 above = at + (axis == 0 ? 1 : axis == 1 ? d.nx : d.nx * d.ny);
        const unsigned char up = d.samples[above];
        if (up == NO_CELL) return 0.0;
        return (double)face_of(d, d.samples[at], up);
    }
    __device__ __forceinline__ double held(u64 i, u64 j, u64 k) const {
        u64 at;
        if (!cell_at(i, j, k, at)) return 0.0;
        return (double)held_of(op.a, at, op.d.samples[at]);
    }
    __device__ __forceinline__ double well(u64 i, u64 j, u64 k) const {
        u64 at;
        if (!cell_at(i, j, k, at)) return 0.0;
        return (double)op.d.volume[op.d.samples[at] & LUMEN];
    }
};

extern "C" __global__ void dif_coarsen(u32 cx, u32 cy, u32 cz, double held_scale, DifFine op,
                                       REAL* c0, REAL* c1, REAL* c2, REAL* coarse_held,
                                       REAL* coarse_well) {
    const DifSource fine{op};
    coarsen_t(cx, cy, cz, held_scale, fine, c0, c1, c2, coarse_held, coarse_well);
}

// --- The solution applied. ---

// The tissue fraction of a tissue cell of the samples `s`, `1 - m / WELL_SAMPLES` of its samples
// `m` in the lumen: its slot's (`dif_samples`), exactly.
__device__ __forceinline__ float samples_tissue(unsigned char s) {
    return 1.0f - (float)(s & LUMEN) * (1.0f / (float)WELL_SAMPLES);
}

// The neighbour in the order of `row_samples` of the direction `e` of a tissue cell's row, -z, -y,
// -x, +x, +y, +z.
__device__ __forceinline__ int row_neighbour(int e) {
    return e < 3 ? 4 - 2 * e : 2 * e - 5;
}

// The solution `x` applied to each tissue cell, in two passes, each reading side by side what it
// reads most. The first (`dif_fluxes`) in the order of the voxels (`each_brick_cell`, a warp per
// brick): each cell's faces' fluxes from the iterate beside it, then its held links', in the order
// of its row, into a scratch of 8 bytes a voxel (the residual's and the search direction's buffer,
// done with): in double its value, its amount `S u'` less each flux `h (D (x_c - x_nb))` over its
// storage; in single the units it moves, each flux `rint(k D (x_c - x_nb))` in float less. The
// second (`dif_apply`) in the order of the slots, each slot's scratch read at its voxel: in double
// the value, in single the amount in fixed point less those units and the value `u'` moved by them
// over its storage in float (the sweep's remainder of the amount over the value kept,
// `new_value_fixed`). A value below 0 is set to 0 (in single the amount kept).

// The slots a thread of `dif_apply` takes at a time, their scattered loads in flight together:
// the most whose words and sums the thread holds in registers, without local memory (a test reads
// it). In double 64 took all 255 registers and spilled 56 bytes a thread; 48 take 178 (single's
// 64 take 222).
constexpr u32 APPLY_SLOTS = SINGLE ? 64 : 48;

// The scratch of `dif_fluxes`, 8 bytes a voxel, over the residual's and the search direction's
// buffer (one buffer of `2 voxels` REAL).
__device__ __forceinline__ long long* dif_moved(const Dif& d) { return (long long*)d.r; }
__device__ __forceinline__ double* dif_value(const Dif& d) { return (double*)d.r; }

extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    dif_fluxes(const Arrays a, const Dif d) {
    const REAL* x = dif_x(a);
    const REAL* u = dif_u(a);
    Fixed fx;
    if constexpr (SINGLE) fx = fixed_of(a);
    each_brick_cell(d, [&](u64 v, u64 i, u64 j, u64 k, unsigned char sc) {
        unsigned char nb[6];
        row_samples(d, i, j, k, v, nb);
        const u32 s = a.voxel_slot[v];
        const REAL xc = x[v];
        u32 first = 0;
        const u32 beads = (sc & HELD) ? bead_mask(a, (u32)v, first) : 0u;
        if constexpr (SINGLE) {
            long long moved = 0;
#pragma unroll
            for (int e = 0; e < 6; ++e) {
                const int n = row_neighbour(e);
                if (nb[n] == NO_CELL) continue;
                const float g = row_face(d, sc, nb, n);
                if (g > 0.0f) moved -= units(fx, g * (xc - x[neighbour_at(d, v, n)]), fx.k);
            }
#pragma unroll
            for (int e = 0; e < 6; ++e) {
                if (!(beads >> e & 1u)) continue;
                const u32 f = bead_link_at(beads, first, e);
                const float c = a.bound_diffusive[f];
                if (c > 0.0f) moved -= units(fx, c * (xc - inflow_end_f(a, a.bound_of[f])), fx.k);
            }
            dif_moved(d)[v] = moved;
        } else {
            const double h = step_h(a);
            const double storage = tissue_storage(a, samples_tissue(sc));
            double amount = storage * (double)u[s];
#pragma unroll
            for (int e = 0; e < 6; ++e) {
                const int n = row_neighbour(e);
                if (nb[n] == NO_CELL) continue;
                const double g = row_face(d, sc, nb, n);
                if (g > 0.0) amount -= h * (g * ((double)xc - (double)x[neighbour_at(d, v, n)]));
            }
#pragma unroll
            for (int e = 0; e < 6; ++e) {
                if (!(beads >> e & 1u)) continue;
                const u32 f = bead_link_at(beads, first, e);
                const double c = a.bound_diffusive[f];
                if (c > 0.0) amount -= h * (c * ((double)xc - inflow_end(a, a.bound_of[f])));
            }
            dif_value(d)[v] = amount / storage;
        }
    });
    if constexpr (SINGLE) flag_range(a, fx);
}

// The second pass, the grid's threads over the slots in turn (`dif_fluxes`'s grid of blocks), a
// thread APPLY_SLOTS slots at a time; per block the cells floored into `count[b]` and in double
// the amount the floor added into `added[b]`, summed in a fixed tree (no amount in single, which
// computes in no double).
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    dif_apply(const Arrays a, const Dif d, u64* count, double* added) {
    __shared__ u64 count_of[SWEEP_THREADS];
    __shared__ REAL amount_of[SWEEP_THREADS];
    REAL* u = dif_u(a);
    u64 floored = 0;
    REAL floor_added = 0;
    Fixed fx;
    if constexpr (SINGLE) fx = fixed_of(a);
    // A thread takes APPLY_SLOTS slots a block's threads apart at a time and loads their sums at
    // their voxels together before it uses any, so that those scattered loads overlap (on set 1000
    // at 100 um the pass takes in single 25.6 ms a slot at a time, 20.5 ms by 4, 15.2 by 16, 12.2
    // by 64; in double 9.85 ms by 48, 9.82 by 64).
    const u64 stride = (u64)gridDim.x * SWEEP_THREADS * APPLY_SLOTS;
    for (u64 first = (u64)blockIdx.x * SWEEP_THREADS * APPLY_SLOTS + threadIdx.x; first < a.cells;
         first += stride) {
        u32 word[APPLY_SLOTS];
        long long sum[APPLY_SLOTS];
#pragma unroll
        for (u32 j = 0; j < APPLY_SLOTS; ++j) {
            const u64 s = first + (u64)j * SWEEP_THREADS;
            word[j] = s < a.cells ? a.word[s] : NODE;
            if (!(word[j] & NODE)) sum[j] = dif_moved(d)[a.voxel[s]];
        }
#pragma unroll
        for (u32 j = 0; j < APPLY_SLOTS; ++j) {
            const u64 s = first + (u64)j * SWEEP_THREADS;
            const u32 w = word[j];
            if (w & NODE) continue;
            const float t = slot_tissue(w);
            if constexpr (SINGLE) {
                const long long moved = sum[j];
                const long long amount = a.amount[s] + moved;
                check_range(fx, amount);
                a.amount[s] = amount;
                float value = u[s] + ((float)moved * fx.inv_two_e) / (fx.sv * t);
                if (value < 0.0f) {
                    ++floored;
                    value = 0.0f;
                }
                u[s] = value;
            } else {
                double value = __longlong_as_double(sum[j]);
                if (value < 0.0) {
                    ++floored;
                    floor_added += -value * tissue_storage(a, t);
                    value = 0.0;
                }
                u[s] = (REAL)value;
            }
        }
    }
    if constexpr (SINGLE) flag_range(a, fx);
    count_of[threadIdx.x] = floored;
    amount_of[threadIdx.x] = floor_added;
    __syncthreads();
    for (u32 half = SWEEP_THREADS / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) {
            count_of[threadIdx.x] += count_of[threadIdx.x + half];
            if constexpr (!SINGLE) amount_of[threadIdx.x] += amount_of[threadIdx.x + half];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        count[blockIdx.x] = count_of[0];
        if constexpr (!SINGLE) added[blockIdx.x] = amount_of[0];
    }
}

// The step's cells floored and amount added (`dif_apply`'s `n` blocks', the amount in double
// alone) summed in a fixed order and added to the tally since time 0, `tally[0]` the cells and
// `tally[1]` the bits of the amount in double: by one block of DIF_TREE_THREADS threads, thread b
// over the blocks b, b + DIF_TREE_THREADS, .. in ascending order, then a fixed tree.
extern "C" __global__ void __launch_bounds__(DIF_TREE_THREADS)
    dif_floored(const u64* count, const double* added, u32 n, unsigned long long* tally) {
    __shared__ u64 count_of[DIF_TREE_THREADS];
    const u32 b = threadIdx.x;
    u64 cells = 0;
    for (u32 m = b; m < n; m += DIF_TREE_THREADS) cells += count[m];
    count_of[b] = cells;
    __syncthreads();
    for (u32 half = DIF_TREE_THREADS / 2; half > 0; half >>= 1) {
        if (b < half) {
            count_of[b] += count_of[b + half];
        }
        __syncthreads();
    }
    if (b == 0) {
        tally[0] += count_of[0];
    }
    if constexpr (!SINGLE) {
        __shared__ double amount_of[DIF_TREE_THREADS];
        double amount = 0.0;
        for (u32 m = b; m < n; m += DIF_TREE_THREADS) amount += added[m];
        amount_of[b] = amount;
        __syncthreads();
        for (u32 half = DIF_TREE_THREADS / 2; half > 0; half >>= 1) {
            if (b < half) {
                amount_of[b] += amount_of[b + half];
            }
            __syncthreads();
        }
        if (b == 0) {
            tally[1] = (unsigned long long)__double_as_longlong(
                __longlong_as_double((long long)tally[1]) + amount_of[0]);
        }
    }
}

// The amount of the step through each held link (a boundary face of a tissue cell of a
// conductance above 0) booked into its face's totals, a thread per boundary face: what entered
// the cell, `-h D (x_c - w)`, into its inflow where at least 0, else its negative into its
// outflow, each a compensated sum over the steps (`held_in` and `held_out`, two doubles a face);
// in single the units the cell's amount gave, `rint(k D (x_c - w))` in float, into the sweep's
// own totals of the face (an i128 each), so the balance closes exactly.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    dif_book(const Arrays a, double* held_in, double* held_out) {
    const u64 f = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (f >= a.bound_n) return;
    const u32 s = a.bound_cell[f];
    if (a.word[s] & NODE) return;
    const REAL c = a.bound_diffusive[f];
    if (!(c > (REAL)0)) return;
    const REAL xc = dif_x(a)[a.voxel[s]];
    if constexpr (SINGLE) {
        Fixed fx = fixed_of(a);
        const long long moved = units(fx, c * (xc - inflow_end_f(a, a.bound_of[f])), fx.k);
        if (moved <= 0) {
            add_i128((u64*)a.inflow + 2 * f, -moved);
        } else {
            add_i128((u64*)a.outflow + 2 * f, moved);
        }
        flag_range(a, fx);
    } else {
        const double entering =
            -(step_h(a) * ((double)c * ((double)xc - inflow_end(a, a.bound_of[f]))));
        double* sums = entering >= 0.0 ? held_in : held_out;
        Neumaier total = {sums[2 * f], sums[2 * f + 1]};
        neumaier_add(&total, entering >= 0.0 ? entering : -entering);
        sums[2 * f] = total.sum;
        sums[2 * f + 1] = total.compensation;
    }
}
