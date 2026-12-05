// The multirate transport on the device (crates/voxel/src/transport/cuda.rs), the scheme of the
// CPU (crates/voxel/src/transport/cpu.rs) step for step: the concentrations, the stages, the
// predictions, the ceilings and the fluxes in REAL; each cell's sum of its fluxes, its register,
// its continuity residual and its update in double, rounded to REAL once toward zero, the
// amount the rounding leaves out (never negative for an update that is not) kept in its register
// for its next step (in float a cell an ulp below its upstream neighbour would otherwise lose the
// same increment below half an ulp at every step); the amounts that cross the boundary and the
// compensation's amount summed in double. The module is compiled without fused multiply-adds
// (--fmad=false), so that each operation rounds as the CPU's does.
//
// The cells keep the order of the plan (the tissue cells, then the nodes). The faces are grouped
// by level, and within a level by kind (tissue faces along x, y and z, edges, well links), the
// boundary faces by level; the flux array holds the faces' fluxes, then the boundary faces'. Each
// cell finds its faces through two compressed rows: those of its own level (`own`), and those of
// the level above its own (`fine`), whose fluxes go to its register. A link is the index of a
// face in the flux array with the bit SIGN set where the cell is the face's upwind cell (the
// face's flux leaves it); a boundary face's flux enters its cell. A cell sums its links in the
// order of the plan's row, as the CPU does.
//
// A level's event launches its faces' kernel (a thread per face, then per boundary face) and its
// cells' kernels (a thread per cell): no value is written by two threads, every sum runs in a
// fixed order, and no atomic adds a float. The kernels of a base step are captured into a CUDA
// graph once; a base step's step lengths (one per level) and the inflow concentrations at each
// event are read from the device (`steps`, `outside`), written before each launch of the graph.

// The index of no cell: a face without a cell upwind of its upwind cell.
#define NONE 0xffffffffu

// The bit of a link that marks the face's upwind cell.
#define SIGN 0x80000000u

// A compensated (Neumaier) sum in double at `acc`: the running sum, then the rounding errors of
// its additions; `value` added, as the CPU's `Neumaier::add`.
__device__ __forceinline__ void neumaier_add(double* acc, double value) {
    const double sum = acc[0];
    const double t = sum + value;
    acc[1] += fabs(sum) >= fabs(value) ? (sum - t) + value : (value - t) + sum;
    acc[0] = t;
}

// `x` rounded toward zero to REAL (in double `x` itself): the rounded value is no larger in
// magnitude than `x`, and has its sign, so the remainder `x - rounded` has the sign of `x` too.
__device__ __forceinline__ REAL toward_zero(double x) {
    if (sizeof(REAL) == sizeof(float)) return (REAL)__double2float_rz(x);
    return (REAL)x;
}

// The lesser and the greater of two values, in either precision.
__device__ __forceinline__ float lesser(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ double lesser(double a, double b) { return fmin(a, b); }
__device__ __forceinline__ float greater(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ double greater(double a, double b) { return fmax(a, b); }

// Positive infinity in REAL.
__device__ __forceinline__ REAL infinity() { return (REAL)__int_as_float(0x7f800000); }

// The concentration of cell `c` a face of level `l` reads at substep `s` of the base step, at the
// start (`end` 0) or the end (`end` 1) of its interval, with `max` the highest level: a cell of
// a finer level is at that time already, `u`; a cell of the level its own value, `u` at the
// start and its first stage `stage` at the end; a cell of a coarser level `k` within its
// interval, at the fraction `theta` of it, `min((1 - theta) u + theta P, ceiling)` with its
// prediction `P`.
__device__ __forceinline__ REAL read(u32 c, u32 l, u64 s, u32 end, u32 max,
                                     const unsigned char* level, const REAL* u,
                                     const REAL* stage, const REAL* predicted,
                                     const REAL* ceiling) {
    const u32 k = level[c];
    if (k > l) return u[c];
    if (k == l) return end ? stage[c] : u[c];
    const u64 span = 1ull << (max - k);
    const u64 into = end ? (s - 1) % span + 1 : s % span;
    if (into == 0) return u[c];
    const REAL theta = (REAL)into / (REAL)span;
    return lesser(((REAL)1 - theta) * u[c] + theta * predicted[c], ceiling[c]);
}

// The flux of a face from its upwind value `up` to its downwind value `down` with the flow
// `flow` and the diffusive conductance `diffusive`: the flow times the upwind value,
// reconstructed by MUSCL with the van Leer limiter from the value `far` behind it where `has_far`,
// plus the diffusive flux (the CPU's `face_flux`).
__device__ __forceinline__ REAL face_flux(REAL up, REAL down, REAL far, bool has_far, REAL flow,
                                          REAL diffusive) {
    REAL value = up;
    if (has_far) {
        const REAL behind = up - far;
        const REAL ahead = down - up;
        if (behind * ahead > (REAL)0) {
            value += behind * ahead / (behind + ahead);
            value = lesser(greater(value, lesser(up, down)), greater(up, down));
        }
    }
    return flow * value + diffusive * (up - down);
}

// The net flux into a cell over its links `links[a..b]` of the fluxes `flux`, summed in double in
// their order.
__device__ __forceinline__ double net(u64 a, u64 b, const u32* links, const REAL* flux) {
    double sum = 0.0;
    for (u64 k = a; k < b; ++k) {
        const u32 link = links[k];
        const double q = (double)flux[link & ~SIGN];
        sum += (link & SIGN) ? -q : q;
    }
    return sum;
}

// The fluxes of the `n_faces` faces of a level from `face0` and its `n_bound` boundary faces from
// `bound0` (a thread each, the faces first) at substep `s` of the base step of `max` levels: at
// the start of the level's interval (`end` 0) the first stage's fluxes into `flux`, at its end
// (`end` 1) the mean of the two stages' fluxes in place of the first's, each boundary face's
// amount `h (F0 + F1) / 2` added to its inflow where it is positive and to its outflow where not
// (a compensated sum each, two doubles). A boundary face's flux is at `bound_at + b` in `flux`; its
// outside concentration is that of its boundary at the event `event`, `outside[event *
// boundaries + boundary]`; `steps[l]` is the level's step in s.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    faces(u32 n_faces, u32 face0, u32 n_bound, u32 bound0, u32 bound_at, u32 l, u64 s, u32 end,
          u32 max, u32 event, u32 boundaries, const double* steps, const REAL* outside,
          const unsigned char* level, const REAL* u, const REAL* stage, const REAL* predicted,
          const REAL* ceiling, const u32* up, const u32* down, const u32* far, const REAL* flow,
          const REAL* diffusive, const u32* bound_cell, const u32* bound_of, const REAL* bound_flow,
          const REAL* bound_diffusive, REAL* flux, double* inflow, double* outflow) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_faces) {
        const u32 f = face0 + (u32)i;
        const REAL a = read(up[f], l, s, end, max, level, u, stage, predicted, ceiling);
        const REAL b = read(down[f], l, s, end, max, level, u, stage, predicted, ceiling);
        const u32 behind = far[f];
        const REAL c = behind == NONE
                           ? (REAL)0
                           : read(behind, l, s, end, max, level, u, stage, predicted, ceiling);
        const REAL q = face_flux(a, b, c, behind != NONE, flow[f], diffusive[f]);
        flux[f] = end ? (REAL)0.5 * (flux[f] + q) : q;
        return;
    }
    if (i >= (u64)n_faces + n_bound) return;
    const u32 b = bound0 + (u32)(i - n_faces);
    // A boundary face's cell is of the level.
    const u32 cell = bound_cell[b];
    const REAL inside = end ? stage[cell] : u[cell];
    const REAL there = outside[(u64)event * boundaries + bound_of[b]];
    const REAL q_in = bound_flow[b];
    const REAL carried = q_in > (REAL)0 ? there : inside;
    const REAL q = q_in * carried + bound_diffusive[b] * (there - inside);
    const u64 at = (u64)bound_at + b;
    if (!end) {
        flux[at] = q;
        return;
    }
    const REAL mean = (REAL)0.5 * (flux[at] + q);
    flux[at] = mean;
    const double amount = steps[l] * (double)mean;
    if (amount >= 0.0) {
        neumaier_add(inflow + 2 * (u64)b, amount);
    } else {
        neumaier_add(outflow + 2 * (u64)b, -amount);
    }
}

// What a thread of a launch over the cells of a level and the cells below it works on. Each list
// (the level's cells from `own0` in `own`, the cells below from `below0` in `below`) holds its
// short rows, a thread each in blocks of TRANSPORT_THREADS, then its long rows, a block each:
// the blocks are those of the level's short rows, its long rows, the short rows below, the long
// rows below. A block's threads all have the same role.
struct Item {
    // The list: 0 the level's cells, 1 the cells below it.
    u32 list;
    // Whether the row is long: the block sums it.
    bool block;
    // Whether the thread has a cell (a short row) or its block one (a long row).
    bool active;
    // The cell's place in its list.
    u64 at;
};

__device__ __forceinline__ Item item_of(u32 own_short, u32 own_long, u32 own0, u32 below_short,
                                        u32 below_long, u32 below0) {
    u32 b = blockIdx.x;
    const u32 t = threadIdx.x;
    const u32 own_blocks = (own_short + TRANSPORT_THREADS - 1) / TRANSPORT_THREADS;
    if (b < own_blocks) {
        const u64 i = (u64)b * TRANSPORT_THREADS + t;
        return Item{0, false, i < own_short, own0 + i};
    }
    b -= own_blocks;
    if (b < own_long) return Item{0, true, true, (u64)own0 + own_short + b};
    b -= own_long;
    const u32 below_blocks = (below_short + TRANSPORT_THREADS - 1) / TRANSPORT_THREADS;
    if (b < below_blocks) {
        const u64 i = (u64)b * TRANSPORT_THREADS + t;
        return Item{1, false, i < below_short, below0 + i};
    }
    b -= below_blocks;
    return Item{1, true, b < below_long, (u64)below0 + below_short + b};
}

// The net flux into the cell of `item` over its links `links[a..b]`, in double: summed by the
// thread in their order for a short row, by the block in a tree of its strided sums for a long
// row (every thread of the block calls it, with `shared` TRANSPORT_THREADS values).
__device__ __forceinline__ double row_net(const Item& item, u64 a, u64 b, const u32* links,
                                          const REAL* flux, double* shared) {
    if (!item.block) return net(a, b, links, flux);
    double sum = 0.0;
    for (u64 k = a + threadIdx.x; k < b; k += TRANSPORT_THREADS) {
        const u32 link = links[k];
        const double q = (double)flux[link & ~SIGN];
        sum += (link & SIGN) ? -q : q;
    }
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (u32 w = TRANSPORT_THREADS / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) shared[threadIdx.x] += shared[threadIdx.x + w];
        __syncthreads();
    }
    const double total = shared[0];
    __syncthreads();
    return total;
}

// Whether the thread writes the result of the cell of `item`: its own short row's, or the first
// thread of the block of a long row.
__device__ __forceinline__ bool writes(const Item& item) {
    return item.active && (!item.block || threadIdx.x == 0);
}

// The first stage of the cells of level `l` from `own0` in the cells by level (`own_short` short
// rows, then `own_long` long rows; their rows over `own_links` from `own_offsets`):
// `u* = u + (h (sum(+-F0) + d u) + R) / S` into `stage`, with the level's step `h`, the cell's
// continuity residual `d`, register `R` and storage `S`, in double and rounded to REAL. The
// compensation's amount over the stage, `sum_c h d_c (u_c + u*_c) / 2`, is added to the
// compensated sum of each block, `continuity[2 (block0 + block)]`, the block's terms added in a
// tree in double.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    stage_cells(u32 own_short, u32 own_long, u32 own0, u32 l, u32 block0, const double* steps,
                const u32* own, const u64* own_offsets, const u32* own_links, const REAL* flux,
                const REAL* u, const double* reg, const REAL* storage, const double* residual,
                REAL* stage, double* continuity) {
    __shared__ double shared[TRANSPORT_THREADS];
    __shared__ double terms[TRANSPORT_THREADS];
    const Item item = item_of(own_short, own_long, own0, 0, 0, 0);
    const double h = steps[l];
    double term = 0.0;
    if (item.active) {
        const u64 o = item.at;
        const double sum =
            row_net(item, own_offsets[o], own_offsets[o + 1], own_links, flux, shared);
        if (writes(item)) {
            const u32 c = own[o];
            const double uc = (double)u[c];
            const double d = residual[c];
            const double compensated = d * (0.5 * (uc + uc));
            const REAL next = (REAL)(uc + (h * (sum + compensated) + reg[c]) / (double)storage[c]);
            stage[c] = next;
            term = h * (d * (0.5 * (uc + (double)next)));
        }
    }
    terms[threadIdx.x] = term;
    __syncthreads();
    for (u32 w = TRANSPORT_THREADS / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) terms[threadIdx.x] += terms[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) neumaier_add(continuity + 2 * ((u64)block0 + blockIdx.x), terms[0]);
}

// The end of the step of the cells of level `l` from `own0` (`own_short` and `own_long`) and of
// the cells of level `l - 1` with a face of level `l` from `below0` in `below` (`below_short` and
// `below_long`; their rows of the level above theirs over `fine_links` from `fine_offsets`), with
// the faces' mean fluxes `flux`: a cell of the level takes `u + (h (sum(+-F) + d (u + u*) / 2) +
// R) / S` with its stage `u*`, rounded to REAL toward zero, and its register keeps the amount the
// rounding left out; a cell of the level below adds `h sum(+-F)` to its register.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    update_cells(u32 own_short, u32 own_long, u32 own0, u32 below_short, u32 below_long,
                 u32 below0, u32 l, const double* steps, const u32* own, const u64* own_offsets,
                 const u32* own_links, const u32* below, const u64* fine_offsets,
                 const u32* fine_links, const REAL* flux, const REAL* stage, const REAL* storage,
                 const double* residual, REAL* u, double* reg) {
    __shared__ double shared[TRANSPORT_THREADS];
    const Item item = item_of(own_short, own_long, own0, below_short, below_long, below0);
    if (!item.active) return;
    const double h = steps[l];
    const u64 o = item.at;
    if (item.list == 0) {
        const double sum =
            row_net(item, own_offsets[o], own_offsets[o + 1], own_links, flux, shared);
        if (!writes(item)) return;
        const u32 c = own[o];
        const double uc = (double)u[c];
        const double s = (double)storage[c];
        const double compensated = residual[c] * (0.5 * (uc + (double)stage[c]));
        const double next = uc + (h * (sum + compensated) + reg[c]) / s;
        const REAL rounded = toward_zero(next);
        u[c] = rounded;
        // The amount the rounding left out stays in the register, for the cell's next step: 0 in
        // double; in single below a unit of the last place of a float times the storage, of the
        // sign of `next`, so never negative for a cell that is not.
        reg[c] = (next - (double)rounded) * s;
        return;
    }
    const double sum =
        row_net(item, fine_offsets[o], fine_offsets[o + 1], fine_links, flux, shared);
    if (!writes(item)) return;
    const u32 c = below[o];
    reg[c] = reg[c] + h * sum;
}

// The highest concentration the finer level may read for a cell with the concentration `u` and
// `a = u + h (sum(+-F0) + d u) / S` at the start of its interval, with `own = h K_own / S` and
// `fine = h K_fine / S`: `max(u, min(a, (u + rho a) / (1 + rho)) / fine)` with `rho = 1 - own`,
// infinite without faces of the finer level (the CPU's `ceiling`).
__device__ __forceinline__ double ceiling_of(double u, double a, double own, double fine) {
    if (fine <= 0.0) return (double)infinity();
    const double rho = 1.0 - own;
    return fmax(u, fmin(a, (u + rho * a) / (1.0 + rho)) / fine);
}

// The predictions at the start of the interval of level `l`, with the first stage's fluxes
// `flux`: each cell of the level (`own_short` and `own_long` from `own0`; none at the finest
// level) sets its prediction to `a = u + h (sum(+-F0) + d u) / S` and its ceiling; each cell of
// level `l - 1` with a face of level `l` (`below_short` and `below_long` from `below0`, where its
// interval starts here too) adds `2 h sum(+-F0) / S` of its faces of level `l`, its prediction
// then a forward Euler step over its interval with all its faces. `own_rate` and `fine_rate` are
// `K / S` over a cell's faces of its own level and of the level above.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    predict_cells(u32 own_short, u32 own_long, u32 own0, u32 below_short, u32 below_long,
                  u32 below0, u32 l, const double* steps, const u32* own, const u64* own_offsets,
                  const u32* own_links, const u32* below, const u64* fine_offsets,
                  const u32* fine_links, const REAL* flux, const REAL* u, const REAL* storage,
                  const double* residual, const REAL* own_rate, const REAL* fine_rate,
                  REAL* predicted, REAL* ceiling) {
    __shared__ double shared[TRANSPORT_THREADS];
    const Item item = item_of(own_short, own_long, own0, below_short, below_long, below0);
    if (!item.active) return;
    const double h = steps[l];
    const u64 o = item.at;
    if (item.list == 0) {
        const double fluxes =
            row_net(item, own_offsets[o], own_offsets[o + 1], own_links, flux, shared);
        if (!writes(item)) return;
        const u32 c = own[o];
        const double u0 = (double)u[c];
        const double sum = fluxes + residual[c] * u0;
        const double a = u0 + h * sum / (double)storage[c];
        predicted[c] = (REAL)a;
        const double own_share = h * (double)own_rate[c];
        const double fine_share = h * (double)fine_rate[c];
        ceiling[c] = (REAL)ceiling_of(u0, a, own_share, fine_share);
        return;
    }
    const double sum =
        row_net(item, fine_offsets[o], fine_offsets[o + 1], fine_links, flux, shared);
    if (!writes(item)) return;
    const u32 c = below[o];
    predicted[c] = (REAL)((double)predicted[c] + 2.0 * h * sum / (double)storage[c]);
}

// The first pass of the amount `sum_c (S_c u_c + R_c)` over the cells `begin..end` between
// base steps, with each cell's register `R_c` holding the amount its last rounding left out, in
// double: a partial sum per block into `partial` (DOT_BLOCKS values), the shape of the
// perfusion's dot product.
extern "C" __global__ void __launch_bounds__(DOT_THREADS)
    amount_partial(u64 begin, u64 end, const REAL* storage, const REAL* u, const double* reg,
                   double* partial) {
    __shared__ double s[DOT_THREADS];
    double sum = 0.0;
    for (u64 i = begin + (u64)blockIdx.x * DOT_THREADS + threadIdx.x; i < end;
         i += (u64)DOT_BLOCKS * DOT_THREADS) {
        sum += (double)storage[i] * (double)u[i] + reg[i];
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
    amount_final(const double* partial, double* out) {
    __shared__ double s[DOT_BLOCKS];
    s[threadIdx.x] = partial[threadIdx.x];
    __syncthreads();
    for (u32 w = DOT_BLOCKS / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = s[0];
}
