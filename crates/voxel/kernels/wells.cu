// The wells' terms of the perfusion solve (crates/voxel/src/perfusion/cuda.rs), from the balls
// of `wells.cuh`, which the engine prepends (and `scan.cuh`, whose scans build the links'
// compressed rows): compiled with `--fmad=false`, so each sum has the bits of the CPU's
// (crates/voxel/src/perfusion/cpu.rs).
//
// The links of the voxels in compressed rows (the Rust `crate::cuda::wells::WellCsr`): voxel
// `v`'s are `entry[start[v]..start[v + 1]]` in the order of the wells, each `w << 8 | inside`,
// its ball and the voxel's samples inside it; a voxel's links are found from them where the
// solve has them (`start` given), else from the balls.

// The bits of a link's entry below its ball.
constexpr u32 INSIDE_BITS = 8;
static_assert(WELL_SAMPLES < (1u << INSIDE_BITS), "a voxel's samples inside a ball in a byte");

// Calls `f(w, g)` with the ball and the conductance of each link of the voxel (i, j, k) at `at`
// of the tissue fraction `tissue`, the balls in their order: from the links' compressed rows
// `start` and `entry` where `start` is given, else from the balls (`for_each_covering`). The
// conductance `G w / W` is the same from either.
template <typename F>
__device__ __forceinline__ void for_each_voxel_link(const Wells& wells, const u32* start,
                                                    const u32* entry, u32 i, u32 j, u32 k,
                                                    u64 at, float tissue, F f) {
    if (start == nullptr) {
        for_each_covering(wells, i, j, k, tissue, [](u32) { return true; }, f);
        return;
    }
    const u32 end = start[at + 1];
    for (u32 e = start[at]; e < end; ++e) {
        const u32 link = entry[e];
        const u32 w = link >> INSIDE_BITS;
        const double weight = well_weight(link & ((1u << INSIDE_BITS) - 1), tissue);
        const Ball& b = wells.balls[w];
        f(w, b.conductance * weight / b.weight);
    }
}

// The links of each voxel into `start` at the voxel, scanned after into the rows' starts.
extern "C" __global__ void link_counts(u32 nx, u32 ny, u32 nz, Wells wells, const float* tissue,
                                       u32* start) {
    const u64 i = row_thread();
    const u32 j = blockIdx.y, k = blockIdx.z;
    if (i >= nx) return;
    const u64 at = cell(i, j, k, nx, ny);
    u32 count = 0;
    const auto every = [](u32) { return true; };
    for_each_covering_ball(wells, (u32)i, j, k, tissue[at], every,
                           [&](u32, const Ball&, u32, double) { ++count; });
    start[at] = count;
}

// The links of each voxel from its row's start on, in the order of the wells.
extern "C" __global__ void link_fill(u32 nx, u32 ny, u32 nz, Wells wells, const float* tissue,
                                     const u32* start, u32* entry) {
    const u64 i = row_thread();
    const u32 j = blockIdx.y, k = blockIdx.z;
    if (i >= nx) return;
    const u64 at = cell(i, j, k, nx, ny);
    u32 e = start[at];
    const auto every = [](u32) { return true; };
    for_each_covering_ball(wells, (u32)i, j, k, tissue[at], every,
                           [&](u32 w, const Ball&, u32 inside, double) {
                               entry[e++] = w << INSIDE_BITS | inside;
                           });
}

// The flows into each voxel from the nodes of its wells, `sum g x_w` over its links in the order
// of the balls with `node[w]` the value of ball `w`'s node, added to 0. At the voxels with a link:
// `apply` (`load` 0) takes it from `y`, `y -= sum`; `load` (1) sets the multigrid's right-hand
// side to it plus the conjugate gradient's `r`, `b = r + sum` in `REAL`.
extern "C" __global__ void to_voxels(u32 nx, u32 ny, u32 nz, Wells wells, const float* tissue,
                                     const u32* start, const u32* entry, const double* node,
                                     u32 load, const double* r, double* y, REAL* b) {
    const u64 i = row_thread();
    const u32 j = blockIdx.y, k = blockIdx.z;
    if (i >= nx) return;
    const u64 at = cell(i, j, k, nx, ny);
    double sum = 0.0;
    bool any = false;
    for_each_voxel_link(wells, start, entry, (u32)i, j, k, at, tissue[at], [&](u32 w, double g) {
        sum += g * node[w];
        any = true;
    });
    if (!any) return;
    if (load) {
        b[at] = (REAL)(r[at] + sum);
    } else {
        y[at] -= sum;
    }
}

// The sums of `ball_sums`.
constexpr u32 FLOW = 0, MAGNITUDE = 1, TERMINAL = 2;

// The term of `ball_sums` by `mode` of a link of the conductance `g` to the voxel `v` of a ball
// whose node has the value `n`.
__device__ __forceinline__ double ball_term(u32 mode, const double* x, double n, u64 v, double g) {
    return mode == FLOW        ? g * x[v]
           : mode == MAGNITUDE ? g * (n + fabs(x[v]))
                               : g * (n - x[v]);
}

// The sum over each ball's links in the shape of every ball sum (`ball_warp_sum`), a warp per
// ball, by `mode`: FLOW, `sum g x[v]` (the flow into its node from voxels at `x`); MAGNITUDE,
// `sum g (node[w] + |x[v]|)` (its couplings' magnitude, `node[w]` the absolute value of its
// node's); TERMINAL, `sum g (node[w] - x[v])` (the flow out of its node into voxels at `x`,
// `node[w]` its node's): the CPU's sums (crates/voxel/src/perfusion/cpu.rs) bit for bit.
extern "C" __global__ void ball_sums(Wells wells, const float* tissue, const double* x,
                                     const double* node, u32 mode, double* out) {
    const u64 w = ((u64)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const u32 lane = threadIdx.x % 32;
    // The warp's lanes are all of one ball, or all past the last.
    if (w >= wells.count) return;
    const Ball b = wells.balls[w];
    const double n = mode == FLOW ? 0.0 : node[w];
    const double sum = ball_warp_sum(
        wells, b, tissue, [&](u64 v, double g) { return ball_term(mode, x, n, v, g); },
        [](u64, u32, double) {});
    if (lane == 0) out[w] = sum;
}

// `ball_sums` with each segment's sum besides, into `segments` at the segment (the ball's first
// `segment_first[w]`, its rows' segments row after row, each row's left to right; a segment
// without a term untouched): the parts of the sums, which the tests compare with the CPU's.
extern "C" __global__ void ball_parts(Wells wells, const float* tissue, const double* x,
                                      const double* node, u32 mode, const u64* segment_first,
                                      double* segments, double* out) {
    const u64 w = ((u64)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const u32 lane = threadIdx.x % 32;
    if (w >= wells.count) return;
    const Ball b = wells.balls[w];
    const double n = mode == FLOW ? 0.0 : node[w];
    const u32 per_row = row_segments(b), leftmost = b.origin[0] / PARTITION_ALIGN;
    const double sum = ball_warp_sum(
        wells, b, tissue, [&](u64 v, double g) { return ball_term(mode, x, n, v, g); },
        [&](u64 at, u32 s, double part) {
            if (lane % PARTITION_ALIGN == 0) {
                segments[segment_first[w] + at * per_row + (s - leftmost)] = part;
            }
        });
    if (lane == 0) out[w] = sum;
}
