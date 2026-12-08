// The wells' terms of the perfusion solve (crates/voxel/src/perfusion/cuda.rs), from the balls
// of `wells.cuh`, which the engine prepends (and `scan.cuh`, whose scans build the links'
// compressed rows): compiled with `--fmad=false`, so each sum has the bits of the CPU's
// (crates/voxel/src/perfusion/cpu.rs).
//
// The links of the voxels in compressed rows (the Rust `crate::cuda::wells::WellCsr`): voxel
// `v`'s are `entry[start[v]..start[v + 1]]` in the order of the wells, each `w << 8 | inside`,
// its ball and the voxel's samples inside it; a voxel's links are found from them where the
// solve has them (`start` given), else from the balls.
//
// The finest level of the operator (`Fine`) is read by the conjugate gradient's and the
// multigrid's kernels (vector.cu and multigrid.cu, which follow this file in the engine's
// source): each voxel's diagonal recomputed from its faces and its wells' links, but the
// multigrid's in REAL where the solve keeps it.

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
extern "C" __global__ void link_counts(u32 nx, u32 ny, u32 nz, Wells wells,
                                       LumenSamples tissue, u32* start) {
    const u64 i = row_thread();
    const u32 j = blockIdx.y, k = blockIdx.z;
    if (i >= nx) return;
    const u64 at = cell(i, j, k, nx, ny);
    u32 count = 0;
    const auto every = [](u32) { return true; };
    for_each_covering_ball(wells, (u32)i, j, k, fraction(tissue, at), every,
                           [&](u32, const Ball&, u32, double) { ++count; });
    start[at] = count;
}

// The links of each voxel from its row's start on, in the order of the wells.
extern "C" __global__ void link_fill(u32 nx, u32 ny, u32 nz, Wells wells,
                                     LumenSamples tissue, const u32* start, u32* entry) {
    const u64 i = row_thread();
    const u32 j = blockIdx.y, k = blockIdx.z;
    if (i >= nx) return;
    const u64 at = cell(i, j, k, nx, ny);
    u32 e = start[at];
    const auto every = [](u32) { return true; };
    for_each_covering_ball(wells, (u32)i, j, k, fraction(tissue, at), every,
                           [&](u32 w, const Ball&, u32 inside, double) {
                               entry[e++] = w << INSIDE_BITS | inside;
                           });
}

// The finest level of the perfusion's operator, its tissue block (the Rust `FineArg` in
// crates/voxel/src/perfusion/cuda.rs), from which every kernel recomputes a voxel's diagonal:
// the conductances of the voxels' faces towards +x, +y and +z in double (the problem's, those
// beside a bead voxel among them), the voxels' bead tags (none without beads), and the wells
// with the voxels' tissue fractions (none without wells) and their links in compressed rows
// (`start` none where they are found from the balls). The multigrid reads the diagonal as REAL
// from `diagonal` where the solve keeps it (none else, `store_diagonal`), the same values.
struct Fine {
    typedef double Face;
    const double* face[3];
    const unsigned char* tags;
    LumenSamples tissue;
    const u32* start;
    const u32* entry;
    const REAL* diagonal;
    Wells wells;
};
static_assert(sizeof(Fine) == 136, "the Rust FineArg");
// NVRTC has no offsetof: `wells`, the last member, of 8-byte alignment, ends the struct.
static_assert(sizeof(Fine) - sizeof(Wells) == 64, "the Rust FineArg's wells");

// Whether the voxel at `at` lies in a bead, held at its bead's pressure: no unknown.
__device__ __forceinline__ bool in_bead(const Fine& op, u64 at) {
    return op.tags != nullptr && op.tags[at] != 0;
}

// The links of the voxel (i, j, k) at `at`: the sum of their conductances in the order of the
// balls from 0 into `well` (the CPU's `well_diagonal`), and with `node` (a value per well) the
// sum of `g node[w]` from 0 into `flow`; whether it has a link.
__device__ __forceinline__ bool well_links(const Fine& op, u32 i, u32 j, u32 k, u64 at,
                                           const double* node, double& well, double& flow) {
    well = 0.0;
    flow = 0.0;
    if (op.wells.count == 0) return false;
    bool any = false;
    for_each_voxel_link(op.wells, op.start, op.entry, i, j, k, at, fraction(op.tissue, at),
                        [&](u32 w, double g) {
                            well += g;
                            if (node != nullptr) flow += g * node[w];
                            any = true;
                        });
    return any;
}

// The sum of the conductances of the faces of the voxel (i, j, k) at `at` of a grid of nx by ny
// by nz voxels within the grid, from 0 in the order -x, +x, -y, +y, -z, +z.
__device__ __forceinline__ double face_sum(const Fine& op, u64 i, u64 j, u64 k, u64 at, u64 nx,
                                           u64 ny, u64 nz) {
    const u64 sy = nx, sz = nx * ny;
    double sum = 0.0;
    if (i > 0) sum += op.face[0][at - 1];
    if (i + 1 < nx) sum += op.face[0][at];
    if (j > 0) sum += op.face[1][at - sy];
    if (j + 1 < ny) sum += op.face[1][at];
    if (k > 0) sum += op.face[2][at - sz];
    if (k + 1 < nz) sum += op.face[2][at];
    return sum;
}

// The diagonal of the voxel (i, j, k) at `at`: the conductances of its faces plus those of its
// wells' links, 0 in a bead; the CPU's (`Tissue::new` in crates/voxel/src/perfusion/mod.rs),
// bit for bit. A voxel is an unknown where it is above 0.
__device__ __forceinline__ double fine_diagonal(const Fine& op, u64 i, u64 j, u64 k, u64 at,
                                                u64 nx, u64 ny, u64 nz) {
    if (in_bead(op, at)) return 0.0;
    double well, flow;
    well_links(op, (u32)i, (u32)j, (u32)k, at, nullptr, well, flow);
    return face_sum(op, i, j, k, at, nx, ny, nz) + well;
}

// Whether the voxel (i, j, k) at `at` is an unknown by its diagonal taken as T, `(T)
// fine_diagonal(..) > 0`: its wells' links walked only where its faces' sum is 0 as T (the sum
// with them rounds to at least the faces' alone).
template <typename T>
__device__ __forceinline__ bool fine_unknown(const Fine& op, u64 i, u64 j, u64 k, u64 at, u64 nx,
                                             u64 ny, u64 nz) {
    if (in_bead(op, at)) return false;
    const double faces = face_sum(op, i, j, k, at, nx, ny, nz);
    if ((T)faces > (T)0) return true;
    double well, flow;
    well_links(op, (u32)i, (u32)j, (u32)k, at, nullptr, well, flow);
    return (T)(faces + well) > (T)0;
}

// The conductance of the face of the voxel (i, j, k) at `at` towards +`d` that joins two
// unknowns, 0 for any other: on the upper side of the grid of nx by ny by nz voxels or beside a
// bead voxel (a face of a conductance above 0 adds it to the diagonals of both its voxels).
__device__ __forceinline__ double open_face(const Fine& op, u32 d, u64 i, u64 j, u64 k, u64 at,
                                            u64 nx, u64 ny, u64 nz) {
    const u64 ijk[3] = {i, j, k};
    const u64 n[3] = {nx, ny, nz};
    const u64 stride[3] = {1, nx, nx * ny};
    if (ijk[d] + 1 >= n[d] || in_bead(op, at) || in_bead(op, at + stride[d])) return 0.0;
    return op.face[d][at];
}

// The part of the diagonal of the voxel (i, j, k) at `at` from its faces to bead voxels, whose
// far side is held, from 0 in the order of the faces; 0 in a bead and without beads (the CPU's
// `Tissue::held`).
__device__ __forceinline__ double held_sum(const Fine& op, u64 i, u64 j, u64 k, u64 at, u64 nx,
                                           u64 ny, u64 nz) {
    if (op.tags == nullptr || op.tags[at] != 0) return 0.0;
    const u64 sy = nx, sz = nx * ny;
    const unsigned char* t = op.tags;
    double sum = 0.0;
    if (i > 0 && t[at - 1] != 0) sum += op.face[0][at - 1];
    if (i + 1 < nx && t[at + 1] != 0) sum += op.face[0][at];
    if (j > 0 && t[at - sy] != 0) sum += op.face[1][at - sy];
    if (j + 1 < ny && t[at + sy] != 0) sum += op.face[1][at];
    if (k > 0 && t[at - sz] != 0) sum += op.face[2][at - sz];
    if (k + 1 < nz && t[at + sz] != 0) sum += op.face[2][at];
    return sum;
}

// The sums of `ball_sums`.
constexpr u32 FLOW = 0, MAGNITUDE = 1, TERMINAL = 2;

// The term of `ball_sums` by `mode` of a link of the conductance `g` to the voxel `v` of a ball
// whose node has the value `n`, the voxels' values `x` of the type X taken as double.
template <typename X>
__device__ __forceinline__ double ball_term(u32 mode, const X* x, double n, u64 v, double g) {
    const double xv = (double)x[v];
    return mode == FLOW        ? g * xv
           : mode == MAGNITUDE ? g * (n + fabs(xv))
                               : g * (n - xv);
}

// The sum over each ball's links in the shape of every ball sum (`ball_warp_sum`), a warp per
// ball, by `mode`: FLOW, `sum g x[v]` (the flow into its node from voxels at `x`); MAGNITUDE,
// `sum g (node[w] + |x[v]|)` (its couplings' magnitude, `node[w]` the absolute value of its
// node's); TERMINAL, `sum g (node[w] - x[v])` (the flow out of its node into voxels at `x`,
// `node[w]` its node's): the CPU's sums (crates/voxel/src/perfusion/cpu.rs) bit for bit. The
// voxels' values of the type X: `ball_sums` takes them in double, `ball_sums_real` in REAL.
template <typename X>
__device__ __forceinline__ void ball_sums_t(const Wells& wells, LumenSamples tissue, const X* x,
                                            const double* node, u32 mode, double* out) {
    const u64 w = ((u64)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const u32 lane = threadIdx.x % 32;
    // The warp's lanes are all of one ball, or all past the last.
    if (w >= wells.count) return;
    const Ball b = wells.balls[w];
    const double n = mode == FLOW ? 0.0 : node[w];
    const double sum = ball_warp_sum(
        wells, b, tissue, [&](u64 v, double g, u32) { return ball_term(mode, x, n, v, g); },
        [](u64, u32, double) {});
    if (lane == 0) out[w] = sum;
}

extern "C" __global__ void ball_sums(Wells wells, LumenSamples tissue, const double* x,
                                     const double* node, u32 mode, double* out) {
    ball_sums_t(wells, tissue, x, node, mode, out);
}

extern "C" __global__ void ball_sums_real(Wells wells, LumenSamples tissue, const REAL* x,
                                          const double* node, u32 mode, double* out) {
    ball_sums_t(wells, tissue, x, node, mode, out);
}

// `ball_sums` with each segment's sum besides, into `segments` at the segment (the ball's first
// `segment_first[w]`, its rows' segments row after row, each row's left to right; a segment
// without a term untouched): the parts of the sums, which the tests compare with the CPU's.
extern "C" __global__ void ball_parts(Wells wells, LumenSamples tissue, const double* x,
                                      const double* node, u32 mode, const u64* segment_first,
                                      double* segments, double* out) {
    const u64 w = ((u64)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const u32 lane = threadIdx.x % 32;
    if (w >= wells.count) return;
    const Ball b = wells.balls[w];
    const double n = mode == FLOW ? 0.0 : node[w];
    const u32 per_row = row_segments(b), leftmost = b.origin[0] / PARTITION_ALIGN;
    const double sum = ball_warp_sum(
        wells, b, tissue, [&](u64 v, double g, u32) { return ball_term(mode, x, n, v, g); },
        [&](u64 at, u32 s, double part) {
            if (lane % PARTITION_ALIGN == 0) {
                segments[segment_first[w] + at * per_row + (s - leftmost)] = part;
            }
        });
    if (lane == 0) out[w] = sum;
}

// The tissue fraction of each of `n` voxels of the samples `lumen` in the lumen into `out`, as
// every kernel takes it (`fraction`): for the tests, against the host's.
extern "C" __global__ void tissue_fractions(u64 n, LumenSamples lumen, float* out) {
    const u64 v = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) out[v] = fraction(lumen, v);
}
