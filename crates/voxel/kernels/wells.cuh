// The wells of the trees mode on the device: the balls around the terminal points, each kept as
// its box of voxels row by row, and the bins that find the balls reaching a voxel (the Rust
// `crate::wells`, whose layouts these mirror). The engine prepends this file, after
// `common.cuh` and `reduce.cuh`, to the kernel sources that take the wells' links; a source
// compiled with `--fmad=false` sums them with the CPU's bits.
//
// Every sum over a ball's links has the shape of the Rust `wells::ball_sum`, which does not
// depend on how a partition of the grid cuts the ball: per segment of each row of the box (its
// voxels between two of the grid's multiples of PARTITION_ALIGN along x, where a cut may fall)
// its terms left to right, per row its segments' sums left to right, and the rows' sums in the
// tree of `reduce::tree_combine` (`ball_warp_sum`; the transport's sweep in `sweep.cu`).
//
// A link of a well joins its node to a voxel of its ball: its conductance `(G w) / W` follows from
// the ball's conductance `G` and the sum `W` of its weights, and the voxel's weight `w`, the
// share of its `WELL_SAMPLES` samples inside the ball (the host's, which the engine defines
// before this file) times its tissue fraction, each in double in this order. A well's links run
// over its box in the order of the voxels, a voxel's over the balls of its bin in the order of the
// terminals.

// A ball's box and conductance: the Rust `crate::cuda::wells::BallArg`.
struct Ball {
    u32 origin[3];  // the box's first voxel along x, y and z
    u32 size[3];    // the box's voxels along x, y and z
    u64 rows;       // the box's first row among the rows, its rows along x by y, then z
    u64 samples;    // the box's first sample count
    double conductance;  // G
    double weight;       // W
    u32 node;            // the well's node, by its index in the graph's nodes
    u32 unused;
};
#ifndef WELL_SAMPLES
#error "the engine defines WELL_SAMPLES, the samples per voxel, before wells.cuh"
#endif
#ifndef PARTITION_ALIGN
#error "PARTITION_ALIGN: undefined (the engine defines it from crate::partition::ALIGN)"
#endif
static_assert(sizeof(Ball) == 64, "the Rust BallArg");

// A row of a ball's box along x: the Rust `crate::wells::BallRow`. Of its voxels, those from
// `first` to `end` have a sample inside the ball, of them those from `inner` to `outer` every
// sample; the counts of the others, from `first` to `inner` and from `outer` to `end`, are at
// `samples` from the ball's first.
struct BallRow {
    unsigned short first, inner, outer, end;
    u32 samples;
};
static_assert(sizeof(BallRow) == 12, "the Rust BallRow");

// The wells of a grid: their balls, rows and sample counts, and the bins of `edge` voxels along
// each axis, `bins` of them along x, y and z, bin `b`'s balls `bin_wells[bin_offsets[b]..
// bin_offsets[b + 1]]` ascending, the offsets 64-bit (they grow with the balls and the bins). The
// Rust `crate::cuda::wells::WellsArg`.
struct Wells {
    const Ball* balls;
    const BallRow* rows;
    const unsigned char* samples;
    const u64* bin_offsets;
    const u32* bin_wells;
    u32 edge;
    u32 bins[3];
    u32 dims[3];
    u32 count;
};
static_assert(sizeof(Wells) == 72, "the Rust WellsArg");

// The samples inside the ball of the row `r`'s voxel `x` (from the box's first), the ball's
// sample counts from the row's at `samples`.
__device__ __forceinline__ u32 row_inside(BallRow r, u32 x, const unsigned char* samples) {
    if (x < r.first || x >= r.end) return 0;
    if (x >= r.inner && x < r.outer) return WELL_SAMPLES;
    if (x < r.inner) return samples[x - r.first];
    return samples[r.inner - r.first + x - r.outer];
}

// The samples of the voxel (i, j, k) inside the ball `b`: 0 outside its box.
__device__ __forceinline__ u32 ball_inside(const Wells& wells, const Ball& b, u32 i, u32 j,
                                           u32 k) {
    const u32 x = i - b.origin[0], y = j - b.origin[1], z = k - b.origin[2];
    // Below the origin the differences wrap past the size.
    if (x >= b.size[0] || y >= b.size[1] || z >= b.size[2]) return 0;
    const BallRow r = wells.rows[b.rows + y + (u64)b.size[1] * z];
    return row_inside(r, x, wells.samples + b.samples + r.samples);
}

// A ball as a bin lists it for the single precision walk of the transport's sweep: the Rust
// `transport::device_plan::WalkBallArg`, a copy per entry of the bins (in their order), so that a
// voxel finds what it needs of each ball of its bin in one sector of 32 bytes: the ball's centre
// from the bin's lower corner in voxels and the well, which decide whether the voxel is in the
// ball, the ball's `G / W` in float, its node's slot and the node's pressure as its pair of floats
// (`split_pressure`).
struct __align__(16) WalkBall {
    float centre[3];  // the ball's centre from the bin's lower corner, in voxels
    u32 ball;         // the well
    float gw;         // G / W in float
    u32 slot;         // the slot of the well's node
    float2 p;         // the node's pressure (split_pressure)
};
static_assert(sizeof(WalkBall) == 32, "the Rust WalkBallArg");

// The samples of the voxel (i, j, k) inside the ball `b` of its bin, the voxel's centre `(x, y,
// z)` from the bin's lower corner in voxels, of the squared distances in voxels `inner2` and
// `outer2` from a ball's centre (the Rust `WalkArg`'s): within `inner2` of the centre every
// sample of the voxel lies inside the ball, beyond `outer2` none, each by a margin far above the
// rounding of the distance in float, so no row is read for them. Between, the ball's row of the
// voxel (`ball_inside`), its sample counts only where the voxel is not in the row's run of voxels
// with every sample inside.
__device__ __forceinline__ u32 walk_inside(const Wells& wells, const WalkBall& b, float x,
                                           float y, float z, u32 i, u32 j, u32 k, float inner2,
                                           float outer2) {
    const float dx = x - b.centre[0], dy = y - b.centre[1], dz = z - b.centre[2];
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < inner2) return WELL_SAMPLES;
    if (d2 > outer2) return 0;
    return ball_inside(wells, wells.balls[b.ball], i, j, k);
}

// The bits of an entry of the compact table of the well links (the Rust
// `crate::cuda::wells::CompactLinks`) below its well: the samples of the link's voxel inside the
// well's ball, so that the table holds a link in 32 bits and wells up to 2^24.
constexpr u32 LINK_INSIDE_BITS = 8;
static_assert(WELL_SAMPLES < (1u << LINK_INSIDE_BITS), "a voxel's samples inside a ball in a byte");

// The well of the entry `e` of the compact table, and the samples of its voxel inside the ball.
__device__ __forceinline__ u32 link_well(u32 e) { return e >> LINK_INSIDE_BITS; }
__device__ __forceinline__ u32 link_inside(u32 e) { return e & ((1u << LINK_INSIDE_BITS) - 1); }

// A well's ball as the single precision sweep reads it through the compact table of the well
// links (the Rust `transport::device_plan::TableBallArg`), a copy per well, so that a link finds
// what it needs of its ball in one sector of 32 bytes: the ball's `G / W` in float, its node's
// slot and index, and the node's pressure as its pair of floats (`split_pressure`). In 16 bytes,
// the node's index read from its slot's word, a step on set 1000 trees at 100 um took 115.2 ms
// in place of 112.5.
struct __align__(16) TableBall {
    u32 unused[3];
    float gw;   // G / W in float
    u32 slot;   // the slot of the well's node
    u32 node;   // the well's node
    float2 p;   // the node's pressure (split_pressure)
};
static_assert(sizeof(TableBall) == 32, "the Rust TableBallArg");

// The weight of a voxel with `inside` samples inside a ball and the tissue fraction `tissue`,
// before the normalisation: `inside / WELL_SAMPLES * tissue`.
__device__ __forceinline__ double well_weight(u32 inside, float tissue) {
    return (double)inside / (double)WELL_SAMPLES * (double)tissue;
}

// The voxels' fractions as the samples of each voxel in the lumen, a byte per voxel of
// WELL_SAMPLES samples (the Rust `crate::Fractions`, whose `lumen_samples` they are): a voxel's
// tissue fraction the float `1 - samples / WELL_SAMPLES`, the host's bit for bit
// (`crate::fractions::tissue_of`).
struct LumenSamples {
    const unsigned char* samples;
};

// The tissue fraction of the voxel `v` of the voxels' fractions `tissue`: a float per voxel, or
// their samples in the lumen.
__device__ __forceinline__ float fraction(const float* tissue, u64 v) { return tissue[v]; }
__device__ __forceinline__ float fraction(LumenSamples tissue, u64 v) {
    return 1.0f - (float)tissue.samples[v] / (float)WELL_SAMPLES;
}

// The bin of the voxel (i, j, k).
__device__ __forceinline__ u64 bin_of(const Wells& wells, u32 i, u32 j, u32 k) {
    const u32 e = wells.edge;
    return i / e + (u64)wells.bins[0] * (j / e + (u64)wells.bins[1] * (k / e));
}

// The link of the ball `b` at the voxel `x` (from the box's first) of its row `at`, the voxels'
// tissue fractions `tissue`: its voxel (its linear index) into `v`, its conductance into `g` and
// its samples inside the ball into `inside`, as `for_each_link_of_row` gives them; false where
// the voxel has no link.
template <typename T>
__device__ __forceinline__ bool link_of_row_at(const Wells& wells, const Ball& b, u64 at, u32 x,
                                               T tissue, u64& v, double& g, u32& inside) {
    const u64 nx = wells.dims[0], ny = wells.dims[1];
    const u64 y = at % b.size[1], z = at / b.size[1];
    const BallRow r = wells.rows[b.rows + at];
    if (x < r.first || x >= r.end) return false;
    v = b.origin[0] + nx * (b.origin[1] + y + ny * (b.origin[2] + z)) + x;
    inside = row_inside(r, x, wells.samples + b.samples + r.samples);
    const double weight = well_weight(inside, fraction(tissue, v));
    if (!(weight > 0.0)) return false;
    g = b.conductance * weight / b.weight;
    return true;
}

// Calls `f(w, b, inside)` with the ball, its `Ball` and the voxel's samples inside it of each
// link of the voxel (i, j, k) of the tissue fraction `tissue`, the balls in their order: those
// that hold a sample of it, where its tissue fraction is above 0, and for which `keep(w)` holds
// (asked first, so the links left out cost no arithmetic). No arithmetic in double: the single
// precision sweep walks the balls with it.
template <typename K, typename F>
__device__ __forceinline__ void for_each_covering_inside(const Wells& wells, u32 i, u32 j, u32 k,
                                                         float tissue, K keep, F f) {
    if (wells.count == 0 || !(tissue > 0.0f)) return;
    const u64 bin = bin_of(wells, i, j, k);
    const u64 end = wells.bin_offsets[bin + 1];
    for (u64 at = wells.bin_offsets[bin]; at < end; at++) {
        const u32 w = wells.bin_wells[at];
        // The ball read with the test of `keep`, not after it: their loads overlap.
        const Ball b = wells.balls[w];
        if (!keep(w)) continue;
        const u32 inside = ball_inside(wells, b, i, j, k);
        if (inside != 0) f(w, b, inside);
    }
}

// Calls `f(w, b, inside, weight)` with the ball, its `Ball`, the voxel's samples inside it and
// its weight of each link of the voxel (i, j, k) of the tissue fraction `tissue`, the balls in
// their order (`for_each_covering_inside`).
template <typename K, typename F>
__device__ __forceinline__ void for_each_covering_ball(const Wells& wells, u32 i, u32 j, u32 k,
                                                       float tissue, K keep, F f) {
    for_each_covering_inside(wells, i, j, k, tissue, keep, [&](u32 w, const Ball& b, u32 inside) {
        const double weight = well_weight(inside, tissue);
        if (weight > 0.0) f(w, b, inside, weight);
    });
}

// Calls `f(w, g)` with the ball and the conductance of each link of the voxel `v`, (i, j, k), of
// the tissue fraction `tissue`, the balls in their order: those of `for_each_covering_ball`.
template <typename K, typename F>
__device__ __forceinline__ void for_each_covering(const Wells& wells, u32 i, u32 j, u32 k,
                                                  float tissue, K keep, F f) {
    for_each_covering_ball(wells, i, j, k, tissue, keep,
                           [&](u32 w, const Ball& b, u32, double weight) {
                               f(w, b.conductance * weight / b.weight);
                           });
}

// Calls `f(v, g)` with the voxel (its linear index) and the conductance of each link of the
// row `at` of the box of the ball `b` (its rows along x by y, then z), the voxels' tissue
// fractions `tissue`, in the order of the voxels: those for which `keep(v)` holds (asked first),
// of the voxels `x` of the row with `x % stride == first` (every voxel with `stride` 1).
// Calls `f(v, inside, t)` with the voxel (its linear index), its samples inside the ball `b` and
// its tissue fraction of each voxel of the row `at` of the ball's box (its rows along x by y, then
// z) with a sample inside it, the voxels' tissue fractions `tissue`, in the order of the voxels:
// those for which `keep(v)` holds (asked first), of the voxels `x` of the row with `x % stride ==
// first` (every voxel with `stride` 1). No arithmetic in double: the single precision sweep walks
// the rows with it.
template <typename T, typename K, typename F>
__device__ __forceinline__ void for_each_inside_of_row(const Wells& wells, const Ball& b, u64 at,
                                                       T tissue, K keep, F f, u32 first = 0,
                                                       u32 stride = 1) {
    const u64 nx = wells.dims[0], ny = wells.dims[1];
    const u64 y = at % b.size[1], z = at / b.size[1];
    const BallRow r = wells.rows[b.rows + at];
    const unsigned char* samples = wells.samples + b.samples + r.samples;
    const u64 base = b.origin[0] + nx * (b.origin[1] + y + ny * (b.origin[2] + z));
    for (u32 x = r.first + (first + stride - r.first % stride) % stride; x < r.end; x += stride) {
        const u64 v = base + x;
        if (!keep(v)) continue;
        f(v, row_inside(r, x, samples), fraction(tissue, v));
    }
}

template <typename T, typename K, typename F>
__device__ __forceinline__ void for_each_link_of_row(const Wells& wells, const Ball& b, u64 at,
                                                     T tissue, K keep, F f,
                                                     u32 first = 0, u32 stride = 1) {
    for_each_inside_of_row(
        wells, b, at, tissue, keep,
        [&](u64 v, u32 inside, float t) {
            const double weight = well_weight(inside, t);
            if (weight > 0.0) f(v, b.conductance * weight / b.weight);
        },
        first, stride);
}

// Calls `f(v, g)` with the voxel (its linear index) and the conductance of each link of the
// ball `w`, the voxels' tissue fractions `tissue`, in the order of the voxels.
template <typename T, typename F>
__device__ __forceinline__ void for_each_link(const Wells& wells, u32 w, T tissue, F f) {
    const Ball b = wells.balls[w];
    const u64 rows = (u64)b.size[1] * b.size[2];
    for (u64 at = 0; at < rows; at++) {
        for_each_link_of_row(wells, b, at, tissue, [](u64) { return true; }, f);
    }
}

// The segments of each row of the box of the ball `b`: its voxels between two of the grid's
// multiples of PARTITION_ALIGN along x (the Rust `wells::segment_count`), as many in each row.
__device__ __forceinline__ u32 row_segments(const Ball& b) {
    return (b.origin[0] + b.size[0] - 1) / PARTITION_ALIGN - b.origin[0] / PARTITION_ALIGN + 1;
}

static_assert(PARTITION_ALIGN <= 32 && 32 % PARTITION_ALIGN == 0,
              "a warp's lanes are whole groups of PARTITION_ALIGN");

// The sums over the links of the ball `b`, the voxels' tissue fractions `tissue`, of the `N` terms
// `term(v, g, inside, t)` of each link's voxel `v`, conductance `g` and samples inside the ball
// (written to `t[0..N]`) into `out[0..N]`, each in the shape of every ball sum (the Rust
// `wells::ball_sum`), by a whole warp into every lane, the ball walked once for all: each sum's
// operations are those of the sum alone (`ball_warp_sum`), so its bits. The warp takes 32 /
// PARTITION_ALIGN rows of the box at a time, a group of PARTITION_ALIGN lanes each, and a group
// takes its row a segment at a time (its voxels from a multiple of PARTITION_ALIGN of the grid's
// x), each lane its voxel's link's terms: the group's lanes add the segment's terms in the voxels'
// order (from -0.0) and the segment's sum, where it has a term, into the row's (from -0.0), the
// groups' additions side by side in the same instructions. Each row's sum is kept by the lane of
// its place in its block of 32 rows, a block's 32 sums combined in the tree of `tree_combine` by
// shuffles (the rows past the box's last -0.0, the identity of the addition) and the blocks' in a
// `WarpTreeStack`. Each segment with a term is handed to `segment_sum(at, s, sum)` (the box's row,
// the grid's x over PARTITION_ALIGN, the first term's sum) as it is added to its row, by every
// lane of its group: the parts, which the tests read back (`ball_parts`).
template <int N, typename T, typename F, typename S>
__device__ __forceinline__ void ball_warp_sums(const Wells& wells, const Ball& b, T tissue, F term,
                                               S segment_sum, double (&out)[N]) {
    constexpr u32 GROUP = PARTITION_ALIGN, GROUPS = 32 / PARTITION_ALIGN;
    constexpr u32 GROUP_LANES = GROUP == 32 ? 0xffffffffu : (1u << GROUP) - 1u;
    const u32 lane = threadIdx.x % 32, group = lane / GROUP, in_group = lane % GROUP;
    WarpTreeStack tree[N];
    const u64 rows = (u64)b.size[1] * b.size[2];
    // The sums of the row of this lane's place in the current block of 32 rows.
    double mine[N];
#pragma unroll
    for (int n = 0; n < N; ++n) mine[n] = -0.0;
    for (u64 first_row = 0; first_row < rows; first_row += GROUPS) {
        const u64 at = first_row + group;
        double row[N];
#pragma unroll
        for (int n = 0; n < N; ++n) row[n] = -0.0;
        // The group's segment (the grid's x over PARTITION_ALIGN), its first voxel along the
        // box's row (before the box where it is negative: no link) and the row's end.
        u32 s = 0;
        long long x0 = 0, end = 0;
        if (at < rows) {
            const BallRow r = wells.rows[b.rows + at];
            if (r.first < r.end) {
                s = (b.origin[0] + r.first) / GROUP;
                x0 = (long long)s * GROUP - b.origin[0];
                end = r.end;
            }
        }
        while (__any_sync(0xffffffffu, x0 < end)) {
            u64 v = 0;
            double g = 0.0, t[N];
#pragma unroll
            for (int n = 0; n < N; ++n) t[n] = 0.0;
            u32 inside = 0;
            bool link = false;
            if (x0 < end) {
                link = link_of_row_at(wells, b, at, (u32)(x0 + in_group), tissue, v, g, inside);
                if (link) term(v, g, inside, t);
            }
            u32 links = (__ballot_sync(0xffffffffu, link) >> (group * GROUP)) & GROUP_LANES;
            const bool terms = links != 0;
            // The most terms of a group's segment: the warp's steps.
            u32 steps = __popc(links);
            for (u32 off = GROUP; off < 32; off <<= 1) {
                steps = max(steps, __shfl_xor_sync(0xffffffffu, steps, off));
            }
            double segment[N];
#pragma unroll
            for (int n = 0; n < N; ++n) segment[n] = -0.0;
            for (u32 i = 0; i < steps; ++i) {
                const u32 k = links != 0 ? __ffs(links) - 1 : 0;
                double tk[N];
#pragma unroll
                for (int n = 0; n < N; ++n) {
                    tk[n] = __shfl_sync(0xffffffffu, t[n], group * GROUP + k);
                }
                if (links != 0) {
#pragma unroll
                    for (int n = 0; n < N; ++n) segment[n] += tk[n];
                    links &= links - 1;
                }
            }
            if (terms) {
                segment_sum(at, s, segment[0]);
#pragma unroll
                for (int n = 0; n < N; ++n) row[n] += segment[n];
            }
            x0 += GROUP;
            ++s;
        }
        // Each group's row to the lane of its place in the block.
        for (u32 j = 0; j < GROUPS; ++j) {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                const double sum = __shfl_sync(0xffffffffu, row[n], j * GROUP);
                if (lane == (first_row + j) % 32) mine[n] = sum;
            }
        }
        if ((first_row + GROUPS) % 32 == 0 || first_row + GROUPS >= rows) {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                for (u32 off = 1; off < 32; off <<= 1) {
                    const double other = __shfl_down_sync(0xffffffffu, mine[n], off);
                    if ((lane & (2 * off - 1)) == 0) mine[n] = mine[n] + other;
                }
                tree[n].push(__shfl_sync(0xffffffffu, mine[n], 0));
                mine[n] = -0.0;
            }
        }
    }
#pragma unroll
    for (int n = 0; n < N; ++n) out[n] = tree[n].sum();
}

// The sum over the links of the ball `b`, the voxels' tissue fractions `tissue`, of the term
// `term(v, g, inside)` of each link's voxel `v`, conductance `g` and samples inside the ball, in
// the shape of every ball sum, by a whole warp into every lane (`ball_warp_sums` of one term);
// each segment with a term handed to `segment_sum(at, s, sum)`.
template <typename T, typename F, typename S>
__device__ __forceinline__ double ball_warp_sum(const Wells& wells, const Ball& b, T tissue,
                                                F term, S segment_sum) {
    double out[1];
    ball_warp_sums<1>(
        wells, b, tissue,
        [&](u64 v, double g, u32 inside, double (&t)[1]) { t[0] = term(v, g, inside); },
        segment_sum, out);
    return out[0];
}

// A pressure in single precision as a pair of floats `(hi, lo)`: `hi` the double `p` rounded to
// float, `lo` the rest `p - hi` (exact in double) rounded to float. Their sum holds `p` to about
// 2^-48 of it, and the difference of two pressures from their pairs, `(hi_n - hi_v) + (lo_n -
// lo_v)` in float, has the sign of the exact difference of their sums or is 0. The host's
// `crate::wells::split_pressure`.
__device__ __forceinline__ float2 split_pressure(double p) {
    const float hi = (float)p;
    return make_float2(hi, (float)(p - (double)hi));
}

// The flow from its node into its voxel of a well's link in single precision, `g (p_n - p_v)`
// in float: the ball's `G / W` rounded to float once (`gw`), the voxel's weight `inside /
// WELL_SAMPLES * t` and the pressures' difference from their pairs (`split_pressure`), each in
// this order (compiled without fused multiply-adds). The single precision sweep walks its links
// so, and the build stores them so, with the same bits (the host's
// `crate::wells::link_flow_single`). Positive from the node into the voxel, negative from the
// voxel into the node, 0 for none.
__device__ __forceinline__ float link_flow_single(float gw, u32 inside, float t, float2 pn,
                                                  float2 pv) {
    const float weight = (float)inside * (1.0f / (float)WELL_SAMPLES) * t;
    const float g = gw * weight;
    const float dp = (pn.x - pv.x) + (pn.y - pv.y);
    return g * dp;
}
