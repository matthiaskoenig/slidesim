// The transport's plan built on the device (crates/voxel/src/transport/device_plan.rs) from the
// perfusion's pressures and conductances, which stay on the device after the solve: the order of
// the implicit sweep, its slots, and the arrays of each slot the sweep (sweep.cu) reads. The
// engine prepends `wells.cuh` (after `common.cuh`); compiled with `--fmad=false`, so every flow
// and every sum has the bits of the host's plan (crates/voxel/src/transport/{plan,order}.rs).
//
// A cell has an id: a tissue cell's its voxel's linear index, a node's the voxels' count plus its
// index. The ids ascend as the cells do (the tissue cells in the order of their voxels, then the
// nodes), so a stable sort of the cells in the order of their ids keeps their ties in the order
// of the cells.
//
// The order (the host's `SweepOrder`):
//
// - keys: the cells by pressure descending, then by cell ascending: a 64-bit key per cell that
//   sorts ascending as the pressure's total order descends, the cell's id the value, the cells in
//   the order of their ids; no key is stored, each pass reads it from the pressure of its id;
// - sort: least significant digit first, 8 passes of 8 bits, stable: per tile its digits counted
//   (integer atomics on its shared counters, a histogram), the counts scanned digit by digit and
//   tile by tile, and each tile's values written in their order to their digit's place, ranked
//   within the tile warp by warp;
// - depth: a thread per sorted cell, the blocks taking an integer ticket in the sorted order (so
//   each block's cells come after every running block's); a cell waits for the ready flag of each
//   upwind cell, whose pressure is higher (it sorts before, so its block runs), and takes one
//   more than the deepest; an upwind cell whose pressure is not above the cell's is a flow
//   against the pressures (a cycle), not waited for: the first such cell in the sorted order is
//   kept by an integer atomicMin of its position. A cell's flag is its depth plus one, one word,
//   0 until written;
// - lists: the cells by depth (a stable sort of the cells in the order of their ids by their
//   depth's digits, each read from the depths), the wavefronts' starts where the depth changes.
//
// The flows of a tissue face, a well link, an edge and a root are those of the host's plan: `g
// (p_v - p_w)` from the conductance and the pressures in double, each rounded to REAL once where
// the sweep holds it.

constexpr u32 THREADS = 256;
constexpr u32 NODE = 0x80000000u;
constexpr u32 BALL = 0x40000000u;
constexpr u32 NONE = 0xffffffffu;
constexpr unsigned FULL = 0xffffffffu;
// The venous beads' tag (`problem::VENOUS_BEAD`): an outflow, no diffusion.
constexpr unsigned char VENOUS_BEAD = 3;

static_assert(THREADS == SCAN_THREADS, "the scans' blocks are the build's");
#ifndef RADIX_ITEMS
#error "the engine defines RADIX_ITEMS, the values of a thread of a sort's tile"
#endif

// The arrays of the plan's build and its sizes: the Rust `transport::device_plan::PlanArg`,
// field for field, every field 8 bytes but the wells' (`wells.cuh`'s `Wells`, 72), last. A
// pointer is 0 where the problem has none of its array, or before it is allocated:
// `source_voxels` is 0 where the perfusion has no volume source.
struct Plan {
    u64 voxels;         // V: the voxels, and the first node's id
    u64 nodes;          // N
    u64 tissue_cells;   // the tissue cells, the first cells
    u64 cells;          // C: the cells, the slots
    u64 nx, ny, nz;     // the grid's voxels along x, y and z
    const double* p;    // per voxel: the perfusion's pressure
    const double* g0;   // per voxel: the conductance of its face towards +x
    const double* g1;   // ... +y
    const double* g2;   // ... +z
    const unsigned char* lumen;  // per voxel: its samples in the lumen (its tissue fraction)
    const unsigned char* bead;   // per voxel: its bead's tag, 0 none; 0 without beads
    const double* node_p;        // per node: its pressure
    const double* well_p;        // per well: its node's pressure
    const u32* edge_start;       // per node and one more: its edges' start, in its row's order
    const u32* edge_other;       // per edge of a node: its upwind node where the flow runs in
    const double* edge_into;     // per edge of a node: the flow into the node (out of it < 0)
    const u32* root_start;       // per node and one more: its roots' start
    const double* root_flow;     // per root of a node: the flow into the node
    const u32* node_well_start;  // per node and one more: its wells' start
    const u32* node_wells;       // the wells of each node, in their order
    u32* index;        // per voxel: 1 for a cell, then its cell, then its slot; NONE for no cell
    u32* level;        // per id: its depth plus one once known, 0 before
    u32* cycle;        // the first sorted position of a flow against the pressures, NONE for none
    u32* node_slot;    // per node: its slot
    u32* bead_links;   // per group of BEAD_GROUP voxels: the record of its bead links (beads.cuh)
    u32* word;         // per slot: a tissue cell's fraction's bits, a node's NODE | n (| BALL)
    u32* voxel;        // per slot: a tissue cell's voxel, NONE for a node
    REAL* flow;        // per axis and slot: the signed flow of its face towards +axis
    REAL* residual;    // per slot: the continuity residual
    u32* bound_cell;   // per bead link: its cell's slot
    u32* bound_of;     // per bead link: its boundary
    REAL* bound_flow;  // per bead link: the flow into the cell
    double* bound_hmean;  // per bead link: the harmonic mean of its voxels' tissue fractions
    u64* bound_key;    // per bead link: its key, 6 v + k of its cell's voxel v and direction k
    u32* link_start;   // per slot and one more: its well links' start
    u32* link_index;   // per link: the slot it flows from
    REAL* link_flow;   // per link: its flow, positive
    u32* segment_start;  // per segment of the wells' boxes' rows and one more: its links' start
    u32* out_start;    // in single precision per slot and one more: its links into the balls'
                       // nodes' start (`out_flow`), while the build lists the cells with some;
                       // 0 in double
    REAL* out_flow;    // per link of a tissue cell into a ball's node: its flow, positive
    const u64* segment_first;  // per well: its box's first segment (the Rust `Well::segments`)
    u32* into_node;    // per well: 1 where some link of it flows into its node
    double rate;       // the volume source per s and um^3 of tissue
    double volume;     // the volume of a voxel in um^3
    const u64* source_voxels;  // the voxels with the source, a bit each (all set where every
                               // voxel has it); 0 without a source
    const float2* p2;       // in single precision where `p` is 0: per voxel its pressure as a
                            // pair of floats (`split_pressure`), as the sweep's walk holds it
    const float2* well_p2;  // ... per well its node's pressure, where `well_p` is 0
    Wells wells;
};
static_assert(sizeof(Plan) == 49 * 8 + sizeof(Wells), "the Rust PlanArg");
static_assert(THREADS == 256, "a thread per digit of a radix pass");

// The global thread of a 1D launch.
__device__ __forceinline__ u64 thread_index() {
    return (u64)blockIdx.x * blockDim.x + threadIdx.x;
}

// The harmonic mean of two tissue fractions in double: the host's `harmonic_mean`.
__device__ __forceinline__ double hmean(float a, float b) {
    const double x = (double)a, y = (double)b;
    if (x > 0.0 && y > 0.0) return 2.0 * x * y / (x + y);
    return 0.0;
}

// The voxels' tissue fractions, as the samples of each in the lumen (wells.cuh).
__device__ __forceinline__ LumenSamples tissue(const Plan& a) { return LumenSamples{a.lumen}; }

// The tissue fraction of the voxel `v`.
__device__ __forceinline__ float tissue_of(const Plan& a, u64 v) { return fraction(tissue(a), v); }

// Whether the voxel `v` is a cell: some tissue and no bead.
__device__ __forceinline__ bool is_free(const Plan& a, u64 v) {
    return tissue_of(a, v) > 0.0f && (a.bead == nullptr || a.bead[v] == 0);
}

// The bead tag of the voxel `v`, 0 without beads.
__device__ __forceinline__ unsigned char bead_of(const Plan& a, u64 v) {
    return a.bead == nullptr ? 0 : a.bead[v];
}

// The voxel's (i, j, k).
__device__ __forceinline__ void ijk_of(const Plan& a, u64 v, u64 ijk[3]) {
    ijk[0] = v % a.nx;
    ijk[1] = v / a.nx % a.ny;
    ijk[2] = v / (a.nx * a.ny);
}

// The conductance of the face of the voxel `v` towards +axis.
__device__ __forceinline__ double conductance(const Plan& a, int axis, u64 v) {
    return axis == 0 ? a.g0[v] : axis == 1 ? a.g1[v] : a.g2[v];
}

// The flow through the face of the voxel `v` towards +axis, its neighbour `v + stride` in the
// grid, positive towards +axis: the perfusion's `face_flux`, 0 on a closed face.
__device__ __forceinline__ double flux(const Plan& a, int axis, u64 v, u64 stride) {
    const double g = conductance(a, axis, v);
    return g != 0.0 ? g * (a.p[v] - a.p[v + stride]) : 0.0;
}

// Whether the plan is of single precision: its well links' flows are then the single precision
// sweep's (`wells.cuh`'s `link_flow_single`), which walks them in float.
constexpr bool PLAN_SINGLE = sizeof(REAL) == 4;

// The flow of the link of the well `w` (its ball `b`) into the voxel `v` of the tissue fraction
// `t` (above 0) with `inside` samples inside the ball, from the node: in double `g (p_n - p_v)`
// in double, `g` the ball's `G w / W` of the voxel's weight `w` (the host's plan's); in single the
// single precision sweep's flow in float (`link_flow_single`), the ball's `G / W` and the
// pressures split into pairs of floats here as the sweep's walk holds them.
__device__ __forceinline__ double link_q(const Plan& a, u32 w, const Ball& b, u32 inside, float t,
                                         u64 v) {
    if (PLAN_SINGLE) {
        const float gw = (float)(b.conductance / b.weight);
        const float2 pn = a.well_p != nullptr ? split_pressure(a.well_p[w]) : a.well_p2[w];
        const float2 pv = a.p != nullptr ? split_pressure(a.p[v]) : a.p2[v];
        return (double)link_flow_single(gw, inside, t, pn, pv);
    }
    const double g = b.conductance * well_weight(inside, t) / b.weight;
    return g * (a.well_p[w] - a.p[v]);
}

// Calls `f(w, q)` with the well and the flow from its node into the voxel `v`, (ijk), of each
// link of the voxel ([`link_q`]), in the order of the wells.
template <typename F>
__device__ __forceinline__ void for_each_covering_link(const Plan& a, u64 v, const u64 ijk[3],
                                                       F f) {
    const float t = tissue_of(a, v);
    const auto every = [](u32) { return true; };
    for_each_covering_inside(a.wells, (u32)ijk[0], (u32)ijk[1], (u32)ijk[2], t, every,
                             [&](u32 w, const Ball& b, u32 inside) {
                                 f(w, link_q(a, w, b, inside, t, v));
                             });
}

// Calls `f(v, q)` with the voxel and the flow from the node into it of each link of the row `at`
// of the box of the well `w`'s ball `b` ([`link_q`]), in the order of the voxels.
template <typename F>
__device__ __forceinline__ void for_each_row_link(const Plan& a, u32 w, const Ball& b, u64 at,
                                                  F f) {
    for_each_inside_of_row(a.wells, b, at, tissue(a), [](u64) { return true; },
                           [&](u64 v, u32 inside, float t) {
                               if (t > 0.0f) f(v, link_q(a, w, b, inside, t, v));
                           });
}

// The pressure of the cell `id`.
__device__ __forceinline__ double pressure_of(const Plan& a, u64 id) {
    return id < a.voxels ? a.p[id] : a.node_p[id - a.voxels];
}

// The neighbour of the voxel (ijk) of linear index `v` across the face `k` of its row (towards
// -z, -y, -x, +x, +y, +z): whether there is one in the grid, and its index, axis and stride.
__device__ __forceinline__ bool neighbour(const Plan& a, u64 v, const u64 ijk[3], int k, u64& w,
                                          int& axis, u64& stride) {
    const bool below = k < 3;
    axis = below ? 2 - k : k - 3;
    const u64 n[3] = {a.nx, a.ny, a.nz};
    stride = axis == 0 ? 1 : axis == 1 ? a.nx : a.nx * a.ny;
    if (below) {
        if (ijk[axis] == 0) return false;
        w = v - stride;
    } else {
        if (ijk[axis] + 1 >= n[axis]) return false;
        w = v + stride;
    }
    return true;
}

// Calls `f(u, p_u)` with each cell upwind of the cell `id` (a flow into it above 0) and its
// pressure that is not a link of a ball's wells, in the order of its row (the host's `depths`):
// a tissue cell's tissue faces towards -z, -y, -x, +x, +y, +z, then its well links in the order
// of the wells; a node's edges.
template <typename F>
__device__ __forceinline__ void for_each_own_upwind(const Plan& a, u64 id, F f) {
    if (id < a.voxels) {
        const u64 v = id;
        u64 ijk[3];
        ijk_of(a, v, ijk);
#pragma unroll 1
        for (int k = 0; k < 6; ++k) {
            u64 w, stride;
            int axis;
            if (!neighbour(a, v, ijk, k, w, axis, stride)) continue;
            if (!is_free(a, w)) continue;
            const bool below = k < 3;
            const double q = flux(a, axis, below ? w : v, stride);
            if (below ? q > 0.0 : q < 0.0) f(w, a.p[w]);
        }
        for_each_covering_link(a, v, ijk, [&](u32 w, double q) {
            if (q > 0.0) {
                const u64 n = a.wells.balls[w].node;
                f(a.voxels + n, a.node_p[n]);
            }
        });
        return;
    }
    const u64 n = id - a.voxels;
    for (u32 e = a.edge_start[n]; e < a.edge_start[n + 1]; ++e) {
        if (a.edge_into[e] > 0.0) {
            const u64 o = a.edge_other[e];
            f(a.voxels + o, a.node_p[o]);
        }
    }
}

// Calls `f(v, p_v)` with each voxel upwind of the node of the well `w` through a link of the
// box row `at` of its ball (a flow from the voxel into the node), in the order of its voxels.
template <typename F>
__device__ __forceinline__ void for_each_upwind_link(const Plan& a, u32 w, const Ball& b, u64 at,
                                                     F f) {
    for_each_row_link(a, w, b, at, [&](u64 v, double q) {
        if (q < 0.0) f(v, a.p[v]);
    });
}

// The box rows of the ball `b`.
__device__ __forceinline__ u64 rows_of(const Ball& b) { return (u64)b.size[1] * b.size[2]; }

// Whether the cell `id` is a node with wells: a ball's node.
__device__ __forceinline__ bool is_ball(const Plan& a, u64 id) {
    if (id < a.voxels || a.node_well_start == nullptr) return false;
    const u64 n = id - a.voxels;
    return a.node_well_start[n] < a.node_well_start[n + 1];
}

// Calls `f(u, p_u)` with each cell upwind of the cell `id` and its pressure, in the order of its
// row (the host's `depths`): its own ([`for_each_own_upwind`]), then a node's wells' links, each
// well's in the order of its voxels. One thread: the first cycle's report.
template <typename F>
__device__ __forceinline__ void for_each_upwind(const Plan& a, u64 id, F f) {
    for_each_own_upwind(a, id, f);
    if (!is_ball(a, id)) return;
    const u64 n = id - a.voxels;
    for (u32 i = a.node_well_start[n]; i < a.node_well_start[n + 1]; ++i) {
        const u32 w = a.node_wells[i];
        const Ball b = a.wells.balls[w];
        for (u64 at = 0; at < rows_of(b); ++at) for_each_upwind_link(a, w, b, at, f);
    }
}

// --- Scans of 32-bit counts: `scan.cuh`, which the engine prepends. ---

// `data[0..n]` plus `base[0]`.
extern "C" __global__ void __launch_bounds__(THREADS)
    add_base(u32* data, u64 n, const u32* base) {
    const u64 i = thread_index();
    if (i < n) data[i] += base[0];
}

// --- The radix sort: 32-bit values (the cells' ids) by 64-bit keys read from the ids, tiles of
// THREADS * RADIX_ITEMS. ---

// The key of the pressure `p` that sorts ascending as `p` descends in its total order (the
// host's `f64::total_cmp`).
__device__ __forceinline__ u64 descending_key(double p) {
    const u64 bits = (u64)__double_as_longlong(p);
    const u64 ascending = (bits >> 63) ? ~bits : bits | 0x8000000000000000ull;
    return ~ascending;
}

// The sorts: by the cells' pressures, descending, by their depths, or by the Morton key of
// their voxels, the nodes after the voxels (the Rust `SortBy`).
constexpr u32 BY_PRESSURE = 0, BY_DEPTH = 1, BY_MORTON = 2;

// The low 21 bits of `x`, each moved to three times its place.
__device__ __forceinline__ u64 spread3(u64 x) {
    x &= 0x1fffffull;
    x = (x | x << 32) & 0x1f00000000ffffull;
    x = (x | x << 16) & 0x1f0000ff0000ffull;
    x = (x | x << 8) & 0x100f00f00f00f00full;
    x = (x | x << 4) & 0x10c30c30c30c30c3ull;
    x = (x | x << 2) & 0x1249249249249249ull;
    return x;
}

// The Morton key of the voxel `(i, j, k)`, the host's `transport::order::morton`: bit `b` of `i`
// at `3 b`, of `j` at `3 b + 1`, of `k` at `3 b + 2`.
__device__ __forceinline__ u64 morton(u64 i, u64 j, u64 k) {
    return spread3(i) | spread3(j) << 1 | spread3(k) << 2;
}

// The key of the cell `id` of the sort `kind`: its pressure descending (BY_PRESSURE), its depth
// (BY_DEPTH, the depths known), or the Morton key of its voxel (BY_MORTON), every node's
// 2^(3 bits) for the `bits` bits of the greatest index along an axis, above every voxel's (the
// Rust `morton_passes` sorts by the bytes of 3 bits + 1 bits).
__device__ __forceinline__ u64 key_of(const Plan& a, u32 kind, u64 id) {
    if (kind == BY_MORTON) {
        if (id >= a.voxels) {
            const u64 most = max(max(a.nx, a.ny), a.nz) - 1;
            const u32 bits = most == 0 ? 0 : 64 - __clzll((long long)most);
            return 1ull << (3 * bits);
        }
        return morton(id % a.nx, (id / a.nx) % a.ny, id / (a.nx * a.ny));
    }
    return kind == BY_PRESSURE ? descending_key(pressure_of(a, id)) : (u64)(a.level[id] - 1);
}

// The digit of the key `key` at `shift`.
__device__ __forceinline__ u32 digit_of(u64 key, u32 shift) { return (u32)(key >> shift) & 0xff; }

// The counts of each digit at `shift` of the keys of each tile's values, digit by digit:
// `counts[d * tiles + tile]`.
extern "C" __global__ void __launch_bounds__(THREADS)
    radix_counts(const Plan a, u32 kind, const u32* values, u64 n, u32 shift, u32 tiles,
                 u32* counts) {
    __shared__ u32 histogram[256];
    histogram[threadIdx.x] = 0;
    __syncthreads();
    const u64 first = (u64)blockIdx.x * THREADS * RADIX_ITEMS;
    for (int i = 0; i < RADIX_ITEMS; ++i) {
        const u64 at = first + (u64)i * THREADS + threadIdx.x;
        if (at < n) atomicAdd(&histogram[digit_of(key_of(a, kind, values[at]), shift)], 1u);
    }
    __syncthreads();
    counts[(u64)threadIdx.x * tiles + blockIdx.x] = histogram[threadIdx.x];
}

// The values of each tile written to their places `offsets[d * tiles + tile]` (the counts
// scanned) by the digit at `shift` of their keys, each digit's in the order of the tile: the
// value `i * THREADS + t` of a tile after every one before it.
extern "C" __global__ void __launch_bounds__(THREADS)
    radix_scatter(const Plan a, u32 kind, const u32* values, u64 n, u32 shift, u32 tiles,
                  const u32* offsets, u32* values_out) {
    constexpr u32 WARPS = THREADS / 32;
    __shared__ u32 base[256];
    __shared__ u32 warp_counts[WARPS][256];
    const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    base[threadIdx.x] = offsets[(u64)threadIdx.x * tiles + blockIdx.x];
    for (u32 w = 0; w < WARPS; ++w) warp_counts[w][threadIdx.x] = 0;
    __syncthreads();
    const u64 first = (u64)blockIdx.x * THREADS * RADIX_ITEMS;
    for (int i = 0; i < RADIX_ITEMS; ++i) {
        const u64 at = first + (u64)i * THREADS + threadIdx.x;
        const bool valid = at < n;
        const u32 value = valid ? values[at] : 0;
        const u32 d = valid ? digit_of(key_of(a, kind, value), shift) : 0;
        // A lane past the end matches no other.
        const u32 peers = __match_any_sync(FULL, valid ? d : 256 + lane);
        const u32 rank = __popc(peers & ((1u << lane) - 1));
        if (valid && rank == 0) warp_counts[warp][d] = __popc(peers);
        __syncthreads();
        if (valid) {
            u32 place = base[d] + rank;
            for (u32 w = 0; w < warp; ++w) place += warp_counts[w][d];
            values_out[place] = value;
        }
        __syncthreads();
        u32 all = 0;
        for (u32 w = 0; w < WARPS; ++w) {
            all += warp_counts[w][threadIdx.x];
            warp_counts[w][threadIdx.x] = 0;
        }
        base[threadIdx.x] += all;
        __syncthreads();
    }
}

// --- The order. ---

// 1 in `index` for each voxel that is a cell, 0 for the others and the one past the last.
extern "C" __global__ void __launch_bounds__(THREADS) cell_flags(const Plan a) {
    const u64 v = thread_index();
    if (v < a.voxels) a.index[v] = is_free(a, v) ? 1u : 0u;
    if (v == a.voxels) a.index[v] = 0;
}

// Each cell's id at the cell's index (`index` scanned): a thread per voxel, then per node.
extern "C" __global__ void __launch_bounds__(THREADS) cell_ids(const Plan a, u32* values) {
    const u64 t = thread_index();
    if (t < a.voxels) {
        if (!is_free(a, t)) return;
        values[a.index[t]] = (u32)t;
    } else if (t < a.voxels + a.nodes) {
        values[a.tissue_cells + (t - a.voxels)] = (u32)t;
    }
}

// The flag of the cell `id`, read past the caches.
__device__ __forceinline__ u32 level_of(const Plan& a, u64 id) {
    return *(volatile const u32*)&a.level[id];
}

// The greatest of the warp's values `x`.
__device__ __forceinline__ u32 warp_max(u32 x) {
    for (u32 off = 16; off > 0; off >>= 1) x = max(x, __shfl_xor_sync(FULL, x, off));
    return x;
}

// The depth of each cell, a thread per cell in the sorted order `sorted[0..n]`, the blocks by
// ticket: one more than its deepest upwind cell's, 0 without one, written as its flag (the depth
// plus one) once its upwind cells' are. A ball's node takes its warp for the voxels of its wells'
// links whose flow runs into it (from `ball_start` by segment of its box's rows and `ball_voxels`
// by `row_voxels`, per well in the order of its box's rows), 32 at a time. No lane ever waits: each
// round every lane tries its own upwind cells and the warp its balls' next voxels, a lane or voxels
// whose upwind cell is not done trying again in the next round, so a cell that waits on a cell of
// its own warp never stalls the warp's shuffles. The depth is a maximum and the cycle an OR over
// the upwind cells, the same in any order.
extern "C" __global__ void __launch_bounds__(THREADS)
    depths(const Plan a, const u32* sorted, u64 n, u32* ticket, const u32* ball_start,
           const u32* ball_voxels) {
    __shared__ u64 first;
    if (threadIdx.x == 0) first = (u64)atomicAdd(ticket, 1u) * THREADS;
    __syncthreads();
    const u32 lane = threadIdx.x % 32;
    const u64 i = first + threadIdx.x;
    const bool valid = i < n;
    const u64 id = valid ? sorted[i] : 0;
    const double pc = valid ? pressure_of(a, id) : 0.0;
    const bool ball = valid && is_ball(a, id);
    u32 deepest = 0;
    bool against = false, own = !valid, written = !valid;
    // A ball's progress through its wells' upwind voxels: the well (in `node_wells`) and the
    // next of its voxels.
    u32 well = 0, wells_end = 0;
    u64 next = 0;
    if (ball) {
        well = a.node_well_start[id - a.voxels];
        wells_end = a.node_well_start[id - a.voxels + 1];
    }
    while (true) {
        bool progress = false;
        if (!own) {
            bool ready = true, up = false;
            u32 d = 0;
            for_each_own_upwind(a, id, [&](u64 u, double pu) {
                if (pu > pc) {
                    const u32 l = level_of(a, u);
                    if (l == 0) ready = false;
                    d = l > d ? l : d;
                } else {
                    up = true;
                }
            });
            if (ready) {
                own = progress = true;
                deepest = d > deepest ? d : deepest;
                against |= up;
            }
        }
        // The balls of the warp, one after the other, each as far as its upwind cells are done.
        u32 pending = __ballot_sync(FULL, well < wells_end);
        while (pending) {
            const int owner = __ffs(pending) - 1;
            pending &= pending - 1;
            const double bpc = __shfl_sync(FULL, pc, owner);
            u32 w = __shfl_sync(FULL, well, owner);
            const u32 end = __shfl_sync(FULL, wells_end, owner);
            u64 at = __shfl_sync(FULL, next, owner);
            u32 got = 0;
            bool up = false;
            while (w < end) {
                const Ball b = a.wells.balls[a.node_wells[w]];
                const u64 first = a.segment_first[a.node_wells[w]];
                const u64 start = ball_start[first];
                const u64 last = ball_start[first + rows_of(b) * row_segments(b)];
                const u64 e = start + at + lane;
                bool ready = true, cycle = false;
                u32 d = 0;
                if (e < last) {
                    const u64 u = ball_voxels[e];
                    if (a.p[u] > bpc) {
                        d = level_of(a, u);
                        ready = d != 0;
                    } else {
                        cycle = true;
                    }
                }
                if (__any_sync(FULL, !ready)) break;
                got = max(got, warp_max(d));
                up |= __any_sync(FULL, cycle);
                at += 32;
                if (start + at >= last) {
                    at = 0;
                    ++w;
                }
                progress = true;
            }
            if (lane == (u32)owner) {
                deepest = got > deepest ? got : deepest;
                against |= up;
                well = w;
                next = at;
            }
        }
        if (!written && own && well >= wells_end) {
            if (against) atomicMin(a.cycle, (u32)i);
            *(volatile u32*)&a.level[id] = deepest + 1;
            written = progress = true;
        }
        if (__all_sync(FULL, written)) break;
        if (!__any_sync(FULL, progress)) __nanosleep(64);
    }
}

// The cell at the sorted position `position` and its first upwind cell whose pressure is not
// above its own, as ids into `out[0]` and `out[1]`: one thread.
extern "C" __global__ void cycle_of(const Plan a, const u32* sorted, u32 position, u64* out) {
    if (thread_index() != 0) return;
    const u64 id = sorted[position];
    const double pc = pressure_of(a, id);
    u64 up = NONE;
    for_each_upwind(a, id, [&](u64 u, double pu) {
        if (!(pu > pc) && up == NONE) up = u;
    });
    out[0] = id;
    out[1] = up;
}

// The greatest flag of the ids `0..n` per block of a fixed shape (EXTREMUM_BLOCKS blocks of
// THREADS threads, each thread over the ids its index apart by the threads of all): to
// `partial[block]`.
extern "C" __global__ void __launch_bounds__(THREADS)
    level_max(const u32* level, u64 n, u32* partial) {
    __shared__ u32 most[THREADS];
    u32 m = 0;
    for (u64 i = thread_index(); i < n; i += (u64)gridDim.x * THREADS) m = max(m, level[i]);
    most[threadIdx.x] = m;
    __syncthreads();
    for (u32 s = THREADS / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) most[threadIdx.x] = max(most[threadIdx.x], most[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = most[0];
}

// NONE in `index` for each voxel that is no cell: `index` becomes the slot of each voxel.
extern "C" __global__ void __launch_bounds__(THREADS) no_slots(const Plan a) {
    const u64 v = thread_index();
    if (v < a.voxels && !is_free(a, v)) a.index[v] = NONE;
}

// The slot of each cell of `sorted[0..n]` (the cells by wavefront): a voxel's into `index`, a
// node's into `node_slot`; and the start of each wavefront `starts[d]`, its first slot, from the
// cells' depths.
extern "C" __global__ void __launch_bounds__(THREADS)
    slots_of(const Plan a, const u32* sorted, u64 n, u32* starts) {
    const u64 s = thread_index();
    if (s >= n) return;
    const u64 id = sorted[s];
    if (id < a.voxels) {
        a.index[id] = (u32)s;
    } else {
        a.node_slot[id - a.voxels] = (u32)s;
    }
    const u32 depth = a.level[id] - 1;
    if (s == 0 || depth != a.level[sorted[s - 1]] - 1) starts[depth] = (u32)s;
}

// --- The arrays of the slots. ---

// Whether the voxel `w` beside the cell `v` is a bead's voxel, joined to it by a bead link.
__device__ __forceinline__ bool bead_beside(const Plan& a, u64 w) {
    return !is_free(a, w) && bead_of(a, w) != 0;
}

// The record of each group of BEAD_GROUP voxels of the bead links (beads.cuh) but its first
// bead link, a thread per group: per voxel the directions of its bead links (the voxel a cell,
// its neighbour a bead's voxel), and the group's bead links into `counts` (scanned after, the
// one past the last group 0).
extern "C" __global__ void __launch_bounds__(THREADS) bead_masks(const Plan a, u32* counts) {
    const u64 g = thread_index();
    const u64 groups = (a.voxels + BEAD_GROUP - 1) / BEAD_GROUP;
    if (g > groups) return;
    if (g == groups) {
        counts[g] = 0;
        return;
    }
    u32 words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    u32 count = 0;
    for (u32 r = 0; r < BEAD_GROUP; ++r) {
        const u64 v = g * BEAD_GROUP + r;
        if (v >= a.voxels || !is_free(a, v)) continue;
        u64 ijk[3];
        ijk_of(a, v, ijk);
        u32 mask = 0;
        for (int k = 0; k < 6; ++k) {
            u64 w, stride;
            int axis;
            if (neighbour(a, v, ijk, k, w, axis, stride) && bead_beside(a, w)) mask |= 1u << k;
        }
        words[1 + r / 4] |= mask << (8 * (r % 4));
        count += __popc(mask);
    }
    u32* record = a.bead_links + 8 * g;
    for (int i = 1; i < 8; ++i) record[i] = words[i];
    counts[g] = count;
}

// The first bead link of each group, `counts` scanned, into its record: a thread per group.
extern "C" __global__ void __launch_bounds__(THREADS)
    bead_firsts(const Plan a, const u32* counts, u64 groups) {
    const u64 g = thread_index();
    if (g < groups) a.bead_links[8 * g] = counts[g];
}

// Per voxel that is a cell: the flows of its tissue faces towards +x, +y, +z at its slot (the
// faces to a cell; 0 at the others), and its bead links in the order of their directions: their
// cell's slot, boundary, flow into the cell, the harmonic mean of the tissue fractions (0 for a
// venous bead) and the key the totals sum them in, `6 v + k` of the cell's voxel `v` and the
// direction `k` from it to the bead in the order of a row (-z, -y, -x, +x, +y, +z). The host's
// `tissue_faces`, `Slots::faces` and `bead_link_key`.
extern "C" __global__ void __launch_bounds__(THREADS) tissue_flows(const Plan a) {
    const u64 v = thread_index();
    if (v >= a.voxels || !is_free(a, v)) return;
    u64 ijk[3];
    ijk_of(a, v, ijk);
    const u64 n[3] = {a.nx, a.ny, a.nz};
    const u64 strides[3] = {1, a.nx, a.nx * a.ny};
    const u32 s = a.index[v];
    for (int d = 0; d < 3; ++d) {
        if (ijk[d] + 1 >= n[d] || !is_free(a, v + strides[d])) continue;
        const double q = flux(a, d, v, strides[d]);
        a.flow[(u64)d * a.cells + s] = (REAL)(q == 0.0 ? 0.0 : q);
    }
    if (a.bead_links == nullptr) return;
    u32 f;
    const u32 mask = bead_links_of(a.bead_links, v, f);
    for (int k = 0; k < 6; ++k) {
        if (!(mask >> k & 1u)) continue;
        u64 w, stride;
        int axis;
        neighbour(a, v, ijk, k, w, axis, stride);
        // The face's flow is the lower voxel's, towards the upper.
        const bool below = k < 3;
        const u64 lower = below ? w : v;
        const double q = flux(a, axis, lower, stride);
        const unsigned char tag = a.bead[w];
        a.bound_cell[f] = s;
        a.bound_of[f] = tag - 1;
        a.bound_flow[f] = (REAL)(below ? q : -q);
        a.bound_hmean[f] =
            tag == VENOUS_BEAD ? 0.0 : hmean(tissue_of(a, lower), tissue_of(a, lower + stride));
        a.bound_key[f] = 6 * v + k;
        ++f;
    }
}

// The flow `q` of a well link as the host's plan holds it: 0 for a flow of 0 or none.
__device__ __forceinline__ double link_flow_of(double q) {
    return q > 0.0 || q < 0.0 ? q : 0.0;
}

// Per tissue cell (a thread per voxel): its word (with SLOT_BEADS where it has bead links,
// common.cuh), its voxel and its continuity residual from the flows as the slots hold them (in
// REAL), summed in the order of its row: its tissue faces, its well links, its bead links, less
// its volume source in REAL where the perfusion has one (the host's `net_outflows_of`;
// `volume_source`, common.cuh, as the sweep finds it).
extern "C" __global__ void __launch_bounds__(THREADS) tissue_rows(const Plan a) {
    const u64 v = thread_index();
    if (v >= a.voxels || !is_free(a, v)) return;
    const u64 s = a.index[v], C = a.cells;
    u64 ijk[3];
    ijk_of(a, v, ijk);
    a.voxel[s] = (u32)v;
    double inflow = 0.0;
    for (int k = 0; k < 6; ++k) {
        u64 w, stride;
        int axis;
        if (!neighbour(a, v, ijk, k, w, axis, stride) || !is_free(a, w)) continue;
        // The face's flow is kept at its lower cell, from it to the upper one.
        inflow += k < 3 ? (double)a.flow[(u64)axis * C + a.index[w]]
                        : -(double)a.flow[(u64)axis * C + s];
    }
    for_each_covering_link(a, v, ijk,
                           [&](u32, double q) { inflow += (double)(REAL)link_flow_of(q); });
    u32 beads = 0;
    if (a.bead_links != nullptr) {
        u32 first;
        beads = bead_links_of(a.bead_links, v, first);
        for (int k = 0; k < 6; ++k) {
            if (beads >> k & 1u) inflow += (double)a.bound_flow[bead_link_at(beads, first, k)];
        }
    }
    a.word[s] = __float_as_uint(tissue_of(a, v)) | (beads != 0 ? SLOT_BEADS : 0u);
    if (a.source_voxels == nullptr) {
        a.residual[s] = (REAL)(-inflow);
        return;
    }
    const REAL source = volume_source(a.source_voxels, a.rate, a.volume, v, tissue_of(a, v));
    a.residual[s] = (REAL)(-inflow - (double)source);
}

// --- The well links: per slot the links into its tissue cell, then per row of the balls' boxes
// the links into the ball's node. ---

// The links of each tissue cell whose flow runs from the node into it, at its slot in
// `link_start`, and where `out_start` is given (single precision) those whose flow runs from it
// into the node, at its slot there (each scanned after).
extern "C" __global__ void __launch_bounds__(THREADS) link_counts(const Plan a) {
    const u64 v = thread_index();
    if (v >= a.voxels || !is_free(a, v)) return;
    u64 ijk[3];
    ijk_of(a, v, ijk);
    u32 count = 0, out = 0;
    for_each_covering_link(a, v, ijk, [&](u32, double q) {
        if (q > 0.0) ++count;
        if (q < 0.0) ++out;
    });
    const u32 s = a.index[v];
    a.link_start[s] = count;
    if (a.out_start != nullptr) a.out_start[s] = out;
}

// The links of each tissue cell whose flow runs from the node into it, in the order of the
// wells: the node's slot and the flow; and where `out_start` is given the flow of each link from
// it into the node, in the order of the wells, as `row_fill` stores the link in the ball's row.
extern "C" __global__ void __launch_bounds__(THREADS) link_fill(const Plan a) {
    const u64 v = thread_index();
    if (v >= a.voxels || !is_free(a, v)) return;
    u64 ijk[3];
    ijk_of(a, v, ijk);
    const u32 s = a.index[v];
    u32 at = a.link_start[s];
    u32 out = a.out_start != nullptr ? a.out_start[s] : 0;
    for_each_covering_link(a, v, ijk, [&](u32 w, double q) {
        if (q > 0.0) {
            a.link_index[at] = a.node_slot[a.wells.balls[w].node];
            a.link_flow[at] = (REAL)q;
            ++at;
        } else if (q < 0.0 && a.out_start != nullptr) {
            a.out_flow[out] = (REAL)(-q);
            ++out;
        }
    });
}

// The links of each tissue cell into `start` at its slot, as 64-bit counts: the wells whose balls
// hold a sample of its voxel (`for_each_covering_ball`, the host's `Wells::for_each_covering`),
// scanned after into the starts of the sweep's compact table of the well links (`table_fill`).
extern "C" __global__ void __launch_bounds__(THREADS) table_counts(const Plan a, u64* start) {
    const u64 v = thread_index();
    if (v >= a.voxels || !is_free(a, v)) return;
    u64 ijk[3];
    ijk_of(a, v, ijk);
    u64 count = 0;
    const auto every = [](u32) { return true; };
    for_each_covering_ball(a.wells, (u32)ijk[0], (u32)ijk[1], (u32)ijk[2], tissue_of(a, v), every,
                           [&](u32, const Ball&, u32, double) { ++count; });
    start[a.index[v]] = count;
}

// The links of each tissue cell from its slot's start on, in the order of the wells: each its
// well above LINK_INSIDE_BITS and the voxel's samples inside the ball below (wells.cuh).
extern "C" __global__ void __launch_bounds__(THREADS)
    table_fill(const Plan a, const u64* start, u32* entry) {
    const u64 v = thread_index();
    if (v >= a.voxels || !is_free(a, v)) return;
    u64 ijk[3];
    ijk_of(a, v, ijk);
    u64 e = start[a.index[v]];
    const auto every = [](u32) { return true; };
    for_each_covering_ball(a.wells, (u32)ijk[0], (u32)ijk[1], (u32)ijk[2], tissue_of(a, v), every,
                           [&](u32 w, const Ball&, u32 inside, double) {
                               entry[e++] = w << LINK_INSIDE_BITS | inside;
                           });
}

// Per slot of `start` (its links out of its tissue cell into the balls' nodes, scanned, `cells`
// slots and the end) 1 where it has some, else 0, and 0 past the last: what the list of the cells
// with links out is scanned from (`out_list`).
extern "C" __global__ void __launch_bounds__(THREADS)
    out_flags(const u32* start, u32* flags, u64 cells) {
    const u64 s = thread_index();
    if (s < cells) flags[s] = start[s + 1] > start[s] ? 1u : 0u;
    if (s == cells) flags[s] = 0;
}

// The tissue cells with links out into the balls' nodes in the order of their slots, from the
// starts `start` of every slot's (`cells` slots and the end) and the scanned flags `at`
// (`out_flags`): each one's slot into `list` and its links' start into `list_start` at its place
// `at[s]`, and the end of the last after them.
extern "C" __global__ void __launch_bounds__(THREADS)
    out_list(const u32* start, const u32* at, u32* list, u32* list_start, u64 cells) {
    const u64 s = thread_index();
    if (s < cells && start[s + 1] > start[s]) {
        list[at[s]] = (u32)s;
        list_start[at[s]] = start[s];
    }
    if (s == cells) list_start[at[s]] = start[s];
}

// The segment of the voxel `v` of a row of the box of the ball `b` among its row's
// (`row_segments`, from 0).
__device__ __forceinline__ u32 segment_in_row(const Plan& a, const Ball& b, u64 v) {
    return (u32)((v % a.nx) / PARTITION_ALIGN - b.origin[0] / PARTITION_ALIGN);
}

// The links of each segment of the rows of the well `blockIdx.x`'s box whose flow runs from the
// voxel into the node, into `counts` at the segment (`segment_first`, each row's `row_segments`
// after the row before's; scanned after), and whether there is any into `into_node` where it is
// given.
extern "C" __global__ void __launch_bounds__(THREADS) row_counts(const Plan a, u32* counts) {
    const u32 w = blockIdx.x;
    const Ball b = a.wells.balls[w];
    const u64 rows = (u64)b.size[1] * b.size[2];
    const u32 segments = row_segments(b);
    bool any = false;
    for (u64 at = threadIdx.x; at < rows; at += THREADS) {
        u32* count = counts + a.segment_first[w] + at * segments;
        for (u32 s = 0; s < segments; ++s) count[s] = 0;
        for_each_row_link(a, w, b, at, [&](u64 v, double q) {
            if (q < 0.0) {
                ++count[segment_in_row(a, b, v)];
                any = true;
            }
        });
    }
    any = __syncthreads_or(any);
    // Before the slots (the depths' lists) there are no flags yet.
    if (threadIdx.x == 0 && a.into_node != nullptr) a.into_node[w] = any ? 1u : 0u;
}

// The voxels of the links of each row of the well `blockIdx.x`'s box whose flow runs from the
// voxel into the node, in the order of the voxels, from `start` at the row's first segment
// (`row_counts` scanned): what the depths of the balls' nodes read before the slots are known.
extern "C" __global__ void __launch_bounds__(THREADS)
    row_voxels(const Plan a, const u32* start, u32* voxels) {
    const u32 w = blockIdx.x;
    const Ball b = a.wells.balls[w];
    const u64 rows = (u64)b.size[1] * b.size[2];
    const u32 segments = row_segments(b);
    for (u64 at = threadIdx.x; at < rows; at += THREADS) {
        u32 e = start[a.segment_first[w] + at * segments];
        for_each_row_link(a, w, b, at, [&](u64 v, double q) {
            if (q < 0.0) voxels[e++] = (u32)v;
        });
    }
}

// The links of each row of the well `blockIdx.x`'s box whose flow runs from the voxel into the
// node, in the order of the voxels from the row's first segment's start on (a segment's after
// the one before's): the voxel's slot and the flow.
extern "C" __global__ void __launch_bounds__(THREADS) row_fill(const Plan a) {
    const u32 w = blockIdx.x;
    const Ball b = a.wells.balls[w];
    const u64 rows = (u64)b.size[1] * b.size[2];
    const u32 segments = row_segments(b);
    for (u64 at = threadIdx.x; at < rows; at += THREADS) {
        u32 e = a.segment_start[a.segment_first[w] + at * segments];
        for_each_row_link(a, w, b, at, [&](u64 v, double q) {
            if (q < 0.0) {
                a.link_index[e] = a.index[v];
                a.link_flow[e] = (REAL)(-q);
                ++e;
            }
        });
    }
}

// Per node, a warp per node: its word (with BALL where a link of one of its wells flows into
// it), no voxel, and its continuity residual from the flows as the slots hold them (in
// REAL), summed in the order of its row: its edges, each of its wells' links in the shape of
// every ball sum (`ball_warp_sum`), its roots. Where `in_flow` is given (single precision) also
// the sum of its in-flows alone, alike, rounded to float once: the single precision sweep's
// `q_in` of the node, which then sums no flow of its own (sweep.cu's `node_fixed`).
extern "C" __global__ void __launch_bounds__(THREADS) node_rows(const Plan a, float* in_flow) {
    const u64 n = thread_index() / 32;
    const u32 lane = threadIdx.x % 32;
    // The warp's lanes are all of one node, or all past the last.
    if (n >= a.nodes) return;
    const u64 s = a.node_slot[n];
    bool ball = false;
    double inflow = 0.0, into = 0.0;
    for (u32 e = a.edge_start[n]; e < a.edge_start[n + 1]; ++e) {
        const double q = (double)(REAL)a.edge_into[e];
        inflow += q;
        if (q > 0.0) into += q;
    }
    if (a.node_well_start != nullptr) {
        for (u32 i = a.node_well_start[n]; i < a.node_well_start[n + 1]; ++i) {
            const u32 w = a.node_wells[i];
            ball |= a.into_node[w] != 0;
            const Ball b = a.wells.balls[w];
            // A link's term in the node's row: the flow into the node; with the in-flows' sum
            // (single) that flow where it is positive too, the ball walked once for both.
            const auto term = [&](u64 v, double, u32 inside) {
                const double q = link_q(a, w, b, inside, tissue_of(a, v), v);
                return -(double)(REAL)link_flow_of(q);
            };
            const auto none = [](u64, u32, double) {};
            if (in_flow != nullptr) {
                double sums[2];
                ball_warp_sums<2>(
                    a.wells, b, tissue(a),
                    [&](u64 v, double g, u32 inside, double (&t)[2]) {
                        t[0] = term(v, g, inside);
                        t[1] = t[0] > 0.0 ? t[0] : 0.0;
                    },
                    none, sums);
                inflow += sums[0];
                into += sums[1];
            } else {
                inflow += ball_warp_sum(a.wells, b, tissue(a), term, none);
            }
        }
    }
    for (u32 r = a.root_start[n]; r < a.root_start[n + 1]; ++r) {
        const double q = (double)(REAL)a.root_flow[r];
        inflow += q;
        if (q > 0.0) into += q;
    }
    if (lane != 0) return;
    a.word[s] = NODE | (u32)n | (ball ? BALL : 0u);
    a.voxel[s] = NONE;
    a.residual[s] = (REAL)(-inflow);
    if (in_flow != nullptr) in_flow[n] = (float)into;
}

// The continuity residuals of the slots `residual` in the order of the bricks into `out`, for the
// sweep's `book_continuity`, which reads them side by side: per brick of the grid of `nx ny nz`
// voxels (a warp each) its tissue cells, the voxels' slots `voxel_slot`, in ascending in-brick
// position (reduce.cuh's `brick_rank`) from `brick_first[brick]` on; then the nodes, the slots
// `node_slot`, in their order (a warp per LANES of them) from `brick_first[bricks]` on.
extern "C" __global__ void __launch_bounds__(THREADS)
    brick_residual(u64 nx, u64 ny, u64 nz, u64 bricks, u64 nodes, const u32* voxel_slot,
                   const u32* node_slot, const u32* brick_first, const REAL* residual, REAL* out) {
    const u64 w = thread_index() / LANES;
    const u32 lane = threadIdx.x % LANES;
    if (w < bricks) {
        // The warp's lanes are all of one brick: the launch is of whole warps.
        const unsigned long long dims[3] = {nx, ny, nz};
        unsigned int origin[3];
        brick_origin(w, dims, origin);
        const u64 first = brick_first[w];
        u32 before = 0;
        for (u32 q = lane; q < REDUCE_BRICK_VOXELS; q += LANES) {
            unsigned long long v;
            const u32 s = brick_voxel(origin, dims, q, &v) ? voxel_slot[v] : NONE;
            const u32 rank = brick_rank(s != NONE, lane, &before);
            if (s != NONE) out[first + rank] = residual[s];
        }
        return;
    }
    const u64 n = (w - bricks) * LANES + lane;
    if (n < nodes) out[brick_first[bricks] + n] = residual[node_slot[n]];
}

// The pressures `p[0..n]` split into pairs of floats in place (`split_pressure`), each 8 bytes as
// the double it was: the single precision walk's voxels' and wells' nodes' pressures.
extern "C" __global__ void __launch_bounds__(THREADS) split_pressures(double* p, u64 n) {
    const u64 i = thread_index();
    if (i < n) ((float2*)p)[i] = split_pressure(p[i]);
}
