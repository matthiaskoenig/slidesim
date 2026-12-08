// The implicit upwind sweep of the transport on the device (crates/voxel/src/transport/gpu.rs),
// the CPU's sweep (crates/voxel/src/transport/sweep.rs) operation for operation: in double the
// same bits, in single the values in `float` and every sum, product and update in double, the
// rounding of each new value to `float` kept in the cell's register (R26) for its next step, so
// the amounts close to double's rounding. Compiled without fused multiply-adds (--fmad=false), so
// each operation rounds as the CPU's does. Single precision keeps subnormal floats: flushing them
// (--ftz=true) was tried, moved no pass of a cut sweep on set 1000 and cost 1.95 % of a step, and
// was removed (docs/methods/voxel/transport.md, "Across several cards").
//
// The slots hold the cells in the plan's order, by wavefront, as the plan's build on the device
// lays them out (crates/voxel/src/transport/device_plan.rs, kernels/plan.cu): a wavefront is a
// range of slots, and the empty voxels have none. A slot's word tells a tissue cell (its tissue
// fraction, the bits of a `float` above 0, with SLOT_BEADS where it has bead links, common.cuh)
// from a node (NODE and its index, with BALL where a ball's links flow into it). A tissue cell's
// six neighbours, in the order of its row (the faces towards -z, -y, -x, +x, +y, +z), are the slots
// of its voxel's neighbours in the grid (`voxel_slot`, NONE where a voxel is no cell), and its bead
// links follow from its voxel (the records of beads.cuh); a tissue face keeps its signed flow (from
// its lower cell to its upper one) and its diffusive conductance at its lower cell's slot, an array
// per axis, so a cell reads its faces towards -axis at its neighbours'. A tissue cell's volume
// source, where the flows have one, follows from its voxel's bit and its fraction (`volume_source`,
// common.cuh). The well links are compressed rows of (slot, flow), the flow the positive one along
// the link: a tissue cell's links whose flow runs from the node into it, in the order of the wells
// (the slot the node's), then a ball's links whose flow runs into its node, per segment of each row
// of the ball's box (its voxels between two of the grid's multiples of 16 along x) in the order of
// the voxels (the slot the voxel's cell's). Where the flows do not store them (`Arrays::walk`),
// each use walks the wells' balls for them: the same links in the same order, each flow `g (p_n -
// p_v)` in double rounded to REAL once, as the build rounds a stored one, so the same bits. A
// node's in-flowing edges and roots are a compressed row of (upwind slot or boundary, flow), the
// edges first.
//
// One launch per wavefront (`wavefront`): the cells of the wavefront a thread each, but the nodes
// whose balls flow into them, whose links are summed by tasks of a warp each in the shape of every
// ball sum (the Rust `wells::ball_sum`): a task sums 32 rows of a ball's box, a lane per row along
// it (each segment's links in their order from -0, the segments' sums along the row from -0), and
// the 32 rows' sums in the tree of the CPU's `tree_combine` (pairs of aligned blocks of rows, the
// rows past the last -0, the identity of the addition); the warp of the node's last task to finish
// combines its tasks' sums in the same tree (`TreeStack`), 32 at a time, and finishes the node.
// Then the boundary faces' amounts (`book_faces`, a thread per face, R27) and the compensation's
// amount of each brick of the grid and each chunk of the nodes in the shape of reduce.cuh
// (`book_continuity`, a warp each, through the voxels' slots). The step, the buffers of the values
// at its start and at its end, and the boundaries' inflow at its start and at its end are read from
// the device (`Arrays::step`), so one CUDA graph of these launches serves every step. No value is
// written by two threads, every sum runs in a fixed order and no atomic adds a float (a node's
// tasks count their finishing with an atomic, but its sum is the same whichever finishes last): a
// run gives the same bits on every run of the same build on the same device. The engine puts
// reduce.cuh, wells.cuh and beads.cuh before this file.

#ifndef WAVEFRONT_THREADS
#error "the engine defines WAVEFRONT_THREADS, the threads of a block of a wavefront"
#endif

// Whether the values are in single precision, with a register per cell.
constexpr bool SINGLE = sizeof(REAL) == 4;

// A slot's word: a node's bit, and the bit of a node a ball's links flow into
// (`transport::slots::{NODE, BALL}`).
constexpr u32 NODE = 0x80000000u;
constexpr u32 BALL = 0x40000000u;
// No neighbour, no voxel (`transport::plan::NONE`).
constexpr u32 NONE = 0xffffffffu;

// A well's ball's rows: the Rust `transport::device_plan::WellRowsArg`.
struct WellRows {
    u32 first;     // the box's first segment among the segments, its rows along x by y, then z,
                   // each row's segments left to right
    u32 count;     // the box's rows
    u32 segments;  // the segments of each row
    u32 unused;
};
static_assert(sizeof(WellRows) == 16, "the Rust WellRowsArg");

// A task of a wavefront: 32 rows of the box of a well of a node whose balls flow into it, the
// Rust `transport::gpu::BallTaskArg`.
struct BallTask {
    u32 slot;   // the node's slot
    u32 well;   // the well
    u32 chunk;  // the rows' first over 32
    u32 first;  // the node's first task, where its tasks' sums start
    u32 count;  // the node's tasks
    u32 ball;   // the node's counter of its tasks finished
};
static_assert(sizeof(BallTask) == 24, "the Rust BallTaskArg");

// The walk of the wells' balls where the flows do not store the well links: the Rust
// `transport::device_plan::WalkArg`.
struct Walk {
    const double* p;               // per voxel: its pressure
    const unsigned char* lumen;    // per voxel: its samples in the lumen (wells.cuh)
    const double* well_p;          // per well: its node's pressure
    const u32* node_slots;         // per node: its slot
    Wells wells;                   // the wells' balls, rows, sample counts and bins
};
static_assert(sizeof(Walk) == 4 * 8 + 72, "the Rust WalkArg");

// The arrays of a sweep and its constants, the same for every launch: the Rust
// `transport::gpu::ArraysArg`, field for field, every field 8 bytes (the grid's dims two).
struct Arrays {
    u64 cells;         // the cells, the slots
    u64 boundaries;    // the boundaries
    u64 bound_n;       // the boundary faces
    double porosity;   // a tissue cell's storage is porosity * tissue * volume
    double volume;     // the volume of a voxel in um^3
    double open;       // a tissue face's diffusive conductance is open * hmean(tissue)
    u64 advect;        // 1 where the field is advected, 0 where nothing flows
    // The step: the bits of h, the addresses of the values at the step's start and at its end,
    // the bits of each boundary's inflow at the start, then at the end.
    const u64* step;
    const u32* word;             // per slot: its word (see above)
    const u32* voxel;            // per slot: a tissue cell's voxel, NONE for a node
    const u32* voxel_slot;       // per voxel: its slot, NONE where it is no cell
    u32 dims[4];                 // the grid's voxels along x, y and z, and 0
    const u32* bead_links;       // the records of the bead links (beads.cuh), or none
    const Walk* walk;            // the walk of the wells' balls, or none (the links stored)
    const REAL* flow;            // per axis and slot: the signed flow of its face towards +axis
    const REAL* diffusive;       // per axis and slot: the diffusive conductance of that face
    double* reg;                 // per slot: the register (single precision alone)
    const REAL* residual;        // per cell in the order of the bricks (`Parts::brick_first`,
                                 // then the nodes): the continuity residual, rounded to REAL
    const u64* source_voxels;    // the voxels with a volume source, a bit each (all set where
                                 // every voxel has it); none without a source
    double source_rate;          // the volume source per s and um^3 of tissue
    const double* node_storage;  // per node: its storage
    const u32* link_start;       // per slot and one more: its in-flowing links' start (none:
                                 // beads, or the links walked)
    const u32* link_index;       // per link: the slot it flows from
    const REAL* link_flow;       // per link: its flow, positive
    const WellRows* well_rows;   // per well
    const u32* segment_start;    // per segment of the boxes' rows and one more: its out-flowing
                                 // links' start
    const u32* node_well_start;  // per node and one more: its wells' start
    const u32* node_wells;       // the wells of each node
    const BallTask* tasks;       // the tasks of the wavefronts, each wavefront's after another's
    double* task_sums;           // per task: the sums of its rows' in-flows and terms
    u32* ball_done;              // per node whose balls flow into it: its tasks finished, or 0
    const u32* node_start;       // per node and one more: its in-flows' start
    const u32* node_split;       // per node: where its roots start among its in-flows
    const u32* node_from;        // per in-flow: the upwind slot of an edge, the boundary of a root
    const REAL* node_flow;       // per in-flow: its flow
    const u32* bound_cell;       // per boundary face: its cell's slot
    const u32* bound_of;         // per boundary face: its boundary
    const REAL* bound_flow;      // per boundary face: the flow into the cell
    const REAL* bound_diffusive; // per boundary face: its diffusive conductance
    const double* bound_hmean;   // per boundary face: the harmonic mean of a bead link's tissue
    double* inflow;              // per boundary face: the amount entered, a compensated sum
    double* outflow;             // per boundary face: the amount left, a compensated sum
    double* continuity;          // per brick, then per chunk of the nodes: the compensation's
                                 // amount, a compensated sum
};
static_assert(sizeof(Arrays) == 44 * 8, "the Rust ArraysArg");

// The parts of the sums over the cells (reduce.cuh), for the kernels that take them alone (the
// wavefronts' launches keep the smaller `Arrays`): the Rust `transport::gpu::PartsArg`, field for
// field, every field 8 bytes.
struct Parts {
    u64 bricks;              // the bricks of the grid
    u64 nodes;               // the nodes, the last cells
    u64 nx, ny, nz;          // the grid's voxels along x, y and z
    const u32* voxel_slot;   // per voxel: its slot, NONE where it is no cell
    const u32* node_slots;   // per node: its slot
    const u32* brick_first;  // per brick: its first cell in the order of the bricks; the cells
                             // of the bricks after the last
};
static_assert(sizeof(Parts) == 8 * 8, "the Rust PartsArg");

// The threads of a block of the sweep's kernels.
constexpr u32 SWEEP_THREADS = 256;
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ double step_h(const Arrays& a) {
    return __longlong_as_double(a.step[0]);
}
__device__ __forceinline__ const REAL* step_u(const Arrays& a) { return (const REAL*)a.step[1]; }
__device__ __forceinline__ REAL* step_next(const Arrays& a) { return (REAL*)a.step[2]; }
__device__ __forceinline__ double inflow_start(const Arrays& a, u32 b) {
    return __longlong_as_double(a.step[3 + b]);
}
__device__ __forceinline__ double inflow_end(const Arrays& a, u32 b) {
    return __longlong_as_double(a.step[3 + a.boundaries + b]);
}

// The storage of the tissue cell of the tissue fraction `t`, as the CPU's.
__device__ __forceinline__ double tissue_storage(const Arrays& a, float t) {
    return a.porosity * (double)t * a.volume;
}

// The storage of the cell of the word `w` in a slot.
__device__ __forceinline__ double storage_of(const Arrays& a, u32 w) {
    return (w & NODE) ? a.node_storage[w & ~(NODE | BALL)] : tissue_storage(a, slot_tissue(w));
}

// The register of the slot `s`: read before the cell's sums, with its other loads.
__device__ __forceinline__ double register_of(const Arrays& a, u64 s) {
    return SINGLE ? a.reg[s] : 0.0;
}

// The (i, j, k) of the voxel `v` into `ijk`.
__device__ __forceinline__ void voxel_ijk(const Arrays& a, u32 v, u32 ijk[3]) {
    const u32 nx = a.dims[0], ny = a.dims[1];
    const u32 rest = v / nx;
    ijk[0] = v - rest * nx;
    ijk[1] = rest % ny;
    ijk[2] = rest / ny;
}

// The neighbours of the tissue cell of the voxel `v`, (i, j, k) into `ijk`, in the order of its
// row (towards -z, -y, -x, +x, +y, +z): the slots of its voxel's neighbours, NONE outside the
// grid or where a voxel is no cell. Every load is issued from the voxel alone, before its (i, j,
// k) are known (their divisions would hold the loads back): a neighbour past either end of the
// grid reads the voxel's own slot, one across the end of a row or a plane another voxel's, each
// left out once (i, j, k) tell the faces inside the grid.
__device__ __forceinline__ void neighbours_of(const Arrays& a, u32 v, u32 ijk[3], u32 nb[6]) {
    const u32 nx = a.dims[0], ny = a.dims[1], nz = a.dims[2], nxy = nx * ny;
    const u32 voxels = nxy * nz;
    const u32 at[6] = {v - nxy, v - nx, v - 1, v + 1, v + nx, v + nxy};
    u32 slot[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) slot[k] = __ldg(&a.voxel_slot[at[k] < voxels ? at[k] : v]);
    voxel_ijk(a, v, ijk);
    const bool inside[6] = {ijk[2] > 0,      ijk[1] > 0,      ijk[0] > 0,
                            ijk[0] + 1 < nx, ijk[1] + 1 < ny, ijk[2] + 1 < nz};
#pragma unroll
    for (int k = 0; k < 6; ++k) nb[k] = inside[k] ? slot[k] : NONE;
}

// The bead links of the voxel `v` (bit k for the direction k of its row), its first into
// `first`: none without beads.
__device__ __forceinline__ u32 bead_mask(const Arrays& a, u32 v, u32& first) {
    first = 0;
    return a.bead_links != nullptr ? bead_links_of(a.bead_links, v, first) : 0u;
}

// What a tissue cell reads of its neighbours: their slots in the order of its row, and its bead
// links' directions and first.
struct Around {
    u32 nb[6];
    u32 beads;
    u32 first;
};

// The neighbours of the tissue cell of the voxel `v` and the word `w` from its voxel
// ([`neighbours_of`]; its bead links, [`bead_mask`], only where its word has SLOT_BEADS).
__device__ __forceinline__ Around around_of(const Arrays& a, u32 v, u32 w) {
    Around r;
    u32 ijk[3];
    neighbours_of(a, v, ijk, r.nb);
    r.first = 0;
    r.beads = (w & SLOT_BEADS) ? bead_mask(a, v, r.first) : 0u;
    return r;
}

// The staged neighbours of the wavefronts of at most `stride` cells (`wavefront`, the host's
// `stage_stride`, the least of STAGE_CELLS and the plan's cells): per cell of such a wavefront, in
// the order of its cells, what it reads of its neighbours (`Around`), an array of `stride` per
// word: its six neighbours' slots, then with beads its bead links' directions and first. The launch
// of a wavefront stages the next one's beside its own cells, so a cell reads its neighbours in the
// round of its own word, side by side and coalesced, in place of a round of gathers through the
// voxels' map after it.

// Stages the cell in slot `s`, the `i`th of its wavefront, into `out` of `stride` cells per word
// (nothing for a node).
__device__ __forceinline__ void stage_cell(const Arrays& a, u64 s, u32 i, u32* out, u32 stride) {
    const u32 w = a.word[s], v = a.voxel[s];
    if (w & NODE) return;
    const Around r = around_of(a, v, w);
#pragma unroll
    for (int k = 0; k < 6; ++k) out[k * stride + i] = r.nb[k];
    if (a.bead_links != nullptr) {
        out[6 * stride + i] = r.beads;
        out[7 * stride + i] = r.first;
    }
}

// The staged neighbours of the `i`th cell of its wavefront in `in` of `stride` cells per word
// (`stage_cell`).
__device__ __forceinline__ Around staged_of(const Arrays& a, const u32* in, u32 i, u32 stride) {
    Around r;
#pragma unroll
    for (int k = 0; k < 6; ++k) r.nb[k] = in[k * stride + i];
    r.beads = 0;
    r.first = 0;
    if (a.bead_links != nullptr) {
        r.beads = in[6 * stride + i];
        r.first = in[7 * stride + i];
    }
    return r;
}

// The well links into the tissue cell of the voxel `v` of the tissue fraction `t`
// walked from the wells' balls (`Arrays::walk`): `f(q, slot)` with the flow along each whose flow
// runs from the node into the cell, in REAL, and the node's slot, in the order of the wells, as a
// build that stores them stores them (plan.cu's `link_fill`).
template <typename F>
__device__ __forceinline__ void walked_links(const Arrays& a, u32 v, float t, F f) {
    u32 ijk[3];
    voxel_ijk(a, v, ijk);
    const Walk& wk = *a.walk;
    const double pv = wk.p[v];
    const auto every = [](u32) { return true; };
    for_each_covering_ball(wk.wells, ijk[0], ijk[1], ijk[2], t, every,
                           [&](u32 w, const Ball& b, u32, double weight) {
                               const double g = b.conductance * weight / b.weight;
                               const double q = g * (wk.well_p[w] - pv);
                               if (q > 0.0) f((double)(REAL)q, wk.node_slots[b.node]);
                           });
}

// The sums over the row `r` of the box of the well `w` of its links whose flow runs from the
// voxel into the node, walked from the ball (`Arrays::walk`) in the order of the voxels, as a
// build that stores them stores them (plan.cu's `row_fill`): each segment's flows (in REAL) from
// -0, the segments' sums in their order added to `rq`, and where `ADV` the flows times `next` at
// their cells' slots to `radv`, as the stored links' sums. A segment without a link adds its -0,
// nothing: it is left out.
template <bool ADV>
__device__ __forceinline__ void walked_row(const Arrays& a, u32 w, u32 r, const REAL* next,
                                           double& rq, double& radv) {
    const Walk& wk = *a.walk;
    const Ball b = wk.wells.balls[w];
    const double pn = wk.well_p[w];
    const u64 nx = a.dims[0];
    double sq = -0.0, sadv = -0.0;
    u64 segment = ~0ull;
    for_each_link_of_row(wk.wells, b, r, LumenSamples{wk.lumen}, [](u64) { return true; },
                         [&](u64 v, double g) {
                             const double q = g * (pn - wk.p[v]);
                             if (!(q < 0.0)) return;
                             const u64 at = (v % nx) / PARTITION_ALIGN;
                             if (at != segment) {
                                 rq += sq;
                                 if (ADV) radv += sadv;
                                 sq = -0.0;
                                 sadv = -0.0;
                                 segment = at;
                             }
                             const double ql = (double)(REAL)(-q);
                             sq += ql;
                             if (ADV) sadv += ql * (double)next[a.voxel_slot[v]];
                         });
    rq += sq;
    if (ADV) radv += sadv;
}

// The new value of the cell in slot `s` of the value `uc`, register `reg`, storage `storage`,
// out-flows `q_out` and sums `adv` and `dif` at the step `h`, written to `next` (and its rounding
// to the register): the CPU's `uc + h (adv + dif - q_out uc) / (S + h q_out)`, 0 below 0, the
// register added to the increment in single precision. Without a volume source `q_out` is the
// sum of the in-flows `q_in`.
__device__ __forceinline__ void finish(const Arrays& a, u64 s, REAL uc, double reg,
                                       double storage, double q_out, double adv, double dif,
                                       double h, REAL* next) {
    const double ucd = (double)uc;
    double increment = h * (adv + dif - q_out * ucd);
    if (SINGLE) increment = increment + reg;
    const double den = storage + h * q_out;
    double value = ucd + increment / den;
    if (value < 0.0) value = 0.0;
    const REAL out = (REAL)value;
    next[s] = out;
    if (SINGLE) a.reg[s] = den * (value - (double)out);
}

// The new value of the tissue cell in slot `s` of the voxel `v` and the tissue fraction `ts`, its
// flows taken where `ADVECT` (a field that is not advected has none), its out-flows `q_out` its
// in-flows and its volume source where the flows have one (the CPU's `q_in + Q_c`; `q_in` itself
// without, the same operations as before sources). Every load of the cell's faces is issued
// first, unconditionally and side by side (a load behind a branch waits for the loads the branch
// tests): a wavefront's time is the latency of its chain of dependent loads, and so (its word and
// voxel read side by side before) the cell's values and neighbours' slots come in one round, and
// its faces, values and neighbours' values in the next. A face to no tissue cell reads the cell's
// own slot, unused.
template <bool ADVECT>
__device__ void tissue_cell(const Arrays& a, u64 s, u32 v, float ts, const Around& around, double h,
                            const REAL* u, REAL* next) {
    const u64 C = a.cells;
    const REAL uc = u[s];
    const double reg = register_of(a, s);
    const bool sourced = ADVECT && a.source_voxels != nullptr;
    const REAL source =
        sourced ? volume_source(a.source_voxels, a.source_rate, a.volume, v, ts) : (REAL)0;
    u32 links = 0, links_end = 0;
    if (ADVECT && a.link_start != nullptr) {
        links = a.link_start[s];
        links_end = a.link_start[s + 1];
    }
    const u32* nb = around.nb;
    const u32 beads = around.beads, first = around.first;
    REAL q[6], d[6], un[6], nn[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const bool below = k < 3;
        const int axis = below ? 2 - k : k - 3;
        const u64 other = nb[k] != NONE ? nb[k] : s;
        // A face towards -axis is kept at the neighbour, one towards +axis at the cell.
        const u64 lower = below ? other : s;
        q[k] = ADVECT ? a.flow[axis * C + lower] : (REAL)0;
        d[k] = a.diffusive[axis * C + lower];
        un[k] = u[other];
        nn[k] = next[other];
    }
    double q_in = 0, adv = 0, dif = 0;
    // The tissue faces, in the order of the row; the bead links after the well links.
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (nb[k] == NONE) continue;
        if (q[k] == (REAL)0 && d[k] == (REAL)0) continue;
        const double into = k < 3 ? (double)q[k] : -(double)q[k];
        if (into > 0.0) {
            q_in += into;
            adv += into * (double)nn[k];
        }
        if (d[k] > (REAL)0) dif += (double)d[k] * ((double)un[k] - (double)uc);
    }
    // The well links, in the order of the wells.
    for (u32 e = links; e < links_end; ++e) {
        const double ql = a.link_flow[e];
        q_in += ql;
        adv += ql * (double)next[a.link_index[e]];
    }
    if (ADVECT && a.walk != nullptr) {
        walked_links(a, v, ts, [&](double ql, u32 slot) {
            q_in += ql;
            adv += ql * (double)next[slot];
        });
    }
    // The bead links, in the order of the row: their boundary faces' flows into the cell (the
    // flow from the bead below, against the flow to the bead above: the CPU's `into`).
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (!(beads >> k & 1u)) continue;
        const u32 f = bead_link_at(beads, first, k);
        const REAL qf = ADVECT ? a.bound_flow[f] : (REAL)0, df = a.bound_diffusive[f];
        if (qf == (REAL)0 && df == (REAL)0) continue;
        const u32 b = a.bound_of[f];
        const double into = (double)qf;
        if (into > 0.0) {
            q_in += into;
            adv += into * inflow_end(a, b);
        }
        if (df > (REAL)0) dif += (double)df * (inflow_start(a, b) - (double)uc);
    }
    const double q_out = sourced ? q_in + (double)source : q_in;
    finish(a, s, uc, reg, tissue_storage(a, ts), q_out, adv, dif, h, next);
}

// The in-flows of the node `n` over its edges (`roots` false) or its roots (true), added to
// `q_in` and `adv`.
__device__ __forceinline__ void node_inflows(const Arrays& a, u64 n, bool roots, const REAL* next,
                                             double& q_in, double& adv) {
    const u32 from = roots ? a.node_split[n] : a.node_start[n];
    const u32 to = roots ? a.node_start[n + 1] : a.node_split[n];
    for (u32 e = from; e < to; ++e) {
        const double q = a.node_flow[e];
        q_in += q;
        adv += q * (roots ? inflow_end(a, a.node_from[e]) : (double)next[a.node_from[e]]);
    }
}

// The new value of the node `n` in slot `s` without in-flowing well links (or of any node where
// the field is not advected, `ADVECT` false: no in-flows); a node has no volume source, its
// out-flows its in-flows.
template <bool ADVECT>
__device__ void node_cell(const Arrays& a, u64 s, u64 n, double h, const REAL* u, REAL* next) {
    double q_in = 0, adv = 0;
    const REAL uc = u[s];
    const double reg = register_of(a, s);
    const double storage = a.node_storage[n];
    if (ADVECT) {
        node_inflows(a, n, false, next, q_in, adv);
        node_inflows(a, n, true, next, q_in, adv);
    }
    finish(a, s, uc, reg, storage, q_in, adv, 0.0, h, next);
}

// The values `q` and `adv` of the 32 lanes of a warp summed in the tree of `tree_combine`, in
// lane 0: the aligned pairs, round by round.
__device__ __forceinline__ void lane_tree(u32 lane, double& q, double& adv) {
    for (u32 off = 1; off < 32; off <<= 1) {
        const double oq = __shfl_down_sync(FULL, q, off);
        const double oadv = __shfl_down_sync(FULL, adv, off);
        if ((lane & (2 * off - 1)) == 0) {
            q = q + oq;
            adv = adv + oadv;
        }
    }
}

// The task `t` by the warp of `lane`: the sums of its 32 rows (a lane per row: each segment's
// links along it in their order, the segments' sums in theirs) in their tree, written to the
// task's sums; then, by the warp of the node's task that finishes last, the node: its in-flowing
// edges, each well's tasks' sums in their tree (a 32-row block each, 32 at a time, in a
// `TreeStack` of `stack` and `blocks`), and its roots, as the CPU's sweep sums them.
__device__ void ball_task(const Arrays& a, u32 t, u32 lane, double h, const REAL* u, REAL* next,
                          double* stack, u32* blocks) {
    const BallTask task = a.tasks[t];
    {
        const WellRows rows = a.well_rows[task.well];
        const u32 r = task.chunk * 32 + lane;
        // A row past the box's last adds nothing to the tree: -0.0, the identity.
        double rq = -0.0, radv = -0.0;
        if (r < rows.count && a.walk != nullptr) {
            walked_row<true>(a, task.well, r, next, rq, radv);
        } else if (r < rows.count) {
            const u32 first = rows.first + r * rows.segments;
            for (u32 s = first; s < first + rows.segments; ++s) {
                double sq = -0.0, sadv = -0.0;
                const u32 end = a.segment_start[s + 1];
                for (u32 e = a.segment_start[s]; e < end; ++e) {
                    const double q = a.link_flow[e];
                    sq += q;
                    sadv += q * (double)next[a.link_index[e]];
                }
                rq += sq;
                radv += sadv;
            }
        }
        lane_tree(lane, rq, radv);
        u32 last = 0;
        if (lane == 0) {
            a.task_sums[2 * t] = rq;
            a.task_sums[2 * t + 1] = radv;
            // The sums before the count: the warp that counts last reads every task's.
            __threadfence();
            last = atomicAdd(&a.ball_done[task.ball], 1u) == task.count - 1;
        }
        if (!__shfl_sync(FULL, last, 0)) return;
        __threadfence();
    }
    const u64 s = task.slot, n = a.word[s] & ~(NODE | BALL);
    double q_in = 0, adv = 0;
    if (lane == 0) node_inflows(a, n, false, next, q_in, adv);
    u32 at = task.first;
    const u32 wells_end = a.node_well_start[n + 1];
    for (u32 i = a.node_well_start[n]; i < wells_end; ++i) {
        const u32 chunks = (a.well_rows[a.node_wells[i]].count + 31) / 32;
        TreeStack<2> tree{stack, blocks, 0};
        for (u32 c = 0; c < chunks; c += 32) {
            // A chunk past the box's last adds nothing to the tree: -0.0, the identity.
            double cq = -0.0, cadv = -0.0;
            if (c + lane < chunks) {
                // Past the L1 cache, which may hold an earlier step's.
                cq = __ldcg(&a.task_sums[2 * (at + c + lane)]);
                cadv = __ldcg(&a.task_sums[2 * (at + c + lane) + 1]);
            }
            lane_tree(lane, cq, cadv);
            if (lane == 0) {
                const double block[2] = {cq, cadv};
                tree.push(block);
            }
        }
        if (lane == 0) {
            double well[2];
            tree.sum(well);
            q_in += well[0];
            adv += well[1];
        }
        __syncwarp();
        at += chunks;
    }
    if (lane != 0) return;
    a.ball_done[task.ball] = 0;
    node_inflows(a, n, true, next, q_in, adv);
    finish(a, s, u[s], register_of(a, s), a.node_storage[n], q_in, adv, 0.0, h, next);
}

// The cells of a wavefront: the slots `start..start + cells` a thread each (from thread 0; a
// node whose balls flow into it is its tasks'), then the tasks `tasks[task_first..task_first +
// tasks]` a warp each (from thread `cells` rounded up to a whole warp), then the next wavefront's
// cells `next_start..next_start + next_cells` staged into `stage_out` a thread each, where it has
// at most `stage_stride` (`stage_cell`; none, `next_cells` 0, else). The cells read their
// neighbours from `stage_in` where the last launch staged them, else through the voxels' map.
extern "C" __global__ void __launch_bounds__(WAVEFRONT_THREADS)
    wavefront(const Arrays a, u32 start, u32 cells, u32 task_first, u32 tasks,
              const u32* stage_in, u32* stage_out, u32 stage_stride, u32 next_start,
              u32 next_cells) {
    constexpr u32 WARPS = WAVEFRONT_THREADS / 32;
    __shared__ double stack[WARPS][2 * 32];
    __shared__ u32 blocks[WARPS][32];
    const u32 t = blockIdx.x * WAVEFRONT_THREADS + threadIdx.x;
    const double h = step_h(a);
    const REAL* u = step_u(a);
    REAL* next = step_next(a);
    const u32 cell_threads = (cells + 31) / 32 * 32;
    if (t < cell_threads) {
        if (t >= cells) return;
        const u64 s = start + t;
        // The word and the voxel side by side, the voxel's load held before the branch (the
        // compiler would sink it into the branch, a round of loads later; 3 % of a step on set 10
        // beads at 200 um): the voxel's neighbours' slots follow in one round, or come staged in
        // the same round.
        const u32 w = a.word[s], v = a.voxel[s];
        asm volatile("" : : "r"(v));
        if (stage_in != nullptr) {
            const Around around = staged_of(a, stage_in, t, stage_stride);
            if (!(w & NODE)) {
                tissue_cell<true>(a, s, v, slot_tissue(w), around, h, u, next);
            } else if (!(w & BALL)) {
                node_cell<true>(a, s, w & ~NODE, h, u, next);
            }
            return;
        }
        if (!(w & NODE)) {
            tissue_cell<true>(a, s, v, slot_tissue(w), around_of(a, v, w), h, u, next);
        } else if (!(w & BALL)) {
            node_cell<true>(a, s, w & ~NODE, h, u, next);
        }
        return;
    }
    const u32 task_threads = cell_threads + 32 * tasks;
    if (t >= task_threads) {
        const u32 i = t - task_threads;
        if (i < next_cells) stage_cell(a, (u64)next_start + i, i, stage_out, stage_stride);
        return;
    }
    const u32 task = (t - cell_threads) / 32;
    const u32 warp = threadIdx.x / 32;
    ball_task(a, task_first + task, threadIdx.x % 32, h, u, next, stack[warp], blocks[warp]);
}

// The cells of a field that is not advected, the slots `0..cells` a thread each: no flows, each
// cell's new value from the values at the step's start alone, in one launch.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS) still(const Arrays a) {
    const u64 s = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (s >= a.cells) return;
    const double h = step_h(a);
    const REAL* u = step_u(a);
    REAL* next = step_next(a);
    const u32 w = a.word[s], v = a.voxel[s];
    if (!(w & NODE)) {
        tissue_cell<false>(a, s, v, slot_tissue(w), around_of(a, v, w), h, u, next);
    } else {
        node_cell<false>(a, s, w & ~(NODE | BALL), h, u, next);
    }
}

// The amounts of the step at each boundary face, a thread each: the CPU's `Sweep::book`.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS) book_faces(const Arrays a) {
    const u64 f = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (f >= a.bound_n) return;
    const double h = step_h(a);
    const u32 s = a.bound_cell[f], b = a.bound_of[f];
    const double q = a.advect ? (double)a.bound_flow[f] : 0.0;
    const REAL d = a.bound_diffusive[f];
    Neumaier in = {a.inflow[2 * f], a.inflow[2 * f + 1]};
    Neumaier out = {a.outflow[2 * f], a.outflow[2 * f + 1]};
    if (q > 0.0) {
        neumaier_add(&in, h * (q * inflow_end(a, b)));
    } else if (q < 0.0) {
        neumaier_add(&out, h * (-q * (double)step_next(a)[s]));
    }
    if (d > (REAL)0) {
        const double amount = h * ((double)d * (inflow_start(a, b) - (double)step_u(a)[s]));
        if (amount >= 0.0) {
            neumaier_add(&in, amount);
        } else {
            neumaier_add(&out, -amount);
        }
    }
    a.inflow[2 * f] = in.sum;
    a.inflow[2 * f + 1] = in.compensation;
    a.outflow[2 * f] = out.sum;
    a.outflow[2 * f + 1] = out.compensation;
}

// The parts of `p`: its bricks, then the chunks of its nodes (reduce.cuh).
__device__ __forceinline__ u64 parts_of(const Parts& p) {
    return p.bricks + (p.nodes + REDUCE_BRICK_VOXELS - 1) / REDUCE_BRICK_VOXELS;
}

// Lane `lane`'s share of the sum of `value_of(s)` over the cells of part `w` of `p`: the brick
// `w` of the grid (its voxels' slots, those that are cells) where `w` is below the bricks, else
// the chunk `w - bricks` of the nodes (their slots), in the shape of reduce.cuh. The CPU's
// `brick_sum` over the voxels' cells and `chunk_sum` over the nodes.
template <typename F>
__device__ __forceinline__ Neumaier cells_lane_sum(const Parts& p, u64 w, u32 lane, F value_of) {
    if (w < p.bricks) {
        const unsigned long long dims[3] = {p.nx, p.ny, p.nz};
        unsigned int origin[3];
        brick_origin(w, dims, origin);
        return brick_lane_sum(origin, dims, lane, [&](u64 v, bool* present) {
            const u32 s = p.voxel_slot[v];
            *present = s != NONE;
            return *present ? value_of(s) : 0.0;
        });
    }
    return chunk_lane_sum(w - p.bricks, p.nodes, lane,
                          [&](u64 n) { return value_of(p.node_slots[n]); });
}

// The compensation's amount of the step `h d u'` of each part of `p` (the bricks of the grid,
// then the chunks of the nodes), a warp each: the sum in the shape of reduce.cuh merged into the
// part's sum over the steps (the CPU's `Sweep::book`). A field that is not advected has no
// residual (its flows are 0): it adds `h 0 u'`, as the CPU's plan's residual of 0.
//
// The residual is read in the order of the bricks (`Parts::brick_first`), side by side with the
// other lanes, by the rank of the cell in its brick or the node's index; only the values `u'`
// are gathered through the slots.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    book_continuity(const Arrays a, const Parts p) {
    const u64 w = ((u64)blockIdx.x * SWEEP_THREADS + threadIdx.x) / LANES;
    const u32 lane = threadIdx.x % LANES;
    // A warp's threads leave together: the launch is of whole warps.
    if (w >= parts_of(p)) return;
    const double h = step_h(a);
    const REAL* next = step_next(a);
    // The residual is held in REAL: in single, rounded to float, which moves the balance by
    // about 1e-14 of the amount (the residual is about 1e-7 of a cell's throughput).
    const auto term = [&](u32 s, u64 at) {
        const double d = a.advect ? (double)a.residual[at] : 0.0;
        return h * d * (double)next[s];
    };
    Neumaier sum;
    if (w < p.bricks) {
        const unsigned long long dims[3] = {p.nx, p.ny, p.nz};
        unsigned int origin[3];
        brick_origin(w, dims, origin);
        const u64 first = p.brick_first[w];
        sum = brick_lane_sum_ranked(
            origin, dims, lane,
            [&](u64 v, bool* present) {
                const u32 s = p.voxel_slot[v];
                *present = s != NONE;
                return s;
            },
            [&](u32 s, u32 rank) { return term(s, first + rank); });
    } else {
        const u64 tissue = p.brick_first[p.bricks];
        sum = chunk_lane_sum(w - p.bricks, p.nodes, lane,
                             [&](u64 n) { return term(p.node_slots[n], tissue + n); });
    }
    sum = brick_merge_lanes(sum);
    if (lane != 0) return;
    Neumaier total = {a.continuity[2 * w], a.continuity[2 * w + 1]};
    neumaier_merge(&total, sum);
    a.continuity[2 * w] = total.sum;
    a.continuity[2 * w + 1] = total.compensation;
}

// The amounts `sum S u` (with the register in single precision) of each part of `p` (the bricks
// of the grid, then the chunks of the nodes) of the values `u`, a warp each, as compensated sums
// into `out` (two values each) in the shape of reduce.cuh: the CPU's `Sweep::amounts`, whose
// bricks and chunks the host combines in the fixed tree.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    amount_bricks(const Arrays a, const Parts p, const REAL* u, double* out) {
    const u64 w = ((u64)blockIdx.x * SWEEP_THREADS + threadIdx.x) / LANES;
    const u32 lane = threadIdx.x % LANES;
    if (w >= parts_of(p)) return;
    const Neumaier sum = brick_merge_lanes(cells_lane_sum(p, w, lane, [&](u32 s) {
        double value = storage_of(a, a.word[s]) * (double)u[s];
        if (SINGLE) value = value + a.reg[s];
        return value;
    }));
    if (lane != 0) return;
    out[2 * w] = sum.sum;
    out[2 * w + 1] = sum.compensation;
}

// The values `u` of the slots `slots[0..n]` into `out`: the nodes' values, a thread each.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    gather(const REAL* u, const u32* slots, u64 n, REAL* out) {
    const u64 i = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (i < n) out[i] = u[slots[i]];
}

// --- A field's coefficients over the plan built on the device (device_plan.rs). ---

// The harmonic mean of two tissue fractions in double: the host's `harmonic_mean`.
__device__ __forceinline__ double hmean(float x, float y) {
    const double a = (double)x, b = (double)y;
    if (a > 0.0 && b > 0.0) return 2.0 * a * b / (a + b);
    return 0.0;
}

// The diffusive conductance of each slot's tissue face towards +x, +y, +z (to the cell of its
// upper neighbour, 0 where there is none) and of each boundary face, each `open hmean(t_lower,
// t_upper)` in double rounded to REAL once (the host's `TissueCoefficients::diffusive`; a bead
// link's harmonic mean the plan's, 0 for a venous bead and a root): a thread per slot and per
// boundary face.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    field_faces(const Arrays a, REAL* diffusive, REAL* bound_diffusive) {
    const u64 i = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    const u64 C = a.cells;
    if (i < C) {
        const u32 w = a.word[i];
        if (!(w & NODE)) {
            const float t = slot_tissue(w);
            u32 ijk[3], nb[6];
            neighbours_of(a, a.voxel[i], ijk, nb);
            for (int axis = 0; axis < 3; ++axis) {
                const u32 up = nb[3 + axis];
                if (up != NONE) {
                    const float tu = slot_tissue(a.word[up]);
                    diffusive[axis * C + i] = (REAL)(a.open * hmean(t, tu));
                }
            }
        }
    }
    if (i < a.bound_n) bound_diffusive[i] = (REAL)(a.open * a.bound_hmean[i]);
}

// The diffusion bound of the tissue cell in slot `s` of the tissue fraction `t`, `0.45 S /
// sum D` (infinite where nothing diffuses): the sum over its tissue faces in the order of its row
// (towards -z, -y, -x, +x, +y, +z), then over its bead links in that order, each conductance in
// double (the host's `diffusion_bound`).
__device__ __forceinline__ double bound_of_cell(const Arrays& a, u64 s, float t) {
    const u32 v = a.voxel[s];
    u32 ijk[3], nb[6], first;
    neighbours_of(a, v, ijk, nb);
    const u32 beads = bead_mask(a, v, first);
    double sum = 0.0;
    for (int k = 0; k < 6; ++k) {
        if (nb[k] == NONE) continue;
        const float other = slot_tissue(a.word[nb[k]]);
        sum += a.open * (k < 3 ? hmean(other, t) : hmean(t, other));
    }
    for (int k = 0; k < 6; ++k) {
        if (beads >> k & 1u) sum += a.open * a.bound_hmean[bead_link_at(beads, first, k)];
    }
    if (!(sum > 0.0)) return __longlong_as_double(0x7ff0000000000000ll);
    return 0.45 * tissue_storage(a, t) / sum;
}

// The sum of the in-flows of the tissue cell in slot `s` of the tissue fraction `t` in the order
// of its row: its tissue faces, its well links and its bead links (the host's
// `TransportPlan::in_flows`).
__device__ __forceinline__ double tissue_in_flow(const Arrays& a, u64 s, float t) {
    const u64 C = a.cells;
    const u32 v = a.voxel[s];
    u32 ijk[3], nb[6], first;
    neighbours_of(a, v, ijk, nb);
    const u32 beads = bead_mask(a, v, first);
    double q_in = 0.0;
    for (int k = 0; k < 6; ++k) {
        if (nb[k] == NONE) continue;
        const bool below = k < 3;
        const int axis = below ? 2 - k : k - 3;
        const double into =
            below ? (double)a.flow[axis * C + nb[k]] : -(double)a.flow[axis * C + s];
        if (into > 0.0) q_in += into;
    }
    if (a.link_start != nullptr) {
        for (u32 e = a.link_start[s]; e < a.link_start[s + 1]; ++e) q_in += a.link_flow[e];
    }
    if (a.walk != nullptr) walked_links(a, v, t, [&](double ql, u32) { q_in += ql; });
    for (int k = 0; k < 6; ++k) {
        if (!(beads >> k & 1u)) continue;
        const double into = (double)a.bound_flow[bead_link_at(beads, first, k)];
        if (into > 0.0) q_in += into;
    }
    return q_in;
}

// The rate `q_in / S` of the cell in slot `s` of the word `w`: the sum of its in-flows in the
// order of its row (a tissue cell's tissue faces, well links and bead links; a node's edges, its
// wells' links into it, each well's in the shape of every ball sum, and its roots) over its
// storage.
__device__ __forceinline__ double rate_of_cell(const Arrays& a, u64 s, u32 w) {
    if (!(w & NODE)) {
        const float t = slot_tissue(w);
        return tissue_in_flow(a, s, t) / tissue_storage(a, t);
    }
    double q_in = 0.0;
    const u64 n = w & ~(NODE | BALL);
    for (u32 e = a.node_start[n]; e < a.node_split[n]; ++e) q_in += a.node_flow[e];
    if (w & BALL) {
        for (u32 i = a.node_well_start[n]; i < a.node_well_start[n + 1]; ++i) {
            const WellRows rows = a.well_rows[a.node_wells[i]];
            double stack[32];
            u32 blocks[32];
            TreeStack<1> tree{stack, blocks, 0};
            for (u32 r = 0; r < rows.count; ++r) {
                double row = -0.0;
                const u32 first = rows.first + r * rows.segments;
                if (a.walk != nullptr) {
                    double unused = -0.0;
                    walked_row<false>(a, a.node_wells[i], r, nullptr, row, unused);
                }
                for (u32 g = first; a.walk == nullptr && g < first + rows.segments; ++g) {
                    double segment = -0.0;
                    const u32 end = a.segment_start[g + 1];
                    for (u32 e = a.segment_start[g]; e < end; ++e) segment += a.link_flow[e];
                    row += segment;
                }
                const double block[1] = {row};
                tree.push(block);
            }
            double well[1];
            tree.sum(well);
            q_in += well[0];
        }
    }
    for (u32 e = a.node_split[n]; e < a.node_start[n + 1]; ++e) q_in += a.node_flow[e];
    return q_in / a.node_storage[n];
}

// The rate of each slot's cell (`rate_of_cell`, 0 where the field is not advected) into
// `rates`, a thread per slot: the parts of the greatest rate, which the tests read back.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    cell_rates(const Arrays a, double* rates) {
    const u64 s = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (s >= a.cells) return;
    rates[s] = a.advect ? rate_of_cell(a, s, a.word[s]) : 0.0;
}

// The least diffusion bound of the tissue cells and the greatest rate of the cells (0 where the
// field is not advected) over the slots, in a fixed shape: a thread over the slots its index
// apart by the threads of all, the block's in a tree, per block into `partial[2 b]` and
// `partial[2 b + 1]` (the host takes the least and the greatest over the blocks).
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    field_bounds(const Arrays a, double* partial) {
    __shared__ double least[SWEEP_THREADS];
    __shared__ double most[SWEEP_THREADS];
    double bound = __longlong_as_double(0x7ff0000000000000ll), rate = 0.0;
    for (u64 s = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x; s < a.cells;
         s += (u64)gridDim.x * SWEEP_THREADS) {
        const u32 w = a.word[s];
        if (!(w & NODE)) bound = fmin(bound, bound_of_cell(a, s, slot_tissue(w)));
        if (a.advect) rate = fmax(rate, rate_of_cell(a, s, w));
    }
    least[threadIdx.x] = bound;
    most[threadIdx.x] = rate;
    __syncthreads();
    for (u32 half = SWEEP_THREADS / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) {
            least[threadIdx.x] = fmin(least[threadIdx.x], least[threadIdx.x + half]);
            most[threadIdx.x] = fmax(most[threadIdx.x], most[threadIdx.x + half]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[2 * blockIdx.x] = least[0];
        partial[2 * blockIdx.x + 1] = most[0];
    }
}

// --- The sinks a step can carry (the host's `TransportPlan::with_step`). ---

// The first voxel, by its index, of a tissue cell whose denominator `S + h (q_in + Q)` at the step
// `h` is not above 0 (its sink exceeds what its in-flow and storage carry), into `first` by a
// 64-bit integer atomicMin (the voxels' positions are 64-bit; all ones where there is none): a
// thread per voxel of the `voxels`, its slot in `voxel_slot` (NONE for no cell), on flows with a
// volume source (`a.source_voxels` set).
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    sinks(const Arrays a, const u32* voxel_slot, u64 voxels, double h, u64* first) {
    const u64 v = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (v >= voxels) return;
    const u32 s = voxel_slot[v];
    if (s == NONE) return;
    const float t = slot_tissue(a.word[s]);
    const REAL source = volume_source(a.source_voxels, a.source_rate, a.volume, v, t);
    const double q_out = tissue_in_flow(a, s, t) + (double)source;
    const double room = tissue_storage(a, t) + h * q_out;
    if (!(room > 0.0)) atomicMin(first, v);
}

// The in-flow and the volume source of the tissue cell in slot `s` into `out`: one thread.
extern "C" __global__ void sink_of(const Arrays a, u64 s, double* out) {
    const float t = slot_tissue(a.word[s]);
    out[0] = tissue_in_flow(a, s, t);
    out[1] = (double)volume_source(a.source_voxels, a.source_rate, a.volume, a.voxel[s], t);
}
