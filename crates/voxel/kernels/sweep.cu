// The implicit upwind sweep of the transport on the device (crates/voxel/src/transport/gpu.rs),
// in double the CPU's sweep (crates/voxel/src/transport/sweep.rs) operation for operation, its
// bits; in single every value, sum, product and update in `float` and each cell's amount in i64
// fixed point, every amount a step moves booked to the unit, so the balance closes exactly (see
// "Single precision: the amounts in fixed point" below), with no double on the wavefronts' path.
// Compiled without fused multiply-adds (--fmad=false), so each operation rounds as the CPU's (and
// the emulation's, crates/voxel/src/partition/emulate/fixed.rs) does. Single precision keeps
// subnormal floats: flushing them (--ftz=true) was tried, moved no pass of a cut sweep on set 1000
// and cost 1.95 % of a step, and was removed (docs/methods/voxel/transport.md, "Across several
// cards").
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
// common.cuh). The well links are found at each use (`Arrays::walk`): a tissue cell's from their
// compact table by slot (`Walk::link_start`), or walking the wells' balls' bins for them, the same
// links in the order of the wells either way; a ball's links whose flow runs into its node from the
// ball's rows, per segment of each row of the ball's box (its voxels between two of the grid's
// multiples of 16 along x) in the order of the voxels. Each flow is `g (p_n - p_v)` in double
// rounded to REAL once (in single `link_flow_single`, in float), the host plan's bits. A node's
// in-flowing edges and roots are a compressed row of (upwind slot or boundary, flow), the edges
// first.
//
// One launch per wavefront (`wavefront`): the cells of the wavefront a thread each, but the nodes
// whose balls flow into them, whose links are summed by tasks of a warp each in the shape of every
// ball sum (the Rust `wells::ball_sum`): a task sums 32 rows of a ball's box, a lane per row along
// it (each segment's links in their order from -0, the segments' sums along the row from -0), and
// the 32 rows' sums in the tree of the CPU's `tree_combine` (pairs of aligned blocks of rows, the
// rows past the last -0, the identity of the addition); the warp of the node's last task to finish
// combines its tasks' sums in the same tree (`TreeStack`), 32 at a time, and finishes the node (in
// single precision a node sums no link and has no tasks: the tissue cells add their links' amounts
// to the node's, see below). Then the boundary faces' amounts (`book_faces`, a thread per face,
// R27) and the compensation's amount of each brick of the grid and each chunk of the nodes in the
// shape of reduce.cuh (`book_continuity`, a warp each, through the voxels' slots). The step, the
// buffers of the values at its start and at its end, and the boundaries' inflow at its start and at
// its end are read from the device (`Arrays::step`), so one CUDA graph of these launches serves
// every step. No value is written by two threads, every sum runs in a fixed order and no atomic
// adds a float (a node's tasks count their finishing with an atomic, but its sum is the same
// whichever finishes last): a run gives the same bits on every run of the same build on the same
// device. The engine puts reduce.cuh, wells.cuh and beads.cuh before this file.

#ifndef WAVEFRONT_THREADS
#error "the engine defines WAVEFRONT_THREADS, the threads of a block of a wavefront"
#endif
#ifndef TREE_FRONTS
#error "the engine defines TREE_FRONTS, the trees' wavefronts of a launch of tree_wavefronts"
#endif

// Whether the values are in single precision, with a fixed-point amount per cell.
constexpr bool SINGLE = sizeof(REAL) == 4;

// A slot's word: a node's bit, and the bit of a node a ball's links flow into
// (`transport::slots::{NODE, BALL}`).
constexpr u32 NODE = 0x80000000u;
constexpr u32 BALL = 0x40000000u;
// No neighbour, no voxel (`transport::plan::NONE`).
constexpr u32 NONE = 0xffffffffu;

// A task of a wavefront: 32 rows of the box of a well of a node whose balls flow into it, the
// Rust `transport::device_plan::BallTaskArg`. The tasks grow with the balls' rows: the node's
// first task is 64-bit; its rows' chunk and its count are the node's own.
struct BallTask {
    u64 first;  // the node's first task, where its tasks' sums start
    u32 slot;   // the node's slot
    u32 well;   // the well
    u32 chunk;  // the rows' first over 32
    u32 count;  // the node's tasks
    u32 ball;   // the node's counter of its tasks finished
    u32 unused;
};
static_assert(sizeof(BallTask) == 32, "the Rust BallTaskArg");

// What the sweep finds the well links with: the Rust `transport::device_plan::WalkArg`. In single
// precision the pressures are pairs of floats (`wells.cuh`'s `split_pressure`) and each ball's `G /
// W` a float, the link flows those of `link_flow_single`; in double the pressures are doubles and
// `gw` none.
//
// Where the compact table of the well links is given (`link_start`, the Rust `CompactLinks`), a
// tissue cell's links are its slot's row there, in the order of the wells, each entry the well and
// the voxel's samples inside its ball (wells.cuh's `link_well`, `link_inside`), each flow found
// again from the ball and the pressures at each use (in single from `table_balls`): no bin is
// walked.
struct Walk {
    const void* p;                 // per voxel: its pressure (double, or float2 in single)
    const unsigned char* lumen;    // per voxel: its samples in the lumen (wells.cuh)
    const void* well_p;            // per well: its node's pressure (double, or float2)
    const u32* node_slots;         // per node: its slot
    const float* gw;               // per well in single: its ball's `G / W` in float
    const WalkBall* balls;         // per entry of the bins in single: its ball (wells.cuh)
    const u64* link_start;         // per slot and one more: its links' start in the compact
                                   // table, or none (the bins walked)
    const u32* link_entry;         // per link of the compact table: its well and its voxel's
                                   // samples inside the ball (wells.cuh's `link_well`)
    const TableBall* table_balls;  // per well in single with the compact table: its ball
    float inner2, outer2;          // in single the squared distances of `walk_inside`
    Wells wells;                   // the wells' balls, rows, sample counts and bins
};
static_assert(sizeof(Walk) == 10 * 8 + 72, "the Rust WalkArg");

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
    const Walk* walk;            // what the well links are found with, or none (no wells)
    const REAL* flow;            // per axis and slot: the signed flow of its face towards +axis
    const REAL* diffusive;       // per axis and slot: the diffusive conductance of that face
    long long* amount;           // per slot in single: its amount in fixed point (see below)
    const REAL* residual;        // the continuity residual, rounded to REAL: in double per cell
                                 // in the order of the bricks (`Parts::brick_first`, then the
                                 // nodes), in single per slot
    const u64* source_voxels;    // the voxels with a volume source, a bit each (all set where
                                 // every voxel has it); none without a source
    double source_rate;          // the volume source per s and um^3 of tissue
    const REAL* node_storage;    // per node: its storage
    const float* node_in_flow;   // per node in single: the sum of its in-flows, which a flow
                                 // field fixes (the build's, plan.cu's `node_rows`); none in
                                 // double
    long long* node_even;        // per node in single: the units its in-flows would carry at its
                                 // value at the step's start, with which it would stay as it is
                                 // (see below), 0 between steps; none in double
    const u32* well_rows;        // per well: its box's rows
    const u32* node_well_start;  // per node and one more: its wells' start
    const u32* node_wells;       // the wells of each node
    const BallTask* tasks;       // the tasks of the wavefronts, each wavefront's after another's
    double* task_sums;           // per task in double: the sums of its rows' in-flows and
                                 // terms (two doubles); none in single
    u32* ball_done;              // per node whose balls flow into it: its tasks finished, or 0
    double* ball_in;             // per well in double with the trees apart: its ball's in-flows
                                 // into its node (two doubles, `balls_after`); none else
    const u32* node_start;       // per node and one more: its in-flows' start
    const u32* node_split;       // per node: where its roots start among its in-flows
    const u32* node_from;        // per in-flow: the upwind slot of an edge, the boundary of a root
    const REAL* node_flow;       // per in-flow: its flow
    const u32* bound_cell;       // per boundary face: its cell's slot
    const u32* bound_of;         // per boundary face: its boundary
    const REAL* bound_flow;      // per boundary face: the flow into the cell
    const REAL* bound_diffusive; // per boundary face: its diffusive conductance
    const double* bound_hmean;   // per boundary face: the harmonic mean of a bead link's tissue
    void* inflow;                // per boundary face: the amount entered, a compensated sum
                                 // (two doubles; in single an i128 in fixed point, two words)
    void* outflow;               // per boundary face: the amount left, alike
    void* continuity;            // per brick, then per chunk of the nodes: the compensation's
                                 // amount, a compensated sum; in single CONTINUITY_SLOTS i64 of
                                 // fixed point that the warps' sums are spread over
};
static_assert(sizeof(Arrays) == 43 * 8, "the Rust ArraysArg");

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
    return (w & NODE) ? (double)a.node_storage[w & ~(NODE | BALL)]
                      : tissue_storage(a, slot_tissue(w));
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
// walked from the wells' balls (`Arrays::walk`), or read from the compact table where the walk
// has it: `f(q, slot)` with the flow along each whose flow runs from the node into the cell, in
// REAL, and the node's slot, in the order of the wells (the host plan's links into the cell).
template <typename F>
__device__ __forceinline__ void walked_links(const Arrays& a, u64 s, u32 v, float t, F f) {
    u32 ijk[3];
    voxel_ijk(a, v, ijk);
    const Walk& wk = *a.walk;
    const auto every = [](u32) { return true; };
    if (wk.link_start != nullptr) {
        // The compact table: the cell's links in the order of the wells, each as the walk finds
        // it.
        if (!(t > 0.0f)) return;
        const u64 end = wk.link_start[s + 1];
        for (u64 e = wk.link_start[s]; e < end; ++e) {
            const u32 entry = wk.link_entry[e];
            const u32 w = link_well(entry), inside = link_inside(entry);
            if (SINGLE) {
                const TableBall b = wk.table_balls[w];
                const float q = link_flow_single(b.gw, inside, t, b.p, ((const float2*)wk.p)[v]);
                if (q > 0.0f) f((double)q, b.slot);
            } else {
                const Ball b = wk.wells.balls[w];
                const double weight = well_weight(inside, t);
                const double g = b.conductance * weight / b.weight;
                const double q = g * (((const double*)wk.well_p)[w] - ((const double*)wk.p)[v]);
                if (q > 0.0) f((double)(REAL)q, wk.node_slots[b.node]);
            }
        }
        return;
    }
    if (SINGLE) {
        // The single precision walk's flows (`link_flow_single`), as the sweep's.
        const float2 pv = ((const float2*)wk.p)[v];
        const float2* well_p = (const float2*)wk.well_p;
        for_each_covering_inside(wk.wells, ijk[0], ijk[1], ijk[2], t, every,
                                 [&](u32 w, const Ball& b, u32 inside) {
                                     const float q =
                                         link_flow_single(wk.gw[w], inside, t, well_p[w], pv);
                                     if (q > 0.0f) f((double)q, wk.node_slots[b.node]);
                                 });
        return;
    }
    const double pv = ((const double*)wk.p)[v];
    for_each_covering_ball(wk.wells, ijk[0], ijk[1], ijk[2], t, every,
                           [&](u32 w, const Ball& b, u32, double weight) {
                               const double g = b.conductance * weight / b.weight;
                               const double q = g * (((const double*)wk.well_p)[w] - pv);
                               if (q > 0.0) f((double)(REAL)q, wk.node_slots[b.node]);
                           });
}

// The sums over the row `r` of the box of the well `w` of its links whose flow runs from the
// voxel into the node, walked from the ball (`Arrays::walk`) in the order of the voxels (the
// host plan's links of the row): each segment's flows (in REAL) from -0, the segments' sums in
// their order added to `rq`, and where `ADV` the flows times `next` at their cells' slots to
// `radv`, the CPU's sums. A segment without a link adds its -0, nothing: it is left out. In double
// alone: in single no node walks its balls' rows (the walk holds no voxel's lumen there).
template <bool ADV>
__device__ __forceinline__ void walked_row(const Arrays& a, u32 w, u32 r, const REAL* next,
                                           double& rq, double& radv) {
    const Walk& wk = *a.walk;
    const Ball b = wk.wells.balls[w];
    const u64 nx = a.dims[0];
    double sq = -0.0, sadv = -0.0;
    u64 segment = ~0ull;
    const double pn = ((const double*)wk.well_p)[w];
    for_each_link_of_row(wk.wells, b, r, LumenSamples{wk.lumen}, [](u64) { return true; },
                         [&](u64 v, double g) {
                             const double q = g * (pn - ((const double*)wk.p)[v]);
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

// The new value of the cell in slot `s` of the value `uc`, storage `storage`, out-flows `q_out`
// and sums `adv` and `dif` at the step `h`, written to `next`: the CPU's `uc + h (adv + dif -
// q_out uc) / (S + h q_out)`, 0 below 0. Without a volume source `q_out` is the sum of the
// in-flows `q_in`.
__device__ __forceinline__ void finish(u64 s, REAL uc, double storage, double q_out, double adv,
                                       double dif, double h, REAL* next) {
    const double ucd = (double)uc;
    double increment = h * (adv + dif - q_out * ucd);
    const double den = storage + h * q_out;
    double value = ucd + increment / den;
    if (value < 0.0) value = 0.0;
    next[s] = (REAL)value;
}

// How a sweep's tissue cell comes by the in-flows of its well links (from their nodes), which it
// sums first ("links first"): none (no wells, or a field not advected), walked or read from the
// compact table by the cell itself (`walked_links`, the one chain with the trees in it), or summed
// in the pass before the tissue's wavefronts (`LinksIn`, the trees apart).
constexpr int IN_NONE = 0, IN_CELL = 1, IN_SUMMED = 2;

// The flags of the well links of the group of LINK_GROUP slots of the slot `s` (`link_flags_of`,
// two bits per group, 16 groups a word): LINK_IN where a link flows from its node into one of the
// group's cells, LINK_OUT where one flows out of one. A group, not a cell: 2 bits per 32 cells
// keep the bins' limit of 64 bytes per voxel, and the cells of a group, side by side in their
// wavefront's Morton order, mostly lie in the same balls or in none.
constexpr u32 LINK_IN = 1u, LINK_OUT = 2u, LINK_GROUP = 32;
__device__ __forceinline__ u32 link_bits_of(const u32* bits, u64 s) {
    const u64 g = s / LINK_GROUP;
    return (bits[g / 16] >> (2 * (g % 16))) & 3u;
}

// The new value of the tissue cell in slot `s` of the voxel `v` and the tissue fraction `ts`, its
// flows taken where `ADVECT` (a field that is not advected has none), its out-flows `q_out` its
// in-flows and its volume source where the flows have one (the CPU's `q_in + Q_c`; `q_in` itself
// without, the same operations as before sources). Its sums start from its well links' in-flows
// (links first, the CPU's `link_in_flow`): summed here where `IN` is IN_CELL, read from `summed`
// (the pass before the tissue's, `links_before`) where IN_SUMMED. Every load of the cell's faces
// is issued first, unconditionally and side by side (a load behind a branch waits for the loads
// the branch tests): a wavefront's time is the latency of its chain of dependent loads, and so
// (its word and voxel read side by side before) the cell's values and neighbours' slots come in
// one round, and its faces, values and neighbours' values in the next. A face to no tissue cell
// reads the cell's own slot, unused.
template <bool ADVECT, int IN>
__device__ void tissue_cell(const Arrays& a, u64 s, u32 v, float ts, const Around& around, double h,
                            const REAL* u, REAL* next, const double2* summed) {
    const u64 C = a.cells;
    const REAL uc = u[s];
    const bool sourced = ADVECT && a.source_voxels != nullptr;
    const REAL source =
        sourced ? volume_source(a.source_voxels, a.source_rate, a.volume, v, ts) : (REAL)0;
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
    // The well links first, in the order of the wells, from 0: the pass's sums, or the cell's.
    double2 in = make_double2(0.0, 0.0);
    if constexpr (ADVECT && IN == IN_SUMMED) {
        if (summed != nullptr) in = *summed;
    }
    double q_in = in.x, adv = in.y, dif = 0;
    if constexpr (ADVECT && IN == IN_CELL) {
        if (a.walk != nullptr) {
            walked_links(a, s, v, ts, [&](double ql, u32 slot) {
                q_in += ql;
                adv += ql * (double)next[slot];
            });
        }
    }
    // The tissue faces, in the order of the row; the bead links after them.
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
    finish(s, uc, tissue_storage(a, ts), q_out, adv, dif, h, next);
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
    const double storage = a.node_storage[n];
    if (ADVECT) {
        node_inflows(a, n, false, next, q_in, adv);
        node_inflows(a, n, true, next, q_in, adv);
    }
    finish(s, uc, storage, q_in, adv, 0.0, h, next);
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

// The rows of the task `t` (`task`) by the warp of `lane`: the sums of its 32 rows (a lane per
// row: each segment's links along it in their order, the segments' sums in theirs) in their tree,
// written to the task's sums. Whether the warp's task is the last of its node's to finish, the
// same in every lane: that warp then reads every task's sums of the node.
__device__ bool ball_rows(const Arrays& a, const BallTask& task, u64 t, u32 lane,
                          const REAL* next) {
    const u32 rows = a.well_rows[task.well];
    const u32 r = task.chunk * 32 + lane;
    // A row past the box's last adds nothing to the tree: -0.0, the identity.
    double rq = -0.0, radv = -0.0;
    if (r < rows) walked_row<true>(a, task.well, r, next, rq, radv);
    lane_tree(lane, rq, radv);
    u32 last = 0;
    if (lane == 0) {
        double* sums = (double*)a.task_sums;
        sums[2 * t] = rq;
        sums[2 * t + 1] = radv;
        // The sums before the count: the warp that counts last reads every task's.
        __threadfence();
        last = atomicAdd(&a.ball_done[task.ball], 1u) == task.count - 1;
    }
    if (!__shfl_sync(FULL, last, 0)) return false;
    __threadfence();
    return true;
}

// The in-flows into the node `n` from each of its wells' balls, by the warp of the node's task
// `task` that finished last (`ball_rows`): each well's tasks' sums in their tree (a 32-row block
// each, 32 at a time, in a `TreeStack` of `stack` and `blocks`), `f(w, q, adv)` with each well and
// its sums by lane 0, in the order of the node's wells; the node's counter of its tasks set to 0
// for the next step.
template <typename F>
__device__ void ball_wells(const Arrays& a, const BallTask& task, u64 n, u32 lane, double* stack,
                           u32* blocks, F f) {
    u64 at = task.first;
    const u32 wells_end = a.node_well_start[n + 1];
    for (u32 i = a.node_well_start[n]; i < wells_end; ++i) {
        const u32 w = a.node_wells[i];
        const u32 chunks = (a.well_rows[w] + 31) / 32;
        TreeStack<2> tree{stack, blocks, 0};
        for (u32 c = 0; c < chunks; c += 32) {
            // A chunk past the box's last adds nothing to the tree: -0.0, the identity.
            double cq = -0.0, cadv = -0.0;
            if (c + lane < chunks) {
                // Past the L1 cache, which may hold an earlier step's.
                const double* sums = (const double*)a.task_sums;
                cq = __ldcg(&sums[2 * (at + c + lane)]);
                cadv = __ldcg(&sums[2 * (at + c + lane) + 1]);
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
            f(w, well[0], well[1]);
        }
        __syncwarp();
        at += chunks;
    }
    if (lane == 0) a.ball_done[task.ball] = 0;
}

// The task `t` by the warp of `lane` in the one chain with the trees in it: its rows
// (`ball_rows`); then, by the warp of the node's task that finishes last, the node: its
// in-flowing edges, each well's in-flows from its ball (`ball_wells`), and its roots, as the CPU's
// sweep sums them.
__device__ void ball_task(const Arrays& a, u64 t, u32 lane, double h, const REAL* u, REAL* next,
                          double* stack, u32* blocks) {
    const BallTask task = a.tasks[t];
    if (!ball_rows(a, task, t, lane, next)) return;
    const u64 s = task.slot, n = a.word[s] & ~(NODE | BALL);
    double q_in = 0, adv = 0;
    if (lane == 0) node_inflows(a, n, false, next, q_in, adv);
    ball_wells(a, task, n, lane, stack, blocks, [&](u32, double q, double qu) {
        q_in += q;
        adv += qu;
    });
    if (lane != 0) return;
    node_inflows(a, n, true, next, q_in, adv);
    finish(s, u[s], a.node_storage[n], q_in, adv, 0.0, h, next);
}

// The new value of the node `n` in slot `s` whose balls flow into it, with the trees apart: its
// in-flowing edges, each of its wells' in-flows from its ball as the pass after the tissue summed
// them (`balls_after`, two doubles per well in `ball_in`), and its roots, as the CPU's sweep sums
// them ([`ball_task`]'s bits).
__device__ void node_balls(const Arrays& a, u64 s, u64 n, double h, const REAL* u, REAL* next,
                           const double2* ball_in) {
    double q_in = 0, adv = 0;
    node_inflows(a, n, false, next, q_in, adv);
    const u32 wells_end = a.node_well_start[n + 1];
    for (u32 i = a.node_well_start[n]; i < wells_end; ++i) {
        const double2 well = ball_in[a.node_wells[i]];
        q_in += well.x;
        adv += well.y;
    }
    node_inflows(a, n, true, next, q_in, adv);
    finish(s, u[s], a.node_storage[n], q_in, adv, 0.0, h, next);
}

// --- Single precision: the amounts in fixed point. ---
//
// In single precision a step computes in float alone (no double precision on its path) and keeps
// each cell's amount `A_c` in i64 fixed point, a unit `2^-e` mM um^3 with `e` fixed per field
// (the host's `transport::gpu::fixed_scale`). Every amount the step moves is an integer `rint(k
// x)` of a float `x` (a flow times a value, or a diffusive conductance times a difference of
// values) and `k = h 2^e`, computed by the two cells it moves between from the same float
// operands, so the one's gain is the other's loss to the unit, and the balance closes exactly:
//
// - a cell's sum `num = A_c + sum_in a_f + sum_dif a_f` over its in-flows (each `a_f = rint(k q_f
//   v_f)`, `q_f v_f` the float product its `adv` adds) and its diffusive faces (`a_f = rint(k D_f
//   (w_f - u_c))`, antisymmetric: the other cell's is its negative to the bit);
// - its new value in float by the CPU's increment form, the remainder `A_c - rint(2^e S u_c)` of
//   its amount over its storage times its value added to the increment, so a cell's value
//   follows its amount (no rounding of a value is lost) and a constant field keeps its bits; a
//   node's increment wholly in integers, `num - rint(2^e S u_c) - sum_in rint(k q_f u_c)`, of the
//   sum of its in-flows the build holds (`node_fixed`), so no node sums its links in float;
// - its new amount `num - sum_out a_f + rint(k d_c u_c')`: the amounts its out-flows carry at its
//   new value and its continuity residual's, which joins the continuity amount. A tissue cell
//   subtracts those of its tissue faces and of its links into their nodes, whose amounts it adds
//   to the nodes' (`book_link_out`); the
//   amounts of the other out-flows (into a tissue cell from a node's link, a node's edges, the
//   boundary faces) the cell downwind subtracts (`take_from`, an integer atomic: the integers'
//   sum has no order), once the cell upwind has written its own in an earlier launch.
//
// The step's buffer in single precision: `h` and `k` as floats, the addresses of the values at
// the step's start and end, `2^e` and `2^-e`, a tissue cell's storage per tissue fraction and its
// volume source per tissue fraction as floats, then the boundaries' inflow at the step's start
// and end as floats (the host's `transport::gpu::step_words`).

// The words of the step's buffer before the boundaries' inflows.
constexpr u32 STEP_HEAD = SINGLE ? 5 : 3;

// The slots of the continuity's amounts in single precision, each an i64 that a warp's sum is
// added to (`book_warp`): spread so the warps' integer atomics do not wait on each other. A slot
// holds a step's amounts (at most 2^61 units in all, the scale's bound), and the end of each step
// folds it into its total, an i128 after the slots (`fold_slots`), so no run is long enough to
// wrap it. The cells' exchange keeps its slots and totals alike.
constexpr u32 CONTINUITY_SLOTS = 1024;

// The word after the continuity's slots and totals in single precision, set to 1 where an integer
// of the fixed point leaves its range (`FIXED_RANGE`), never cleared: the host reads it at every
// stop of a run and fails the run (`transport::gpu::OVERFLOW_WORD`). A sweep cut into parts over
// several cards has a word on each: it must read every card's, and clear (or not count) the words
// its passes set on the values they guessed across a cut, which the last pass replaces.
constexpr u32 OVERFLOW_WORD = 3 * CONTINUITY_SLOTS;

// The range of the fixed point's integers: the scale keeps every amount, sum and step's amount
// within 2^61 (`fixed_scale`), so one at 2^62 or past it in magnitude means a concentration far
// past the scale's `c_max` (the cells feed a field beyond it), on its way to wrapping an i64 or to
// saturating `__float2ll_rn` (whose 0x8000000000000000 both cells of an amount would book alike,
// the balance closing on wrong values).
constexpr long long FIXED_RANGE = 1ll << 62;

// The constants of a step in single precision, from the step's buffer, and the thread's record of
// the fixed point's range.
struct Fixed {
    float h;          // the step in s
    float k;          // h 2^e: a float amount `x` moves `rint(k x)` units
    float two_e;      // 2^e
    float inv_two_e;  // 2^-e
    float sv;         // a tissue cell's storage per tissue fraction, porosity volume
    float src;        // a tissue cell's volume source per tissue fraction, rate volume
    // The thread's checks of the range, in registers, branch-free, which the kernel turns into the
    // overflow word once, at its end (`flag_range`): a store to the word at each check took the
    // step on set 1000 trees at 100 um from 111.6 ms to 149.6.
    u32 most;  // the largest bits of a checked float product's magnitude (`bound`; NaN above all)
    u32 high;  // the OR of the checked amounts' high words, offset by 2^62's (`check_range`)
};

// The low and the high float of the word `w`.
__device__ __forceinline__ float low_float(u64 w) { return __uint_as_float((u32)w); }
__device__ __forceinline__ float high_float(u64 w) { return __uint_as_float((u32)(w >> 32)); }

// The step's constants in single precision.
__device__ __forceinline__ Fixed fixed_of(const Arrays& a) {
    const u64 w0 = a.step[0], w3 = a.step[3], w4 = a.step[4];
    return {low_float(w0),  high_float(w0), low_float(w3),
            high_float(w3), low_float(w4),  high_float(w4), 0u, 0u};
}

// The boundary `b`'s inflow concentration at the step's start and at its end in single precision.
__device__ __forceinline__ float inflow_start_f(const Arrays& a, u32 b) {
    return low_float(a.step[STEP_HEAD + b]);
}
__device__ __forceinline__ float inflow_end_f(const Arrays& a, u32 b) {
    return low_float(a.step[STEP_HEAD + a.boundaries + b]);
}

// The product `v k` in float checked: `x.most` raised to its magnitude's bits, which order as the
// magnitudes do (a NaN's above every number's), so the product is within `FIXED_RANGE` (and
// finite) where `x.most` stays below the bits of 2^62 (`flag_range`).
__device__ __forceinline__ float bound(Fixed& x, float v, float k) {
    const float y = v * k;
    x.most = max(x.most, __float_as_uint(y) & 0x7fffffffu);
    return y;
}

// The units of the float amount `v` at the scale `k`: `rint(k v)`, the product in float rounded
// to the nearest integer, ties to even, checked (`bound`): `__float2ll_rn` would saturate one
// not within `FIXED_RANGE`.
__device__ __forceinline__ long long units(Fixed& x, float v, float k) {
    return __float2ll_rn(bound(x, v, k));
}

// `units` unchecked, for a product checked where another thread computes it (`tissue_fixed`'s
// out-flows).
__device__ __forceinline__ long long units_unchecked(float v, float k) {
    return __float2ll_rn(v * k);
}

// Whether the integer `n` of the fixed point is within `FIXED_RANGE` in magnitude.
__device__ __forceinline__ bool in_range(long long n) {
    return (unsigned long long)n + (unsigned long long)FIXED_RANGE <
           2ull * (unsigned long long)FIXED_RANGE;
}

// `s + n` in two's complement, `wrapped` set where the sum wraps past the i64's range.
__device__ __forceinline__ long long add_checked(long long s, long long n, bool& wrapped) {
    const long long r = (long long)((unsigned long long)s + (unsigned long long)n);
    wrapped |= ((s ^ r) & (n ^ r)) < 0;
    return r;
}

// The amount `n` checked: `x.high` takes the high word of `n + 2^62`, whose bit 31 is set where
// `n` is not within `FIXED_RANGE` (`in_range`; the low word of 2^62 is 0, so no carry enters it).
__device__ __forceinline__ void check_range(Fixed& x, long long n) {
    x.high |= (u32)(((unsigned long long)n + (unsigned long long)FIXED_RANGE) >> 32);
}

// Whether a check of the thread failed: a checked product of 2^62 or more in magnitude (or not a
// number), or a checked amount not within `FIXED_RANGE`.
__device__ __forceinline__ bool range_failed(const Fixed& x) {
    return x.most >= __float_as_uint((float)FIXED_RANGE) || (x.high >> 31) != 0;
}

// The overflow word set where a check of the thread failed (`range_failed`): once, at the end of a
// kernel, after its last check.
__device__ __forceinline__ void flag_range(const Arrays& a, const Fixed& x) {
    if (range_failed(x)) ((u64*)a.continuity)[OVERFLOW_WORD] = 1;
}

// Takes `units` from the amount of the slot `s` (an integer atomic, whose sum has no order).
__device__ __forceinline__ void take_from(const Arrays& a, u64 s, long long units) {
    atomicAdd((unsigned long long*)&a.amount[s], (unsigned long long)(-units));
}

// Adds the `x` of every lane of the warp (all present) to the slot of the warp among `slots`
// (CONTINUITY_SLOTS of them), by lane 0: an integer atomic, whose sum has no order.
__device__ __forceinline__ void book_warp(long long x, long long* slots) {
    for (u32 off = 16; off > 0; off >>= 1) x += __shfl_down_sync(FULL, x, off);
    if (threadIdx.x % 32 == 0 && x != 0) {
        const u64 warp = ((u64)blockIdx.x * blockDim.x + threadIdx.x) / 32;
        atomicAdd((unsigned long long*)&slots[warp % CONTINUITY_SLOTS], (unsigned long long)x);
    }
}

// The volume source of the tissue cell of the voxel `v` of the tissue fraction `t` in single
// precision: `src t` in float where the voxel's bit is set, else 0 (the double's
// `volume_source`, rounded otherwise: the sweep's own, booked like any other flow).
__device__ __forceinline__ float volume_source_f(const u64* voxels, float src, u64 v, float t) {
    const bool on = (voxels[v / 64] >> (v % 64)) & 1;
    return on ? src * t : 0.0f;
}

// The new value in float of a cell of the value `uc`, amount `amount` and storage `storage` with
// the out-flows `q_out` and the sums `adv` and `dif`: `uc + (h (adv + dif - q_out uc) + r) / (S
// + h q_out)`, 0 below 0, `r = (A_c - rint(2^e S uc)) 2^-e` the remainder of its amount over its
// storage times its value.
__device__ __forceinline__ float new_value_fixed(Fixed& x, float uc, long long amount,
                                                 float storage, float q_out, float adv,
                                                 float dif) {
    const long long held = units(x, storage * uc, x.two_e);
    const float r = (float)(amount - held) * x.inv_two_e;
    float increment = x.h * ((adv + dif) - q_out * uc);
    increment = increment + r;
    const float den = storage + x.h * q_out;
    const float value = uc + increment / den;
    return value < 0.0f ? 0.0f : value;
}

// The most out-flows of a tissue cell into its balls' nodes that the walk of the bins keeps while
// it walks them (a cell with more walks them again once its value is known), and the balls of a
// bin that the single precision walk takes at a time, their loads issued side by side: the Rust
// `transport::gpu::WALKED_OUT` and `WALK_BATCH` (0 kept under the tests'
// `testing::rewalk_every_out_link`), given as options with the measurements that chose them.
#if !defined(SWEEP_WALKED_OUT) || !defined(SWEEP_WALK_BATCH) || !defined(SWEEP_TABLE_BATCH)
#error "the engine defines SWEEP_WALKED_OUT, SWEEP_WALK_BATCH and SWEEP_TABLE_BATCH"
#endif
constexpr int WALKED_OUT = SWEEP_WALKED_OUT;
constexpr u32 WALK_BATCH = SWEEP_WALK_BATCH;

// The bin of the voxel (i, j, k) (`bin_of`) and the voxel's centre in voxels from the bin's lower
// corner, at which the walk tests the bin's balls' samples (`walk_inside`): one computation for
// the walk (`walk_covering`) and the passes (`PassLinks`), whose single precision bits its floats
// feed.
struct BinCentre {
    u64 bin;
    float x, y, z;
};
__device__ __forceinline__ BinCentre bin_centre(const Wells& wells, u32 i, u32 j, u32 k) {
    const u32 e = wells.edge;
    return {bin_of(wells, i, j, k), (float)(i % e) + 0.5f, (float)(j % e) + 0.5f,
            (float)(k % e) + 0.5f};
}

// Calls `f(w, slot, ql)` with the well, its node's slot and the flow of the link from the node
// into the voxel (i, j, k) of the tissue fraction `t` and the pressure `pv` of each link of the
// voxel in single precision (`link_flow_single`; 0 left out), the wells in their order
// (`for_each_covering_inside`), WALK_BATCH balls of the bin at a time, each read from the bins'
// own copy (`Walk::balls`) in one load.
template <typename F>
__device__ __forceinline__ void walk_covering(const Walk& wk, u32 i, u32 j, u32 k, float t,
                                              float2 pv, F f) {
    const Wells& wells = wk.wells;
    if (wells.count == 0 || !(t > 0.0f)) return;
    const BinCentre c = bin_centre(wells, i, j, k);
    const u64 end = wells.bin_offsets[c.bin + 1];
    for (u64 at = wells.bin_offsets[c.bin]; at < end; at += WALK_BATCH) {
        WalkBall b[WALK_BATCH];
        u32 inside[WALK_BATCH];
#pragma unroll
        for (u32 q = 0; q < WALK_BATCH; ++q) {
            if (at + q < end) b[q] = wk.balls[at + q];
        }
#pragma unroll
        for (u32 q = 0; q < WALK_BATCH; ++q) {
            inside[q] = at + q < end ? walk_inside(wells, b[q], c.x, c.y, c.z, i, j, k,
                                                   wk.inner2, wk.outer2)
                                     : 0u;
        }
#pragma unroll
        for (u32 q = 0; q < WALK_BATCH; ++q) {
            if (inside[q] == 0) continue;
            const float ql = link_flow_single(b[q].gw, inside[q], t, b[q].p, pv);
            if (ql != 0.0f) f(b[q].ball, b[q].slot, ql);
        }
    }
}

// The links of a tissue cell that the single precision sweep takes from the compact table at a
// time, their entries' and then their balls' loads issued side by side: the Rust
// `transport::gpu::TABLE_BATCH`.
constexpr u32 TABLE_BATCH = SWEEP_TABLE_BATCH;

// Calls `f(w, slot, ql, n)` with the well, its node's slot, the flow of the link from the node
// into the tissue cell of the tissue fraction `t` and the pressure `pv` and the node of each link
// `begin..end` of the cell in single precision, read from the compact table (`Walk::link_start`;
// `link_flow_single`, 0 left out), the wells in their order, TABLE_BATCH links at a time, each
// ball read from its copy for the table (`Walk::table_balls`) in one load.
template <typename F>
__device__ __forceinline__ void table_covering(const Walk& wk, u64 begin, u64 end, float t,
                                               float2 pv, F f) {
    if (!(t > 0.0f)) return;
    for (u64 at = begin; at < end; at += TABLE_BATCH) {
        u32 entry[TABLE_BATCH];
        TableBall b[TABLE_BATCH];
#pragma unroll
        for (u32 q = 0; q < TABLE_BATCH; ++q) {
            entry[q] = at + q < end ? wk.link_entry[at + q] : 0u;
        }
#pragma unroll
        for (u32 q = 0; q < TABLE_BATCH; ++q) {
            if (at + q < end) b[q] = wk.table_balls[link_well(entry[q])];
        }
#pragma unroll
        for (u32 q = 0; q < TABLE_BATCH; ++q) {
            if (at + q >= end) continue;
            const float ql = link_flow_single(b[q].gw, link_inside(entry[q]), t, b[q].p, pv);
            if (ql != 0.0f) f(link_well(entry[q]), b[q].slot, ql, b[q].node);
        }
    }
}

// The ways a single precision sweep comes by the well links of a tissue cell: none (no wells),
// walked from the bins of the balls (`walk_covering`), read from the compact table
// (`table_covering`), or summed by the passes before and after the tissue's wavefronts (the trees
// apart: `links_before`, `links_after`).
constexpr int NO_LINKS = 0, BINS = 1, TABLE = 2, SUMMED = 3;

// Calls `f(w, slot, ql, n)` with the links of the tissue cell in slot `s` of the voxel (i, j, k),
// as `walk_covering` (`n` NONE: the node is the ball's) or `table_covering` gives them, by
// `LINKS`.
template <int LINKS, typename F>
__device__ __forceinline__ void covering_single(const Walk& wk, u64 s, u32 i, u32 j, u32 k,
                                                float t, float2 pv, F f) {
    if constexpr (LINKS == TABLE) {
        table_covering(wk, wk.link_start[s], wk.link_start[s + 1], t, pv, f);
    } else {
        walk_covering(wk, i, j, k, t, pv, [&](u32 w, u32 slot, float ql) { f(w, slot, ql, NONE); });
    }
}

// Calls `f(w, slot, ql, n)` with the links of the tissue cell in slot `s` of the voxel `ijk`, of
// the tissue fraction `t` and the pressure `pv`: by `LINKS` its links `table..table_end` of the
// compact table (`table_covering`), or those the walk of the bins finds (`covering_single`).
template <int LINKS, typename F>
__device__ __forceinline__ void cell_links(const Walk& wk, u64 s, u64 table, u64 table_end,
                                           const u32 (&ijk)[3], float t, float2 pv, F f) {
    if constexpr (LINKS == TABLE) {
        table_covering(wk, table, table_end, t, pv, f);
    } else {
        covering_single<LINKS>(wk, s, ijk[0], ijk[1], ijk[2], t, pv, f);
    }
}

// The units an in-flow of the flow `q` (positive) from the value `w` upwind brings a node of the
// value `un` at the step's start in single precision: `moved`, `rint(k q w)`, which its amount
// takes, and `even`, `rint(k q un)`, which the flow would carry at the node's own value (its
// share of the node's even amount, `node_fixed`). Every in-flow of a node books this pair, its
// edges' and roots' (`node_inflows_fixed`) and its links' (`book_link_out`): one definition.
struct InUnits {
    long long moved, even;
};
__device__ __forceinline__ InUnits in_units(Fixed& x, float q, float w, float un) {
    return {units(x, q * w, x.k), units(x, q * un, x.k)};
}

// Books a link of the flow `flow` (positive) from a tissue cell of the new value `value` into the
// node `n` in slot `slot` of the value `un` at the step's start in single precision (`in_units`):
// its units added to the node's amount and returned (the cell takes them from its own), and their
// even part added to the node's even amount (integer atomics, whose sums have no order).
__device__ __forceinline__ long long book_link_out(const Arrays& a, Fixed& x, float flow,
                                                   float value, u32 n, u32 slot, float un) {
    const InUnits in = in_units(x, flow, value, un);
    atomicAdd((unsigned long long*)&a.amount[slot], (unsigned long long)in.moved);
    atomicAdd((unsigned long long*)&a.node_even[n], (unsigned long long)in.even);
    return in.moved;
}

// The in-flows of a tissue cell from the nodes of its well links in single precision, as the pass
// before the tissue's wavefronts sums them (`links_before`, the trees apart) and the cell's sums
// start from them (links first): `q` and `q u'` in float from 0 in the order of the wells, and
// the units they carry in, which the cell's amount takes from the nodes'. The Rust emulation's
// `LinksIn`. 16 bytes a cell (the cell's amount cannot take the units in the pass: its new value
// is found from its amount at the step's start).
struct __align__(16) LinksIn {
    float q;
    float adv;
    long long units;
};
static_assert(sizeof(LinksIn) == 16, "the sums of a cell's links in single, 16 bytes");

// The new value and amount of the tissue cell in slot `s` of the voxel `v` and the tissue fraction
// `ts` in single precision, its flows taken where `ADVECT` (above): its value to `next`, its amount
// to `amount`; returns its continuity's amount. Its loads as `tissue_cell`'s. Its sums start from
// its well links' in-flows (links first, the emulation's `Fixed::links_in`): where `LINKS` is
// SUMMED (the trees apart) read from `summed`, which the pass before the tissue's wavefronts summed
// (`links_before`), its links out booked by the pass after them (`links_after`); where BINS or
// TABLE (the one chain with the trees in it) walked from the wells' balls or read from the compact
// table by the cell itself, each its own kernel (`wavefront_walked` and `wavefront_table`: in one
// kernel with main's stored links the walk's code and registers took their step on set 10 trees
// at 200 um from 22.2 ms to 26.1), the cell then booking its links out into their nodes
// (`book_link_out`). Each node's amounts are the cells' sum (no node walks its balls).
template <bool ADVECT, int LINKS = NO_LINKS>
__device__ long long tissue_fixed(const Arrays& a, Fixed& x, u64 s, u32 v, float ts,
                                  const Around& around, const float* u, float* next,
                                  const LinksIn* summed = nullptr) {
    const u64 C = a.cells;
    const float uc = u[s];
    const long long amount = a.amount[s];
    const float residual = ADVECT ? a.residual[s] : 0.0f;
    const bool sourced = ADVECT && a.source_voxels != nullptr;
    const float source = sourced ? volume_source_f(a.source_voxels, x.src, v, ts) : 0.0f;
    // The cell's links' start and end in the compact table, loaded with the faces'. Its voxel's
    // pressure is not loaded here: loading it with the faces took a step of 121.8 ms against 118.6
    // (8 links at a time, none kept, nothing fetched).
    u64 table = 0, table_end = 0;
    float2 pv = make_float2(0.0f, 0.0f);
    if constexpr (ADVECT && LINKS == TABLE) {
        const Walk& wk = *a.walk;
        table = wk.link_start[s];
        table_end = wk.link_start[s + 1];
    }
    // The pass's sums, loaded with the faces'.
    LinksIn in = {0.0f, 0.0f, 0};
    if constexpr (ADVECT && LINKS == SUMMED) {
        if (summed != nullptr) in = *summed;
    }
    const u32* nb = around.nb;
    const u32 beads = around.beads, first = around.first;
    float q[6], d[6], un[6], nn[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const bool below = k < 3;
        const int axis = below ? 2 - k : k - 3;
        const u64 other = nb[k] != NONE ? nb[k] : s;
        const u64 lower = below ? other : s;
        q[k] = ADVECT ? a.flow[axis * C + lower] : 0.0f;
        d[k] = a.diffusive[axis * C + lower];
        un[k] = u[other];
        nn[k] = next[other];
    }
    float q_in = in.q, adv = in.adv, dif = 0.0f, carried = 0.0f, below = 0.0f;
    long long num = amount + in.units;
    // The well links first, in the order of the wells: into the cell, the node's amount taken from
    // it; those out of it kept, with their nodes, their slots and the nodes' values at the step's
    // start (loaded while the walk goes on), for their amounts at the cell's new value. Indexed at
    // run time, the kept lists live in the thread's local memory, not in registers
    // (`wavefront_walked`'s frame of 256 bytes). From the compact table the cell keeps none: its
    // links out are read again from the table (in the L1 cache) once its value is known, which
    // saves the registers and the local memory the kept ones take (12 links at a time, nothing
    // fetched: a step of 117.1 ms in place of 121.6 with 12 or 16 kept).
    constexpr bool OWN = LINKS == BINS || LINKS == TABLE;
    constexpr int out_kept = LINKS == BINS ? WALKED_OUT : 0;
    constexpr int out_size = out_kept > 0 ? out_kept : 1;
    float out_flow[out_size], out_u[out_size];
    u32 out_node[out_size], out_slot[out_size];
    int outs = 0;
    u32 ijk[3] = {0, 0, 0};
    if constexpr (ADVECT && OWN) {
        const Walk& wk = *a.walk;
        if constexpr (LINKS == BINS) voxel_ijk(a, v, ijk);
        pv = ((const float2*)wk.p)[v];
        cell_links<LINKS>(wk, s, table, table_end, ijk, ts, pv,
                          [&](u32 w, u32 slot, float ql, u32 n) {
                              if (ql > 0.0f) {
                                  q_in += ql;
                                  const float f = ql * next[slot];
                                  adv += f;
                                  const long long moved = units(x, f, x.k);
                                  num += moved;
                                  take_from(a, slot, moved);
                              } else if (ql < 0.0f) {
                                  if (outs < out_kept) {
                                      out_flow[outs] = -ql;
                                      out_node[outs] = n != NONE ? n : wk.wells.balls[w].node;
                                      out_slot[outs] = slot;
                                      out_u[outs] = u[slot];
                                  }
                                  if (LINKS == TABLE) {
                                      // Read again once the cell's value is known: its node's
                                      // value at the step's start into the L1 cache by then.
                                      asm volatile("prefetch.global.L1 [%0];" ::"l"(u + slot));
                                  }
                                  ++outs;
                              }
                          });
    }
    // The tissue faces, in the order of the row; the bead links after them.
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (nb[k] == NONE) continue;
        if (q[k] == 0.0f && d[k] == 0.0f) continue;
        const float into = k < 3 ? q[k] : -q[k];
        if (into > 0.0f) {
            q_in += into;
            const float f = into * nn[k];
            adv += f;
            carried += fabsf(f);
            num += units_unchecked(f, x.k);
        }
        if (d[k] > 0.0f) {
            const float f = d[k] * (un[k] - uc);
            dif += f;
            num += units_unchecked(f, x.k);
            if (k < 3) below += fabsf(f);
        }
    }
    // The faces' products checked at once, by a sum of their magnitudes: a sum in float of terms
    // at least 0 is at least each of them, as its product with `k` is at least theirs (a rounding
    // is monotonic), and NaN where one is. The in-flows' `f` are summed in `carried` (in magnitude,
    // so the bound holds whatever the values' signs); the diffusion's, `d (un - uc)`, in `below`
    // over the faces below the cell alone: the cell across a face above takes the same product
    // with its sign flipped (the same `d`, the values swapped) and checks it there, so checking
    // the faces above instead (`k >= 3`) would check every face as well. The out-flows' products,
    // each the in-flow of the cell downwind, which checks it, are not checked here.
    //
    // The sum may fail the check earlier than its terms would, never later: it is at most nine
    // times the largest (six in-flows, three diffusions). Within `c_max` the in-flows move at
    // most what `fixed_scale` allows a face (2^60 units: a cell's in-flow is at most the field's)
    // and the diffusion a small share of it, so it fails only far past `c_max`.
    //
    // No input the tests can build fails this check alone: a product past the range takes a
    // cell's amount out of it (`check_range` below, or downwind) unless the saturated integers
    // cancel in pairs, and every chain of such cells ends at a product checked one by one (a
    // boundary face, a well link) or at a value the next step's `held` checks. The check keeps the
    // guarantee local, with no such argument, at one check on the wavefronts' chain in place of up
    // to eighteen (with a check of each the step on set 10 trees at 200 um took 22.8 ms in place
    // of 21.7).
    bound(x, carried + below, x.k);
    // The bead links, in the order of the row: their boundary faces' flows into the cell.
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (!(beads >> k & 1u)) continue;
        const u32 f = bead_link_at(beads, first, k);
        const float qf = ADVECT ? a.bound_flow[f] : 0.0f, df = a.bound_diffusive[f];
        if (qf == 0.0f && df == 0.0f) continue;
        const u32 b = a.bound_of[f];
        if (qf > 0.0f) {
            q_in += qf;
            const float g = qf * inflow_end_f(a, b);
            adv += g;
            num += units(x, g, x.k);
        }
        if (df > 0.0f) {
            const float g = df * (inflow_start_f(a, b) - uc);
            dif += g;
            num += units(x, g, x.k);
        }
    }
    const float q_out = sourced ? q_in + source : q_in;
    const float value = new_value_fixed(x, uc, amount, x.sv * ts, q_out, adv, dif);
    next[s] = value;
    // The amounts the cell's own out-flows carry at its new value: its tissue faces', each the
    // `into` of the cell downwind (`-into` here) times this value as it computes it, the same
    // float product as that cell's in-flow, which it checks (above): unchecked here.
    long long out = 0;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (nb[k] == NONE) continue;
        const float into = k < 3 ? q[k] : -q[k];
        if (into < 0.0f) out += units_unchecked((-into) * value, x.k);
    }
    if constexpr (OWN) {
        if (outs > out_kept) {
            // More links out of the cell than kept: all of them walked again.
            const Walk& wk = *a.walk;
            cell_links<LINKS>(wk, s, table, table_end, ijk, ts, pv,
                              [&](u32 w, u32 slot, float ql, u32 node) {
                                  if (ql < 0.0f) {
                                      const u32 n = node != NONE ? node : wk.wells.balls[w].node;
                                      out += book_link_out(a, x, -ql, value, n, slot, u[slot]);
                                  }
                              });
        } else {
            for (int i = 0; i < outs; ++i) {
                out +=
                    book_link_out(a, x, out_flow[i], value, out_node[i], out_slot[i], out_u[i]);
            }
        }
    }
    const long long continuity = ADVECT ? units(x, residual * value, x.k) : 0;
    const long long after = num - out + continuity;
    // The amount as the step found it (others' integer atomics included) and as it leaves it.
    check_range(x, amount);
    check_range(x, after);
    a.amount[s] = after;
    return continuity;
}

// The in-flows of the node `n` of the value `uc` at the step's start over its edges (`roots`
// false) or its roots (true) in single precision: each one's units added to `num` (an edge's
// taken from its upwind node) and its units at the node's own value to `even`.
__device__ __forceinline__ void node_inflows_fixed(const Arrays& a, Fixed& x, u64 n,
                                                   bool roots, float uc, const float* next,
                                                   long long& num, long long& even) {
    const u32 from = roots ? a.node_split[n] : a.node_start[n];
    const u32 to = roots ? a.node_start[n + 1] : a.node_split[n];
    for (u32 e = from; e < to; ++e) {
        const float q = a.node_flow[e];
        const u32 other = a.node_from[e];
        const InUnits in = in_units(x, q, roots ? inflow_end_f(a, other) : next[other], uc);
        num += in.moved;
        even += in.even;
        if (!roots) take_from(a, other, in.moved);
    }
}

// The new value and amount of the node `n` in slot `s` in single precision (of any node where
// the field is not advected, `ADVECT` false: no in-flows); returns its continuity's amount. Its
// amount holds the amounts of its balls' links already (the cells' upwind), and its even amount
// their units at its value at the step's start (`book_link_out`), read past the L1 cache; its
// edges' and roots' amounts are added here.
// Its new value is the CPU's increment form in integers: `uc + (A - rint(2^e S uc) - E) 2^-e /
// (S + h q_in)` of its amount `A` with every in-flow's, its even amount `E` and the sum of its
// in-flows `q_in` (the build's), 0 below 0: each in-flow adds `rint(k q w) - rint(k q uc)`, its
// share of `h q (w - uc)`, so a node whose in-flows bring its own value keeps its bits, and the
// node needs no sum of its links in float (which only a walk of its balls would give). Its
// out-flows' amounts the cells downwind and the boundary faces take.
template <bool ADVECT>
__device__ long long node_fixed(const Arrays& a, Fixed& x, u64 s, u64 n, const float* u,
                                float* next) {
    const float uc = u[s];
    long long num = __ldcg(&a.amount[s]), even = 0;
    float q_in = 0.0f;
    if (ADVECT) {
        even = __ldcg(&a.node_even[n]);
        if (even != 0) a.node_even[n] = 0;
        q_in = a.node_in_flow[n];
        node_inflows_fixed(a, x, n, false, uc, next, num, even);
        node_inflows_fixed(a, x, n, true, uc, next, num, even);
    }
    const float storage = a.node_storage[n];
    const long long held = units(x, storage * uc, x.two_e);
    const float increment = (float)(num - held - even) * x.inv_two_e;
    const float den = storage + x.h * q_in;
    float value = uc + increment / den;
    if (value < 0.0f) value = 0.0f;
    next[s] = value;
    const long long continuity = ADVECT ? units(x, a.residual[s] * value, x.k) : 0;
    // The node's amount with its links' (the integer atomics of the cells) and its in-flows', its
    // even amount, and the amount it leaves.
    check_range(x, num);
    check_range(x, even);
    check_range(x, num + continuity);
    a.amount[s] = num + continuity;
    return continuity;
}

// The cells of a wavefront in single precision: the slots `start..start + cells` a thread each
// (from thread 0), then the next wavefront's cells `next_start..next_start + next_cells` staged
// into `stage_out` a thread each, from the first thread past `task_threads`, where it has at most
// `stage_stride` (`stage_cell`; none, `next_cells` 0, else). The cells read their neighbours from
// `stage_in` where the last launch staged them, else through the voxels' map. The cells' new
// amounts too (`tissue_fixed`), every warp's lanes together to the end, where the warp books their
// continuity's amounts (`book_warp`); the well links walked from the bins or read from the compact
// table by `LINKS`, or summed before (SUMMED: a tissue cell's at `summed[s - summed_first]`, none
// where `summed` is none), each node's amounts its cells'.
template <int LINKS>
__device__ __forceinline__ void wavefront_fixed(const Arrays& a, u32 start, u32 cells,
                                                const u32* stage_in, u32* stage_out,
                                                u32 stage_stride, u32 next_start, u32 next_cells,
                                                u32 t, u32 task_threads,
                                                const LinksIn* summed = nullptr,
                                                u64 summed_first = 0,
                                                const u32* link_bits = nullptr) {
    Fixed x = fixed_of(a);
    const float* u = (const float*)a.step[1];
    float* next = (float*)a.step[2];
    if (t >= task_threads) {
        const u32 i = t - task_threads;
        if (i < next_cells) stage_cell(a, (u64)next_start + i, i, stage_out, stage_stride);
        return;
    }
    long long continuity = 0;
    if (t < cells) {
        const u64 s = start + t;
        // As double's: the word and the voxel side by side, the voxel's load held.
        const u32 w = a.word[s], v = a.voxel[s];
        // With the passes' sums, whether the cell has any: loaded with the word.
        const u32 bits = summed != nullptr ? link_bits_of(link_bits, s) : 0u;
        asm volatile("" : : "r"(v));
        const bool staged = stage_in != nullptr;
        if (!(w & NODE)) {
            // With wells a tissue cell's links are in its part's sums: one launched without
            // them would sweep on without its links, its balance still closed.
            if (LINKS == SUMMED && summed == nullptr && a.walk != nullptr) __trap();
            const Around around =
                staged ? staged_of(a, stage_in, t, stage_stride) : around_of(a, v, w);
            const LinksIn* in = (bits & LINK_IN) ? summed + (s - summed_first) : nullptr;
            continuity =
                tissue_fixed<true, LINKS>(a, x, s, v, slot_tissue(w), around, u, next, in);
        } else {
            // A ball's node takes its links' amounts from the cells upwind.
            continuity = node_fixed<true>(a, x, s, w & ~(NODE | BALL), u, next);
        }
    }
    flag_range(a, x);
    book_warp(continuity, (long long*)a.continuity);
}

// The cells of a wavefront of the sweep with the trees apart, and of any sweep without wells: the
// slots `start..start + cells` a thread each (from thread 0), then the next wavefront's cells
// staged (`stage_cell`, as `wavefront_fixed`'s). No cell walks a well link: a tissue cell's sums
// start from its links' in-flows that the pass before the tissue's wavefronts summed
// (`links_before_*`) at `summed[s - summed_first]` where the flags of its group in `link_bits` say
// a cell of the group has a link in (none where `summed` is none: no wells, or a wavefront of the
// trees; a tissue cell launched with wells but no sums traps), its links out booked by the pass
// after them (`links_after_*`, single);
// a node whose balls flow into it takes its balls' in-flows that the pass after the tissue summed
// (`balls_after`, double). Without the links' code and registers the chain of the tissue's
// wavefronts runs at the latency of the faces' loads alone.
extern "C" __global__ void __launch_bounds__(WAVEFRONT_THREADS)
    wavefront(const Arrays a, u32 start, u32 cells, const u32* stage_in, u32* stage_out,
              u32 stage_stride, u32 next_start, u32 next_cells, const void* summed,
              u64 summed_first, const u32* link_bits) {
    const u32 t = blockIdx.x * WAVEFRONT_THREADS + threadIdx.x;
    const u32 cell_threads = (cells + 31) / 32 * 32;
    if constexpr (SINGLE) {
        wavefront_fixed<SUMMED>(a, start, cells, stage_in, stage_out, stage_stride, next_start,
                                next_cells, t, cell_threads, (const LinksIn*)summed,
                                summed_first, link_bits);
    } else {
        if (t >= cell_threads) {
            const u32 i = t - cell_threads;
            if (i < next_cells) stage_cell(a, (u64)next_start + i, i, stage_out, stage_stride);
            return;
        }
        if (t >= cells) return;
        const double h = step_h(a);
        const REAL* u = step_u(a);
        REAL* next = step_next(a);
        const u64 s = start + t;
        // As `wavefront_chain`'s: the word and the voxel side by side, the voxel's load held.
        const u32 w = a.word[s], v = a.voxel[s];
        const u32 bits = summed != nullptr ? link_bits_of(link_bits, s) : 0u;
        asm volatile("" : : "r"(v));
        if (!(w & NODE)) {
            // As single's: with wells no tissue cell is launched without its part's sums.
            if (summed == nullptr && a.walk != nullptr) __trap();
            const Around around =
                stage_in != nullptr ? staged_of(a, stage_in, t, stage_stride) : around_of(a, v, w);
            const double2* in =
                (bits & LINK_IN) ? (const double2*)summed + (s - summed_first) : nullptr;
            tissue_cell<true, IN_SUMMED>(a, s, v, slot_tissue(w), around, h, u, next, in);
        } else if (w & BALL) {
            node_balls(a, s, w & ~(NODE | BALL), h, u, next, (const double2*)a.ball_in);
        } else {
            node_cell<true>(a, s, w & ~NODE, h, u, next);
        }
    }
}

// The threads of the block of `tree_wavefronts`: the Rust `transport::gpu::TREE_THREADS`.
constexpr u32 TREE_THREADS = 256;

// The first slots of up to TREE_FRONTS wavefronts of the trees and the end of the last: the Rust
// `transport::gpu::TreeFrontsArg`.
struct TreeFronts {
    u32 start[TREE_FRONTS + 1];
};
static_assert(sizeof(TreeFronts) == (TREE_FRONTS + 1) * 4, "the Rust TreeFrontsArg");

// The wavefronts `0..count` of `fronts` of a phase of the trees with the trees apart (the inflow
// trees' before the tissue's wavefronts, the draining trees' after them), one after the other in
// one block: each wavefront's nodes a thread each (TREE_THREADS apart), the block synchronised
// between wavefronts, which makes a wavefront's values and amounts seen by the next's. Each node
// as `wavefront` sweeps it. The trees' wavefronts are small (a few hundred nodes at most): one
// launch of up to TREE_FRONTS of them takes a node of the step's graph (some 7 kB of the card)
// where one per wavefront took one each, and no launch's latency between them.
extern "C" __global__ void __launch_bounds__(TREE_THREADS)
    tree_wavefronts(const Arrays a, const TreeFronts fronts, u32 count) {
    if constexpr (SINGLE) {
        Fixed x = fixed_of(a);
        const float* u = (const float*)a.step[1];
        float* next = (float*)a.step[2];
        long long continuity = 0;
        for (u32 f = 0; f < count; ++f) {
            const u32 end = fronts.start[f + 1];
            for (u32 s = fronts.start[f] + threadIdx.x; s < end; s += TREE_THREADS) {
                const u32 w = a.word[s];
                continuity += node_fixed<true>(a, x, s, w & ~(NODE | BALL), u, next);
            }
            __syncthreads();
        }
        flag_range(a, x);
        book_warp(continuity, (long long*)a.continuity);
    } else {
        const double h = step_h(a);
        const REAL* u = step_u(a);
        REAL* next = step_next(a);
        for (u32 f = 0; f < count; ++f) {
            const u32 end = fronts.start[f + 1];
            for (u32 s = fronts.start[f] + threadIdx.x; s < end; s += TREE_THREADS) {
                const u32 w = a.word[s];
                if (w & BALL) {
                    node_balls(a, s, w & ~(NODE | BALL), h, u, next, (const double2*)a.ball_in);
                } else {
                    node_cell<true>(a, s, w & ~NODE, h, u, next);
                }
            }
            __syncthreads();
        }
    }
}

// The cells of a wavefront in double precision with the trees in the one chain: the slots
// `start..start + cells` a thread each (from thread 0; a node whose balls flow into it is its
// tasks'), then the tasks `tasks[task_first..task_first + tasks]` a warp each (from thread `cells`
// rounded up to a whole warp), then the next wavefront's cells staged (`stage_cell`). A tissue
// cell walks its well links itself (`walked_links`). Not launched in single, whose chain walks
// them in `wavefront_walked` and `wavefront_table`.
extern "C" __global__ void __launch_bounds__(WAVEFRONT_THREADS)
    wavefront_chain(const Arrays a, u32 start, u32 cells, u64 task_first, u32 tasks,
                    const u32* stage_in, u32* stage_out, u32 stage_stride, u32 next_start,
                    u32 next_cells) {
    if constexpr (!SINGLE) {
        constexpr u32 WARPS = WAVEFRONT_THREADS / 32;
        __shared__ REAL stack[WARPS][2 * 32];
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
            // compiler would sink it into the branch, a round of loads later; 3 % of a step on set
            // 10 beads at 200 um): the voxel's neighbours' slots follow in one round, or come
            // staged in the same round.
            const u32 w = a.word[s], v = a.voxel[s];
            asm volatile("" : : "r"(v));
            if (!(w & NODE)) {
                const Around around = stage_in != nullptr
                                          ? staged_of(a, stage_in, t, stage_stride)
                                          : around_of(a, v, w);
                tissue_cell<true, IN_CELL>(a, s, v, slot_tissue(w), around, h, u, next, nullptr);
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
        ball_task(a, task_first + task, threadIdx.x % 32, h, u, next, (double*)stack[warp],
                  blocks[warp]);
    }
}

// `wavefront_chain` in single precision where the sweep walks the wells' balls (`Arrays::walk`)
// with the trees in the one chain: its tissue cells book their links into the nodes, which have
// no tasks. Not launched in double.
extern "C" __global__ void __launch_bounds__(WAVEFRONT_THREADS)
    wavefront_walked(const Arrays a, u32 start, u32 cells, u64 task_first, u32 tasks,
                     const u32* stage_in, u32* stage_out, u32 stage_stride, u32 next_start,
                     u32 next_cells) {
    if constexpr (SINGLE) {
        const u32 t = blockIdx.x * WAVEFRONT_THREADS + threadIdx.x;
        const u32 task_threads = (cells + 31) / 32 * 32 + 32 * tasks;
        wavefront_fixed<BINS>(a, start, cells, stage_in, stage_out, stage_stride, next_start,
                              next_cells, t, task_threads);
    }
}

// `wavefront_walked` where the well links are read from the compact table (`Walk::link_start`).
// With its least blocks per multiprocessor stated (one) the compiler gives it 176 registers in
// place of 168, and a step on set 1000 trees at 100 um took 112.5 ms in place of 114.6 (single
// runs of the kernel as built; 112.67 ms the median of three rounds).
extern "C" __global__ void __launch_bounds__(WAVEFRONT_THREADS, 1)
    wavefront_table(const Arrays a, u32 start, u32 cells, u64 task_first, u32 tasks,
                    const u32* stage_in, u32* stage_out, u32 stage_stride, u32 next_start,
                    u32 next_cells) {
    if constexpr (SINGLE) {
        const u32 t = blockIdx.x * WAVEFRONT_THREADS + threadIdx.x;
        const u32 task_threads = (cells + 31) / 32 * 32 + 32 * tasks;
        wavefront_fixed<TABLE>(a, start, cells, stage_in, stage_out, stage_stride, next_start,
                               next_cells, t, task_threads);
    }
}

// --- The passes of the sweep with the trees apart, between the trees' wavefronts and the
// tissue's. ---
//
// The pass before the tissue's wavefronts sums each tissue cell's in-flows from the nodes of its
// well links, the inflow trees' (swept by then): from 0 in the order of the wells, as the cell
// itself would (links first, the CPU's `link_in_flow`, the emulation's `Fixed::links_in`), into
// the cell's `summed` (16 bytes); in single precision the units each in-flow carries taken from
// its node's amount. The pass after them books each tissue cell's links out into the draining
// trees' nodes (single: their units at the cell's new value added to the node's amount, its even
// part to the node's even amount, and taken from the cell's) or sums the draining nodes' in-flows
// from their balls (double: `balls_after`). Each runs over its cells side by side, far from the
// latency of the wavefronts' chain.
//
// In single precision the lanes of a warp (adjacent slots, so mostly the same balls in the same
// order) take their links one at a time together, and the lanes whose link goes to the same node
// add their units in one integer atomic (`warp_book`): the sums of integers have no order, so the
// bits are those of an atomic per link, in a fraction of the atomics on a node's few words.

// The sum of `v` over the lanes of the warp (all present), in every lane.
__device__ __forceinline__ long long warp_sum_i64(long long v) {
    for (u32 off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(FULL, v, off);
    return v;
}

// The greatest of the warp's `x` (all lanes present), in every lane.
__device__ __forceinline__ u32 warp_max_u32(u32 x) {
    for (u32 off = 16; off > 0; off >>= 1) x = max(x, __shfl_xor_sync(FULL, x, off));
    return x;
}

// Books the units of each lane's link of the warp (all lanes present) by its node's slot `key`
// (NONE: no link): per distinct slot one lane calls `f(slot, node, moved, even)` with the sums of
// the lanes' `moved` and `even` of that slot, and the `node` of its first lane.
template <typename F>
__device__ __forceinline__ void warp_book(u32 key, u32 node, long long moved, long long even,
                                          F f) {
    const u32 lane = threadIdx.x % 32;
    u32 pending = __ballot_sync(FULL, key != NONE);
    while (pending) {
        const int src = __ffs(pending) - 1;
        const u32 k0 = __shfl_sync(FULL, key, src);
        const u32 n0 = __shfl_sync(FULL, node, src);
        const bool mine = key == k0;
        const long long m = warp_sum_i64(mine ? moved : 0);
        const long long e = warp_sum_i64(mine ? even : 0);
        if (lane == (u32)src) f(k0, n0, m, e);
        pending &= ~__ballot_sync(FULL, mine);
    }
}

// The links of a tissue cell as a pass takes them in single precision, one at a time with the
// other lanes of its warp (`LINKS` TABLE: its row of the compact table; BINS: the balls of its
// bin, `walk_covering`'s), in the order of the wells: their count, and the `j`th link's flow from
// the node into the cell (`link_flow_single`; 0 where the voxel is outside the ball), its node's
// slot and the ball.
template <int LINKS>
struct PassLinks {
    u64 at = 0;
    u32 count = 0;
    float t = 0.0f;
    float2 pv = make_float2(0.0f, 0.0f);
    u32 ijk[3] = {0, 0, 0};
    float x = 0.0f, y = 0.0f, z = 0.0f;

    __device__ __forceinline__ PassLinks(const Arrays& a, const Walk& wk, u64 s, u32 v, float ts,
                                         bool valid) {
        if (!valid || !(ts > 0.0f)) return;
        t = ts;
        pv = ((const float2*)wk.p)[v];
        if constexpr (LINKS == TABLE) {
            at = wk.link_start[s];
            count = (u32)(wk.link_start[s + 1] - at);
        } else {
            const Wells& wells = wk.wells;
            if (wells.count == 0) return;
            voxel_ijk(a, v, ijk);
            const BinCentre c = bin_centre(wells, ijk[0], ijk[1], ijk[2]);
            x = c.x;
            y = c.y;
            z = c.z;
            at = wells.bin_offsets[c.bin];
            count = (u32)(wells.bin_offsets[c.bin + 1] - at);
        }
    }

    __device__ __forceinline__ float link(const Walk& wk, u32 j, u32& slot, u32& ball) const {
        if constexpr (LINKS == TABLE) {
            const u32 entry = wk.link_entry[at + j];
            const TableBall b = wk.table_balls[link_well(entry)];
            slot = b.slot;
            ball = link_well(entry);
            return link_flow_single(b.gw, link_inside(entry), t, b.p, pv);
        } else {
            const WalkBall b = wk.balls[at + j];
            slot = b.slot;
            ball = b.ball;
            const u32 inside =
                walk_inside(wk.wells, b, x, y, z, ijk[0], ijk[1], ijk[2], wk.inner2, wk.outer2);
            return inside != 0 ? link_flow_single(b.gw, inside, t, b.p, pv) : 0.0f;
        }
    }
};

// The pass before the tissue's wavefronts in single precision over the tissue cells in the slots
// `first..first + count`, a thread each: each cell's in-flows from its links' nodes into
// `out[s - first]`, their units taken from the nodes' amounts, of the cells with a link in by
// the flags of their group `link_bits` (the others' left as they are: the tissue's cells read
// none; a cell of such a group without one sums 0).
template <int LINKS>
__device__ __forceinline__ void links_before_fixed(const Arrays& a, u64 first, u64 count,
                                                   LinksIn* out, const u32* link_bits) {
    const u64 i = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    // The warp's lanes all present to its end: a lane past the cells, or of a cell without a link
    // in, has no links.
    const u64 s = first + (i < count ? i : 0);
    const bool valid = i < count && (link_bits_of(link_bits, s) & LINK_IN);
    if (!__any_sync(FULL, valid)) return;
    Fixed x = fixed_of(a);
    const Walk& wk = *a.walk;
    const u32 w = valid ? a.word[s] : 0, v = valid ? a.voxel[s] : 0;
    const PassLinks<LINKS> links(a, wk, s, v, slot_tissue(w), valid);
    const float* next = (const float*)a.step[2];
    float q = 0.0f, adv = 0.0f;
    long long units_in = 0;
    const u32 most = warp_max_u32(links.count);
    for (u32 j = 0; j < most; ++j) {
        u32 key = NONE;
        long long moved = 0;
        if (j < links.count) {
            u32 slot, ball;
            const float ql = links.link(wk, j, slot, ball);
            if (ql > 0.0f) {
                q += ql;
                const float f = ql * next[slot];
                adv += f;
                moved = units(x, f, x.k);
                units_in += moved;
                key = slot;
            }
        }
        warp_book(key, 0, moved, 0, [&](u32 slot, u32, long long m, long long) {
            take_from(a, slot, m);
        });
    }
    if (valid) out[i] = LinksIn{q, adv, units_in};
    flag_range(a, x);
}

// The pass after the tissue's wavefronts in single precision over the tissue cells in the slots
// `first..first + count`, a thread each: each cell's links out (`book_link_out`'s units at its new
// value) added to their nodes' amounts and even amounts, and taken from its own, of the cells
// of a group with a link out by its flags `link_bits`.
template <int LINKS>
__device__ __forceinline__ void links_after_fixed(const Arrays& a, u64 first, u64 count,
                                                  const u32* link_bits) {
    const u64 i = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    const u64 s = first + (i < count ? i : 0);
    const bool valid = i < count && (link_bits_of(link_bits, s) & LINK_OUT);
    if (!__any_sync(FULL, valid)) return;
    Fixed x = fixed_of(a);
    const Walk& wk = *a.walk;
    const u32 w = valid ? a.word[s] : 0, v = valid ? a.voxel[s] : 0;
    const PassLinks<LINKS> links(a, wk, s, v, slot_tissue(w), valid);
    const float* u = (const float*)a.step[1];
    const float value = valid ? ((const float*)a.step[2])[s] : 0.0f;
    long long out = 0;
    const u32 most = warp_max_u32(links.count);
    for (u32 j = 0; j < most; ++j) {
        u32 key = NONE, node = 0;
        long long moved = 0, even = 0;
        if (j < links.count) {
            u32 slot, ball;
            const float ql = links.link(wk, j, slot, ball);
            if (ql < 0.0f) {
                const InUnits in = in_units(x, -ql, value, u[slot]);
                moved = in.moved;
                even = in.even;
                out += moved;
                key = slot;
                node = wk.wells.balls[ball].node;
            }
        }
        warp_book(key, node, moved, even, [&](u32 slot, u32 n, long long m, long long e) {
            atomicAdd((unsigned long long*)&a.amount[slot], (unsigned long long)m);
            atomicAdd((unsigned long long*)&a.node_even[n], (unsigned long long)e);
        });
    }
    if (valid && out != 0) {
        const long long after = a.amount[s] - out;
        check_range(x, after);
        a.amount[s] = after;
    }
    flag_range(a, x);
}

// The pass before the tissue's wavefronts in double precision over the tissue cells in the slots
// `first..first + count`, a thread each: each cell's in-flows from its links' nodes
// (`walked_links`: from its row of the compact table, or walked from the bins) into
// `out[s - first]`, of the cells of a group with a link in by its flags `link_bits`.
__device__ __forceinline__ void links_before_double(const Arrays& a, u64 first, u64 count,
                                                    double2* out, const u32* link_bits) {
    const u64 i = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (i >= count) return;
    const u64 s = first + i;
    if (!(link_bits_of(link_bits, s) & LINK_IN)) return;
    const u32 w = a.word[s], v = a.voxel[s];
    const REAL* next = step_next(a);
    double q_in = 0.0, adv = 0.0;
    walked_links(a, s, v, slot_tissue(w), [&](double ql, u32 slot) {
        q_in += ql;
        adv += ql * (double)next[slot];
    });
    out[i] = make_double2(q_in, adv);
}

// The flags of the well links of the tissue cells in the slots `first..first + count`, a thread
// each, before the transport's first step (its flows are fixed): LINK_IN in its group's flags in
// `bits` where a link flows from its node into the cell, LINK_OUT where one flows out of it, each
// link's flow the
// passes' own (in single `PassLinks`', in double `walked_links`', which gives the links in alone,
// the double's links out summed by their balls). `bits` all 0 before.
template <int LINKS>
__device__ __forceinline__ void link_flags_of(const Arrays& a, u64 first, u64 count, u32* bits) {
    const u64 i = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (i >= count) return;
    const u64 s = first + i;
    const u32 w = a.word[s], v = a.voxel[s];
    if (w & NODE) return;
    u32 flags = 0;
    if constexpr (SINGLE) {
        const Walk& wk = *a.walk;
        const PassLinks<LINKS> links(a, wk, s, v, slot_tissue(w), true);
        for (u32 j = 0; j < links.count; ++j) {
            u32 slot, ball;
            const float ql = links.link(wk, j, slot, ball);
            flags |= ql > 0.0f ? LINK_IN : (ql < 0.0f ? LINK_OUT : 0u);
        }
    } else {
        walked_links(a, s, v, slot_tissue(w), [&](double, u32) { flags |= LINK_IN; });
    }
    const u64 g = s / LINK_GROUP;
    if (flags != 0) atomicOr(&bits[g / 16], flags << (2 * (g % 16)));
}

// The flags of the tissue cells' well links reading the compact table.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    link_flags_table(const Arrays a, u64 first, u64 count, u32* bits) {
    link_flags_of<TABLE>(a, first, count, bits);
}

// The flags of the tissue cells' well links walking the bins of the wells' balls.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    link_flags_bins(const Arrays a, u64 first, u64 count, u32* bits) {
    link_flags_of<BINS>(a, first, count, bits);
}

// The pass before the tissue's wavefronts reading the compact table of the well links.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    links_before_table(const Arrays a, u64 first, u64 count, void* out, const u32* link_bits) {
    if constexpr (SINGLE) {
        links_before_fixed<TABLE>(a, first, count, (LinksIn*)out, link_bits);
    } else {
        links_before_double(a, first, count, (double2*)out, link_bits);
    }
}

// The pass before the tissue's wavefronts walking the bins of the wells' balls.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    links_before_bins(const Arrays a, u64 first, u64 count, void* out, const u32* link_bits) {
    if constexpr (SINGLE) {
        links_before_fixed<BINS>(a, first, count, (LinksIn*)out, link_bits);
    } else {
        links_before_double(a, first, count, (double2*)out, link_bits);
    }
}

// The pass after the tissue's wavefronts in single precision reading the compact table.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    links_after_table(const Arrays a, u64 first, u64 count, const u32* link_bits) {
    if constexpr (SINGLE) links_after_fixed<TABLE>(a, first, count, link_bits);
}

// The pass after the tissue's wavefronts in single precision walking the bins.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    links_after_bins(const Arrays a, u64 first, u64 count, const u32* link_bits) {
    if constexpr (SINGLE) links_after_fixed<BINS>(a, first, count, link_bits);
}

// The pass after the tissue's wavefronts in double precision: the tasks `0..tasks` a warp each,
// the rows of each (`ball_rows`), and by the warp of a node's task that finishes last its wells'
// in-flows from their balls (`ball_wells`) into `Arrays::ball_in`, which the node reads in its
// wavefront (`node_balls`). Not launched in single, whose cells book their links out.
extern "C" __global__ void __launch_bounds__(WAVEFRONT_THREADS) balls_after(const Arrays a,
                                                                           u64 tasks) {
    if constexpr (!SINGLE) {
        constexpr u32 WARPS = WAVEFRONT_THREADS / 32;
        __shared__ double stack[WARPS][2 * 32];
        __shared__ u32 blocks[WARPS][32];
        const u64 t = ((u64)blockIdx.x * WAVEFRONT_THREADS + threadIdx.x) / 32;
        if (t >= tasks) return;
        const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        const BallTask task = a.tasks[t];
        if (!ball_rows(a, task, t, lane, step_next(a))) return;
        const u64 n = a.word[task.slot] & ~(NODE | BALL);
        ball_wells(a, task, n, lane, stack[warp], blocks[warp], [&](u32 w, double q, double qu) {
            a.ball_in[2 * w] = q;
            a.ball_in[2 * w + 1] = qu;
        });
    }
}

// The cells of a field that is not advected, the slots `0..cells` a thread each: no flows, each
// cell's new value from the values at the step's start alone, in one launch.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS) still(const Arrays a) {
    const u64 s = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if constexpr (SINGLE) {
        // No continuity: nothing flows. The amounts of the diffusion between the cells.
        if (s >= a.cells) return;
        Fixed x = fixed_of(a);
        const float* u = (const float*)a.step[1];
        float* next = (float*)a.step[2];
        const u32 w = a.word[s], v = a.voxel[s];
        if (!(w & NODE)) {
            tissue_fixed<false>(a, x, s, v, slot_tissue(w), around_of(a, v, w), u, next);
        } else {
            node_fixed<false>(a, x, s, w & ~(NODE | BALL), u, next);
        }
        flag_range(a, x);
    } else {
        if (s >= a.cells) return;
        const double h = step_h(a);
        const REAL* u = step_u(a);
        REAL* next = step_next(a);
        const u32 w = a.word[s], v = a.voxel[s];
        if (!(w & NODE)) {
            tissue_cell<false, IN_NONE>(a, s, v, slot_tissue(w), around_of(a, v, w), h, u, next,
                                        nullptr);
        } else {
            node_cell<false>(a, s, w & ~(NODE | BALL), h, u, next);
        }
    }
}

// Adds `x` to the i128 at `p`, its low word and then its high one, in two's complement.
__device__ __forceinline__ void add_i128(u64* p, long long x) {
    const u64 low = p[0] + (u64)x;
    p[1] = p[1] + (x < 0 ? ~0ull : 0ull) + (low < p[0] ? 1ull : 0ull);
    p[0] = low;
}

// The amounts of the step at the boundary face `f` in single precision: its blood entering at
// the inflow at the step's end or leaving at its cell's new value (taken from the cell's amount
// here), and its diffusion from the values at the step's start, each the cell's own to the unit,
// added to the face's totals, an i128 each.
__device__ __forceinline__ void book_face_fixed(const Arrays& a, u64 f) {
    Fixed x = fixed_of(a);
    const u32 s = a.bound_cell[f], b = a.bound_of[f];
    const float q = a.advect ? (float)a.bound_flow[f] : 0.0f;
    const float d = a.bound_diffusive[f];
    long long in = 0, out = 0;
    if (q > 0.0f) {
        in += units(x, q * inflow_end_f(a, b), x.k);
    } else if (q < 0.0f) {
        const long long moved = units(x, (-q) * ((const float*)a.step[2])[s], x.k);
        out += moved;
        take_from(a, s, moved);
    }
    if (d > 0.0f) {
        const float uc = ((const float*)a.step[1])[s];
        const long long moved = units(x, d * (inflow_start_f(a, b) - uc), x.k);
        if (moved >= 0) {
            in += moved;
        } else {
            out -= moved;
        }
    }
    add_i128((u64*)a.inflow + 2 * f, in);
    add_i128((u64*)a.outflow + 2 * f, out);
    flag_range(a, x);
}

// The amounts of the step at each boundary face, a thread each: the CPU's `Sweep::book`; in
// single precision `book_face_fixed`.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS) book_faces(const Arrays a) {
    const u64 f = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (f >= a.bound_n) return;
    if constexpr (SINGLE) {
        book_face_fixed(a, f);
        return;
    }
    const double h = step_h(a);
    const u32 s = a.bound_cell[f], b = a.bound_of[f];
    const double q = a.advect ? (double)a.bound_flow[f] : 0.0;
    const REAL d = a.bound_diffusive[f];
    double* inflow = (double*)a.inflow;
    double* outflow = (double*)a.outflow;
    Neumaier in = {inflow[2 * f], inflow[2 * f + 1]};
    Neumaier out = {outflow[2 * f], outflow[2 * f + 1]};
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
    inflow[2 * f] = in.sum;
    inflow[2 * f + 1] = in.compensation;
    outflow[2 * f] = out.sum;
    outflow[2 * f + 1] = out.compensation;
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
    double* totals = (double*)a.continuity;
    Neumaier total = {totals[2 * w], totals[2 * w + 1]};
    neumaier_merge(&total, sum);
    totals[2 * w] = total.sum;
    totals[2 * w + 1] = total.compensation;
}

// The amounts `sum S u` (in single precision the fixed-point amounts) of each part of `p` (the
// bricks of the grid, then the chunks of the nodes) of the values `u`, a warp each, as compensated
// sums into `out` (two values each) in the shape of reduce.cuh: the CPU's `Sweep::amounts`, whose
// bricks and chunks the host combines in the fixed tree.
//
// In single precision the sums of the amounts in fixed point of each part, integers in any
// order, each part's in the first of its two words (the second 0).
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    amount_bricks(const Arrays a, const Parts p, const REAL* u, double* out) {
    const u64 w = ((u64)blockIdx.x * SWEEP_THREADS + threadIdx.x) / LANES;
    const u32 lane = threadIdx.x % LANES;
    if (w >= parts_of(p)) return;
    if constexpr (SINGLE) {
        // Every amount within the range, and the part's sum without a wrap (`add_checked`),
        // else the overflow word set.
        long long sum = 0;
        bool out_of_range = false;
        if (w < p.bricks) {
            const unsigned long long dims[3] = {p.nx, p.ny, p.nz};
            unsigned int origin[3];
            brick_origin(w, dims, origin);
            for (u32 q = lane; q < REDUCE_BRICK_VOXELS; q += LANES) {
                unsigned long long v;
                if (!brick_voxel(origin, dims, q, &v)) continue;
                const u32 s = p.voxel_slot[v];
                if (s == NONE) continue;
                const long long amount = a.amount[s];
                out_of_range |= !in_range(amount);
                sum = add_checked(sum, amount, out_of_range);
            }
        } else {
            const u64 first = (w - p.bricks) * REDUCE_BRICK_VOXELS;
            for (u64 n = first + lane; n < first + REDUCE_BRICK_VOXELS && n < p.nodes; n += LANES) {
                const long long amount = a.amount[p.node_slots[n]];
                out_of_range |= !in_range(amount);
                sum = add_checked(sum, amount, out_of_range);
            }
        }
        for (u32 off = 16; off > 0; off >>= 1) {
            sum = add_checked(sum, __shfl_down_sync(FULL, sum, off), out_of_range);
        }
        if (__any_sync(FULL, out_of_range) && lane == 0) {
            ((u64*)a.continuity)[OVERFLOW_WORD] = 1;
        }
        if (lane != 0) return;
        ((long long*)out)[2 * w] = sum;
        ((long long*)out)[2 * w + 1] = 0;
        return;
    }
    const Neumaier sum = brick_merge_lanes(cells_lane_sum(p, w, lane, [&](u32 s) {
        return storage_of(a, a.word[s]) * (double)u[s];
    }));
    if (lane != 0) return;
    out[2 * w] = sum.sum;
    out[2 * w + 1] = sum.compensation;
}

// The slots `slots[0..CONTINUITY_SLOTS]` of the continuity's or the exchange's amounts folded into
// their totals, the i128 after them (two words each, `add_i128`), and set to 0: a thread per slot,
// at the end of each step in single precision.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS) fold_slots(u64* slots) {
    const u32 j = blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (j >= CONTINUITY_SLOTS) return;
    const long long x = (long long)slots[j];
    if (x == 0) return;
    add_i128(slots + CONTINUITY_SLOTS + 2 * j, x);
    slots[j] = 0;
}

// The amount in fixed point of each slot from its value in `u` in single precision, `rint(2^e S
// u)`: a thread per slot (a sweep's start, and a state set from outside).
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS) set_amounts(const Arrays a,
                                                                        const REAL* u) {
    const u64 s = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (s >= a.cells) return;
    Fixed x = fixed_of(a);
    const u32 w = a.word[s];
    const float storage =
        (w & NODE) ? (float)a.node_storage[w & ~(NODE | BALL)] : x.sv * slot_tissue(w);
    a.amount[s] = units(x, storage * (float)u[s], x.two_e);
    flag_range(a, x);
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
    if (a.walk != nullptr) walked_links(a, s, v, t, [&](double ql, u32) { q_in += ql; });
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
// storage. In single a node's in-flows are the sum the build holds (`Arrays::node_in_flow`), the
// sweep's `q_in` of the node, which walks no ball's rows.
__device__ __forceinline__ double rate_of_cell(const Arrays& a, u64 s, u32 w) {
    if (!(w & NODE)) {
        const float t = slot_tissue(w);
        return tissue_in_flow(a, s, t) / tissue_storage(a, t);
    }
    const u64 n = w & ~(NODE | BALL);
    if (SINGLE) return (double)a.node_in_flow[n] / (double)a.node_storage[n];
    double q_in = 0.0;
    for (u32 e = a.node_start[n]; e < a.node_split[n]; ++e) q_in += a.node_flow[e];
    if (w & BALL) {
        for (u32 i = a.node_well_start[n]; i < a.node_well_start[n + 1]; ++i) {
            const u32 rows = a.well_rows[a.node_wells[i]];
            double stack[32];
            u32 blocks[32];
            TreeStack<1> tree{stack, blocks, 0};
            for (u32 r = 0; r < rows; ++r) {
                double row = -0.0, unused = -0.0;
                walked_row<false>(a, a.node_wells[i], r, nullptr, row, unused);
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

// The denominator `S + h q_out` in float of the tissue cell in slot `s` of the voxel `v` at the
// step `h` as `tissue_fixed` computes it, its in-flow (summed in its order) and its volume source
// into `q_in` and `source`.
__device__ __forceinline__ float sink_fixed(const Arrays& a, u64 s, u32 v, float h, float& q_in,
                                            float& source) {
    const Fixed x = fixed_of(a);
    const u64 C = a.cells;
    const float ts = slot_tissue(a.word[s]);
    const Around around = around_of(a, v, a.word[s]);
    q_in = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (around.nb[k] == NONE) continue;
        const bool below = k < 3;
        const int axis = below ? 2 - k : k - 3;
        const float q = a.flow[axis * C + (below ? (u64)around.nb[k] : s)];
        const float into = below ? q : -q;
        if (into > 0.0f) q_in += into;
    }
    if (a.walk != nullptr) {
        const float2 pv = ((const float2*)a.walk->p)[v];
        const auto add = [&](u32, u32, float ql, u32) {
            if (ql > 0.0f) q_in += ql;
        };
        u32 ijk[3] = {0, 0, 0};
        if (a.walk->link_start != nullptr) {
            covering_single<TABLE>(*a.walk, s, ijk[0], ijk[1], ijk[2], ts, pv, add);
        } else {
            voxel_ijk(a, v, ijk);
            covering_single<BINS>(*a.walk, s, ijk[0], ijk[1], ijk[2], ts, pv, add);
        }
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (!(around.beads >> k & 1u)) continue;
        const float qf = a.bound_flow[bead_link_at(around.beads, around.first, k)];
        if (qf > 0.0f) q_in += qf;
    }
    source = volume_source_f(a.source_voxels, x.src, v, ts);
    return x.sv * ts + h * (q_in + source);
}

// The first voxel, by its index, of a tissue cell whose denominator `S + h (q_in + Q)` at the step
// `h` is not above 0 (its sink exceeds what its in-flow and storage carry), into `first` by a
// 64-bit integer atomicMin (the voxels' positions are 64-bit; all ones where there is none): a
// thread per voxel of the `voxels`, its slot in `voxel_slot` (NONE for no cell), on flows with a
// volume source (`a.source_voxels` set).
//
// In single precision the sweep's own denominator in float (`sink_fixed`): the check refuses a step
// exactly where the sweep's update would divide by a value not above 0.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    sinks(const Arrays a, const u32* voxel_slot, u64 voxels, double h, u64* first) {
    const u64 v = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (v >= voxels) return;
    const u32 s = voxel_slot[v];
    if (s == NONE) return;
    if constexpr (SINGLE) {
        float q_in, source;
        if (!(sink_fixed(a, s, (u32)v, (float)h, q_in, source) > 0.0f)) atomicMin(first, v);
        return;
    }
    const float t = slot_tissue(a.word[s]);
    const REAL source = volume_source(a.source_voxels, a.source_rate, a.volume, v, t);
    const double q_out = tissue_in_flow(a, s, t) + (double)source;
    const double room = tissue_storage(a, t) + h * q_out;
    if (!(room > 0.0)) atomicMin(first, v);
}

// The in-flow and the volume source of the tissue cell in slot `s` into `out`: one thread; in
// single precision the sweep's own, in float.
extern "C" __global__ void sink_of(const Arrays a, u64 s, double* out) {
    if constexpr (SINGLE) {
        float q_in, source;
        sink_fixed(a, s, a.voxel[s], 0.0f, q_in, source);
        out[0] = (double)q_in;
        out[1] = (double)source;
        return;
    }
    const float t = slot_tissue(a.word[s]);
    out[0] = tissue_in_flow(a, s, t);
    out[1] = (double)volume_source(a.source_voxels, a.source_rate, a.volume, a.voxel[s], t);
}

// The checks of the fixed point's range on their own, for the tests
// (`testing::fixed_range_checks`): per `i` of `n` a thread's check of the product `v[i] k[i]`
// (`bound`) and of the amount `amount[i]` (`check_range`), and `failed[i]` 1 where one fails
// (`range_failed`), else 0.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    range_checks(const float* v, const float* k, const long long* amount, u64 n, u32* failed) {
    const u64 i = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (i >= n) return;
    Fixed x = {};
    bound(x, v[i], k[i]);
    check_range(x, amount[i]);
    failed[i] = range_failed(x) ? 1u : 0u;
}
