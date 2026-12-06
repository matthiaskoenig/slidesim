// The implicit upwind sweep of the transport on the device (crates/voxel/src/transport/gpu.rs),
// the CPU's sweep (crates/voxel/src/transport/sweep.rs) operation for operation: in double the
// same bits, in single the values in `float` and every sum, product and update in double, the
// rounding of each new value to `float` kept in the cell's register (R26) for its next step, so
// the amounts close to double's rounding. Compiled without fused multiply-adds (--fmad=false), so
// each operation rounds as the CPU's does.
//
// The cells are in slots: a tissue cell in that of its voxel, a node `n` in slot `voxels + n`.
// A tissue cell finds its neighbours by the grid's strides; each tissue face and bead link keeps
// its signed flow (from its lower voxel to its upper one) and its diffusive conductance at its
// lower voxel, an array of all voxels per axis; a face of no flow and no diffusion is no face.
// A voxel's tissue fraction tells a cell (above 0) from a voxel without tissue (0) and a bead
// (-(b + 1) for its boundary b). The well links are compressed rows of (index, flow), the flow
// the positive one along the link: a voxel's links whose flow runs from the node into it, in
// the order of the wells (the index the well), then a ball's links whose flow runs into its
// node, per row of the ball's box in the order of the voxels (the index the voxel). A node's
// in-flowing edges and roots are a compressed row of (upwind slot or boundary, flow), the edges
// first.
//
// One launch per wavefront (`wavefront`): the cells of the wavefront a thread each, but the nodes
// whose balls flow into them, whose links are summed by tasks of a warp each: a task sums 32 rows
// of a ball's box, a lane per row along it, and the 32 rows' sums in the tree of the CPU's
// `row_tree_sum` (pairs of aligned blocks of rows, the rows past the last 0); the warp of the
// node's last task to finish combines its tasks' sums in the same tree, 32 at a time, and
// finishes the node. Then the boundary faces' amounts (`book_faces`, a thread per face, R27) and
// the compensation's amount of each block of CELL_BLOCK cells (`book_continuity`, a warp per
// block). The step, the buffers of the values at its start and at its end, and the boundaries'
// inflow at its start and at its end are read from the device (`Arrays::step`), so one CUDA graph
// of these launches serves every step. No value is written by two threads, every sum runs in a
// fixed order and no atomic adds a float (a node's tasks count their finishing with an atomic,
// but its sum is the same whichever finishes last): a run gives the same bits on every run of
// the same build on the same device.

#ifndef CELL_BLOCK
#error "the engine defines CELL_BLOCK, the cells of a block of the compensation's sums"
#endif
#ifndef WAVEFRONT_THREADS
#error "the engine defines WAVEFRONT_THREADS, the threads of a block of a wavefront"
#endif

// Whether the values are in single precision, with a register per cell.
constexpr bool SINGLE = sizeof(REAL) == 4;

// A well's ball's box and node: the Rust `transport::gpu::WellBoxArg`.
struct WellBox {
    u32 origin[3];  // the box's first voxel along x, y and z
    u32 size[3];    // the box's voxels along x, y and z
    u32 rows;       // the box's first row among the rows, its rows along x by y, then z
    u32 node;       // the well's node
};
static_assert(sizeof(WellBox) == 32, "the Rust WellBoxArg");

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

// The arrays of a sweep and its constants, the same for every launch: the Rust
// `transport::gpu::ArraysArg`, field for field, every field 8 bytes.
struct Arrays {
    u64 voxels;        // the voxels, the first slots
    u64 nx;            // the voxels along x
    u64 ny;            // the voxels along y
    u64 layer;         // the voxels of a layer along z
    u64 tissue_cells;  // the tissue cells, the first cells
    u64 cells;         // the cells
    u64 boundaries;    // the boundaries
    u64 beads;         // 1 where the voxels may hold beads (a bead link reads its bead's tissue)
    u64 bound_n;       // the boundary faces
    u64 blocks;        // the blocks of CELL_BLOCK cells
    double porosity;   // a tissue cell's storage is porosity * tissue * volume
    double volume;     // the volume of a voxel in um^3
    // The step: the bits of h, the addresses of the values at the step's start and at its end,
    // the bits of each boundary's inflow at the start, then at the end.
    const u64* step;
    const float* tissue;         // per voxel: its tissue fraction, 0 or -(b + 1) (see above)
    const REAL* flow;            // per axis and voxel: the signed flow of its face towards +axis
    const REAL* diffusive;       // per axis and voxel: the diffusive conductance of that face
    double* reg;                 // per slot: the register (single precision alone)
    const double* residual;      // per slot: the continuity residual
    const double* node_storage;  // per node: its storage
    const u32* order;            // the slots of the wavefronts
    const u32* link_start;       // per voxel and one more: its in-flowing links' start (none: beads)
    const u32* link_index;       // per link: the well of a voxel's, the voxel of a row's
    const REAL* link_flow;       // per link: its flow, positive
    const WellBox* boxes;        // per well
    const u32* row_start;        // per row of the boxes and one more: its out-flowing links' start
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
    double* inflow;              // per boundary face: the amount entered, a compensated sum
    double* outflow;             // per boundary face: the amount left, a compensated sum
    const u32* block_slot;       // per block of cells: the slot of its first; then the slots' end
    double* continuity;          // per block: the compensation's amount, a compensated sum
};
static_assert(sizeof(Arrays) == 42 * 8, "the Rust ArraysArg");

// The threads of a block of the sweep's kernels.
constexpr u32 SWEEP_THREADS = 256;
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ double step_h(const Arrays& a) { return __longlong_as_double(a.step[0]); }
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

// `value` added to the compensated sum (`sum`, `c`): the CPU's `Neumaier::add`.
__device__ __forceinline__ void neumaier_add(double& sum, double& c, double value) {
    const double t = sum + value;
    c += fabs(sum) >= fabs(value) ? (sum - t) + value : (value - t) + sum;
    sum = t;
}

// The register of the slot `s`: read before the cell's sums, with its other loads.
__device__ __forceinline__ double register_of(const Arrays& a, u64 s) {
    return SINGLE ? a.reg[s] : 0.0;
}

// The new value of the cell in slot `s` of the value `uc`, register `reg`, storage `storage` and
// sums `q_in`, `adv` and `dif` at the step `h`, written to `next` (and its rounding to the
// register): the CPU's `uc + h (adv + dif - q_in uc) / (S + h q_in)`, 0 below 0, the register
// added to the increment in single precision.
__device__ __forceinline__ void finish(const Arrays& a, u64 s, REAL uc, double reg,
                                       double storage, double q_in, double adv, double dif,
                                       double h, REAL* next) {
    const double ucd = (double)uc;
    double increment = h * (adv + dif - q_in * ucd);
    if (SINGLE) increment = increment + reg;
    const double den = storage + h * q_in;
    double value = ucd + increment / den;
    if (value < 0.0) value = 0.0;
    const REAL out = (REAL)value;
    next[s] = out;
    if (SINGLE) a.reg[s] = den * (value - (double)out);
}

// The new value of the tissue cell in slot `s`. Every load of the cell's faces is issued first,
// unconditionally and side by side (a load behind a branch waits for the loads the branch
// tests): a wavefront's time is the latency of its chain of dependent loads, and so the cell's
// values, its faces' flows and conductances and its neighbours' fractions and values come in
// one round. A face outside the grid reads the cell's own slot, its flow and conductance 0.
__device__ void tissue_cell(const Arrays& a, u64 s, double h, const REAL* u, REAL* next) {
    const u64 V = a.voxels;
    const REAL uc = u[s];
    const double reg = register_of(a, s);
    const float ts = a.tissue[s];
    u32 links = 0, links_end = 0;
    if (a.link_start != nullptr) {
        links = a.link_start[s];
        links_end = a.link_start[s + 1];
    }
    // The faces in the order of the CPU's row: -z, -y, -x, +x, +y, +z.
    REAL q[6], d[6], un[6], nn[6];
    float tn[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const bool below = k < 3;
        const int axis = below ? 2 - k : k - 3;
        const u64 stride = axis == 0 ? 1 : (axis == 1 ? a.nx : a.layer);
        // A face below is kept at the neighbour below, one above at the cell; a voxel at the
        // box's face along the axis reads the face towards +axis of the voxel before it, beyond
        // the box and so 0, and one above beyond the last voxel its own.
        const bool inside = below ? s >= stride : s + stride < V;
        const u64 nb = inside ? (below ? s - stride : s + stride) : s;
        const u64 lower = below ? nb : s;
        q[k] = a.flow[axis * V + lower];
        d[k] = a.diffusive[axis * V + lower];
        if (below && !inside) q[k] = d[k] = (REAL)0;
        tn[k] = a.beads ? a.tissue[nb] : 1.0f;
        un[k] = u[nb];
        nn[k] = next[nb];
    }
    double q_in = 0, adv = 0, dif = 0;
    // The tissue faces, in the order of the row; the bead links after the well links.
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (q[k] == (REAL)0 && d[k] == (REAL)0) continue;
        if (tn[k] <= 0.0f) continue;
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
        adv += ql * (double)next[V + a.boxes[a.link_index[e]].node];
    }
    // The bead links, in the order of the row.
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (q[k] == (REAL)0 && d[k] == (REAL)0) continue;
        if (!(tn[k] <= 0.0f)) continue;
        const u32 b = (u32)(-tn[k]) - 1;
        const double into = k < 3 ? (double)q[k] : -(double)q[k];
        if (into > 0.0) {
            q_in += into;
            adv += into * inflow_end(a, b);
        }
        if (d[k] > (REAL)0) dif += (double)d[k] * (inflow_start(a, b) - (double)uc);
    }
    finish(a, s, uc, reg, tissue_storage(a, ts), q_in, adv, dif, h, next);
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

// The new value of the node in slot `s` without in-flowing well links.
__device__ void node_cell(const Arrays& a, u64 s, double h, const REAL* u, REAL* next) {
    const u64 n = s - a.voxels;
    double q_in = 0, adv = 0;
    const REAL uc = u[s];
    const double reg = register_of(a, s);
    const double storage = a.node_storage[n];
    node_inflows(a, n, false, next, q_in, adv);
    node_inflows(a, n, true, next, q_in, adv);
    finish(a, s, uc, reg, storage, q_in, adv, 0.0, h, next);
}

// The values `q` and `adv` of the 32 lanes of a warp summed in the tree of `row_tree_sum`, in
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

// The sums of a ball's box's rows in the tree of `row_tree_sum`, over aligned blocks of rows
// pushed one after the other (`push`, by lane 0, each of the same rows, but the last, which may
// be short): a stack of subtrees, `stack_q` and `stack_adv` of `stack_rows` blocks each, in
// shared memory, joined while two of as many blocks are on top.
struct RowTree {
    double* stack_q;
    double* stack_adv;
    u32* stack_rows;
    u32 depth;

    __device__ __forceinline__ void push(double q, double adv) {
        u32 size = 1;
        while (depth > 0 && stack_rows[depth - 1] == size) {
            --depth;
            q = stack_q[depth] + q;
            adv = stack_adv[depth] + adv;
            size *= 2;
        }
        stack_q[depth] = q;
        stack_adv[depth] = adv;
        stack_rows[depth] = size;
        ++depth;
    }

    // The sums: the subtrees, each the left side of the one after it; 0 for no rows.
    __device__ __forceinline__ void sum(double& q, double& adv) const {
        q = 0;
        adv = 0;
        if (depth == 0) return;
        q = stack_q[depth - 1];
        adv = stack_adv[depth - 1];
        for (u32 j = depth - 1; j > 0; --j) {
            q = stack_q[j - 1] + q;
            adv = stack_adv[j - 1] + adv;
        }
    }
};

// The task `t` by the warp of `lane`: the sums of its 32 rows (each row's links along it in
// their order, a lane per row) in their tree, written to the task's sums; then, by the warp of
// the node's task that finishes last, the node: its in-flowing edges, each well's tasks' sums in
// their tree (a 32-row block each, 32 at a time), and its roots, as the CPU's sweep sums them.
__device__ void ball_task(const Arrays& a, u32 t, u32 lane, double h, const REAL* u, REAL* next,
                          double* stack_q, double* stack_adv, u32* stack_rows) {
    const BallTask task = a.tasks[t];
    {
        const WellBox box = a.boxes[task.well];
        const u32 rows = box.size[1] * box.size[2];
        const u32 r = task.chunk * 32 + lane;
        double rq = 0, radv = 0;
        if (r < rows) {
            const u32 end = a.row_start[box.rows + r + 1];
            for (u32 e = a.row_start[box.rows + r]; e < end; ++e) {
                const double q = a.link_flow[e];
                rq += q;
                radv += q * (double)next[a.link_index[e]];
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
    const u64 s = task.slot, n = s - a.voxels;
    double q_in = 0, adv = 0;
    if (lane == 0) node_inflows(a, n, false, next, q_in, adv);
    u32 at = task.first;
    const u32 wells_end = a.node_well_start[n + 1];
    for (u32 i = a.node_well_start[n]; i < wells_end; ++i) {
        const WellBox box = a.boxes[a.node_wells[i]];
        const u32 chunks = (box.size[1] * box.size[2] + 31) / 32;
        RowTree tree{stack_q, stack_adv, stack_rows, 0};
        for (u32 c = 0; c < chunks; c += 32) {
            double cq = 0, cadv = 0;
            if (c + lane < chunks) {
                // Past the L1 cache, which may hold an earlier step's.
                cq = __ldcg(&a.task_sums[2 * (at + c + lane)]);
                cadv = __ldcg(&a.task_sums[2 * (at + c + lane) + 1]);
            }
            lane_tree(lane, cq, cadv);
            if (lane == 0) tree.push(cq, cadv);
        }
        if (lane == 0) {
            double wq, wadv;
            tree.sum(wq, wadv);
            q_in += wq;
            adv += wadv;
        }
        __syncwarp();
        at += chunks;
    }
    if (lane != 0) return;
    a.ball_done[task.ball] = 0;
    node_inflows(a, n, true, next, q_in, adv);
    finish(a, s, u[s], register_of(a, s), a.node_storage[n], q_in, adv, 0.0, h, next);
}

// The cells of a wavefront: the slots `order[start..start + plain]` a thread each (from thread 0),
// then the tasks `tasks[task_first..task_first + tasks]` a warp each (from thread `plain` rounded
// up to a whole warp).
extern "C" __global__ void __launch_bounds__(WAVEFRONT_THREADS)
    wavefront(const Arrays a, u32 start, u32 plain, u32 task_first, u32 tasks) {
    constexpr u32 WARPS = WAVEFRONT_THREADS / 32;
    __shared__ double stack_q[WARPS][32];
    __shared__ double stack_adv[WARPS][32];
    __shared__ u32 stack_rows[WARPS][32];
    const u32 t = blockIdx.x * WAVEFRONT_THREADS + threadIdx.x;
    const double h = step_h(a);
    const REAL* u = step_u(a);
    REAL* next = step_next(a);
    const u32 plain_threads = (plain + 31) / 32 * 32;
    if (t < plain_threads) {
        if (t >= plain) return;
        const u64 s = a.order[start + t];
        if (s < a.voxels) {
            tissue_cell(a, s, h, u, next);
        } else {
            node_cell(a, s, h, u, next);
        }
        return;
    }
    const u32 task = (t - plain_threads) / 32;
    if (task >= tasks) return;
    const u32 warp = threadIdx.x / 32;
    ball_task(a, task_first + task, threadIdx.x % 32, h, u, next, stack_q[warp], stack_adv[warp],
              stack_rows[warp]);
}

// The amounts of the step at each boundary face, a thread each: the CPU's `Sweep::book`.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS) book_faces(const Arrays a) {
    const u64 f = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    if (f >= a.bound_n) return;
    const double h = step_h(a);
    const u32 s = a.bound_cell[f], b = a.bound_of[f];
    const double q = (double)a.bound_flow[f];
    const REAL d = a.bound_diffusive[f];
    double in = a.inflow[2 * f], in_c = a.inflow[2 * f + 1];
    double out = a.outflow[2 * f], out_c = a.outflow[2 * f + 1];
    if (q > 0.0) {
        neumaier_add(in, in_c, h * (q * inflow_end(a, b)));
    } else if (q < 0.0) {
        neumaier_add(out, out_c, h * (-q * (double)step_next(a)[s]));
    }
    if (d > (REAL)0) {
        const double amount = h * ((double)d * (inflow_start(a, b) - (double)step_u(a)[s]));
        if (amount >= 0.0) {
            neumaier_add(in, in_c, amount);
        } else {
            neumaier_add(out, out_c, -amount);
        }
    }
    a.inflow[2 * f] = in;
    a.inflow[2 * f + 1] = in_c;
    a.outflow[2 * f] = out;
    a.outflow[2 * f + 1] = out_c;
}

// Calls `f(slot)` for each cell from `first` (a multiple of CELL_BLOCK, or the first node) to
// `end`, in their order: the tissue cells in the order of their voxels from the block's first,
// then the nodes.
template <typename F>
__device__ __forceinline__ void for_cells(const Arrays& a, u64 first, u64 end, F f) {
    u64 c = first;
    if (c < a.tissue_cells) {
        u64 v = a.block_slot[c / CELL_BLOCK];
        const u64 tissue_end = end < a.tissue_cells ? end : a.tissue_cells;
        for (; c < tissue_end; ++c, ++v) {
            while (!(a.tissue[v] > 0.0f)) ++v;
            f(v);
        }
    }
    for (; c < end; ++c) f(a.voxels + (c - a.tissue_cells));
}

// The compensation's amount of the step `h d u'` of each block of cells, a warp each: the cells
// of the block's slots `block_slot[b]..block_slot[b + 1]`, the lane `j` summing those `j` apart
// from the first by 32 (side by side in the memory, as the warp reads them), the lanes' sums
// merged in their order and the block's merged into its sum over the steps (the CPU's
// `Sweep::book`).
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS) book_continuity(const Arrays a) {
    const u64 b = ((u64)blockIdx.x * SWEEP_THREADS + threadIdx.x) / 32;
    const u32 lane = threadIdx.x % 32;
    if (b >= a.blocks) return;
    const double h = step_h(a);
    const REAL* next = step_next(a);
    const u64 first = a.block_slot[b], end = a.block_slot[b + 1];
    double sum = 0.0, c = 0.0;
    for (u64 s = first + lane; s < end; s += 32) {
        if (s < a.voxels && !(a.tissue[s] > 0.0f)) continue;
        neumaier_add(sum, c, h * a.residual[s] * (double)next[s]);
    }
    double block = 0.0, block_c = 0.0;
    for (u32 j = 0; j < 32; ++j) {
        const double sj = __shfl_sync(FULL, sum, j), cj = __shfl_sync(FULL, c, j);
        neumaier_add(block, block_c, sj);
        neumaier_add(block, block_c, cj);
    }
    if (lane != 0) return;
    double total = a.continuity[2 * b], total_c = a.continuity[2 * b + 1];
    neumaier_add(total, total_c, block);
    neumaier_add(total, total_c, block_c);
    a.continuity[2 * b] = total;
    a.continuity[2 * b + 1] = total_c;
}

// The amount `sum S u` (with the register in single precision) of each block of CELL_BLOCK cells
// from the cell `first` to `end` of the values `u`, a thread each, as a compensated sum into
// `out` (two values per block): the CPU's `amount`, whose blocks the host merges in their order.
extern "C" __global__ void __launch_bounds__(SWEEP_THREADS)
    amount_blocks(const Arrays a, u64 first, u64 end, const REAL* u, double* out) {
    const u64 b = (u64)blockIdx.x * SWEEP_THREADS + threadIdx.x;
    const u64 from = first + b * CELL_BLOCK;
    if (from >= end) return;
    const u64 to = from + CELL_BLOCK < end ? from + CELL_BLOCK : end;
    double sum = 0.0, c = 0.0;
    for_cells(a, from, to, [&](u64 s) {
        const double storage = s < a.voxels ? tissue_storage(a, a.tissue[s])
                                            : a.node_storage[s - a.voxels];
        double value = storage * (double)u[s];
        if (SINGLE) value = value + a.reg[s];
        neumaier_add(sum, c, value);
    });
    out[2 * b] = sum;
    out[2 * b + 1] = c;
}
