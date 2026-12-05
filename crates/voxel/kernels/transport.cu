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
// The cells are in slots (crates/voxel/src/transport/layout.rs): a tissue cell in that of its
// voxel, a node after the voxels. Each slot has a byte of its level (LEVEL_BITS) and of its
// voxel's tissue faces towards +x, +y and +z (FACE_BIT), so a tissue cell finds its neighbours by
// the grid's strides; a tissue face keeps its signed flow and its flux from its lower voxel to its
// upper one at its lower voxel, an array of all voxels per axis (`tflow`, `tflux`): its upwind
// voxel is the sign of its flow. A tissue face computes its diffusive conductance from the tissue
// fractions of its voxels, a tissue cell its storage from its own. The explicit faces (the edges)
// are grouped by level, and within a level by kind, the boundary faces by level; the explicit
// flux array holds the explicit faces' fluxes, then the boundary faces'. A linked cell (a node, a
// tissue cell with a bead link) finds its explicit faces through two compressed rows: those of
// its own level (`own`) and those of the level above its own (`fine`), whose fluxes go to its
// register. A link is the index of a face in the explicit flux array with the bit SIGN set where
// the cell is the face's upwind cell; a boundary face's flux enters its cell.
//
// The well links of the trees mode are no faces here: a voxel finds its wells in the bins of the
// balls (`wells.cuh`), a node its wells in `node_wells`, and each end of a link computes its flux
// where it sums it, from the link's conductance and the pressures of its node (`well_pa`) and its
// voxel (`tissue_pa`), and the two cells' values: the same reads in the same order, so the two
// ends' fluxes are the same bits and the link conserves. A link of the level `l` takes its first
// stage's flux `F0` at the start of the level's interval from the values then (a cell of the
// level its `u`, which the level's first stage keeps as a copy in `predicted` before the update
// writes `u`), and the mean `(F0 + F1) / 2` at its end, as an explicit face does. A cell sums its
// tissue faces towards -z, -y, -x, +x, +y, +z, its edges, its well links (a voxel's in the order
// of the wells, a node's over its wells in their order and each ball's voxels in theirs), then
// its boundary faces, in the order of the plan's row, as the CPU does.
//
// A level's event launches its faces' kernel (a thread per axis of each cell of the level and
// below it for its tissue face towards +d, then per explicit face, then per boundary face) and
// its cells' kernels (a thread per cell, a block per cell of a long row): no value is written by
// two threads, every sum runs in a fixed order, and no atomic adds a float. The kernels of the
// finer levels' events are captured into a CUDA graph once; a base step's step lengths (one per
// level) and the inflow concentrations at each event are read from the device (`steps`,
// `outside`), written before each base step, and a launch of the graph reads the substep and the
// event it starts at from `base`. Each kernel takes the transport's arrays and constants as one
// struct (`Arrays`), the same for every launch, and what its launch is of as another (`Step`).

// The index of no cell.
#define NONE 0xffffffffu

// The bit of a link that marks the face's upwind cell.
#define SIGN 0x80000000u

// The bits of a slot's byte that hold its level.
#define LEVEL_BITS 0x1fu

// The bit of a slot's byte where its voxel has a tissue face towards +d.
#define FACE_BIT(d) (0x20u << (d))

// The grid of the voxels: their number, the stride along y (the voxels along x) and along z.
struct Grid {
    u64 voxels;
    u64 nx;
    u64 layer;
};

// The stride of the axis `d` (0, 1, 2 for x, y, z).
__device__ __forceinline__ u64 stride_of(const Grid& g, u32 d) {
    return d == 0 ? 1ull : (d == 1 ? g.nx : g.layer);
}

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

// The lesser and the greater of two values, in either precision; the magnitude.
__device__ __forceinline__ float lesser(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ double lesser(double a, double b) { return fmin(a, b); }
__device__ __forceinline__ float greater(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ double greater(double a, double b) { return fmax(a, b); }
__device__ __forceinline__ float magnitude(float a) { return fabsf(a); }
__device__ __forceinline__ double magnitude(double a) { return fabs(a); }

// Positive infinity in REAL.
__device__ __forceinline__ REAL infinity() { return (REAL)__int_as_float(0x7f800000); }

// The level of the cell in slot `c`.
__device__ __forceinline__ u32 level_of(const unsigned char* cell, u64 c) {
    return cell[c] & LEVEL_BITS;
}

// The harmonic mean of two tissue fractions, the CPU's `harmonic_mean`.
__device__ __forceinline__ double hmean(double a, double b) {
    return a > 0.0 && b > 0.0 ? 2.0 * a * b / (a + b) : 0.0;
}

// The storage of the cell in slot `c`: `porosity * t * volume` of a tissue cell of the tissue
// fraction `t`, a node's lumen; in REAL, as the plan's storage rounded.
__device__ __forceinline__ REAL storage_of(u64 c, u64 voxels, const float* tissue,
                                           const REAL* node_storage, double porosity,
                                           double volume) {
    if (c < voxels) return (REAL)(porosity * (double)tissue[c] * volume);
    return node_storage[c - voxels];
}

// The concentration of cell `c` a face of level `l` reads at substep `s` of the base step, at the
// start (`end` 0) or the end (`end` 1) of its interval, with `max` the highest level: a cell of
// a finer level is at that time already, `u`; a cell of the level its own value, `u` at the
// start and its first stage `stage` at the end; a cell of a coarser level `k` within its
// interval, at the fraction `theta` of it, `min((1 - theta) u + theta P, ceiling)` with its
// prediction `P`.
__device__ __forceinline__ REAL read_of(u64 c, u32 k, u32 l, u64 s, u32 end, u32 max,
                                        const REAL* __restrict__ u,
                                        const REAL* __restrict__ stage,
                                        const REAL* __restrict__ predicted,
                                        const REAL* __restrict__ ceiling) {
    if (k > l) return u[c];
    if (k == l) return end ? stage[c] : u[c];
    const u64 span = 1ull << (max - k);
    const u64 into = end ? (s - 1) % span + 1 : s % span;
    if (into == 0) return u[c];
    const REAL theta = (REAL)into / (REAL)span;
    return lesser(((REAL)1 - theta) * u[c] + theta * predicted[c], ceiling[c]);
}

// [`read_of`] of the cell in slot `c`, its level from its byte.
__device__ __forceinline__ REAL read(u64 c, u32 l, u64 s, u32 end, u32 max,
                                     const unsigned char* __restrict__ cell,
                                     const REAL* __restrict__ u, const REAL* __restrict__ stage,
                                     const REAL* __restrict__ predicted,
                                     const REAL* __restrict__ ceiling) {
    return read_of(c, level_of(cell, c), l, s, end, max, u, stage, predicted, ceiling);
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

// A tissue face of a voxel: whether it is there, its axis, its lower voxel and the level of the
// other voxel (the neighbour of the voxel the face was asked of).
struct Tissue {
    bool exists;
    u32 d;
    u64 low;
    u32 level;
};

// The tissue face `i` of voxel `v` of the byte `own` in the order of the plan's row: towards
// -z, -y, -x, +x, +y, +z for `i` 0 to 5.
__device__ __forceinline__ Tissue tissue_face(u64 v, u32 own, u32 i, const Grid& g,
                                              const unsigned char* __restrict__ cell) {
    const bool minus = i < 3;
    const u32 d = minus ? 2 - i : i - 3;
    const u64 s = stride_of(g, d);
    if (minus) {
        if (v < s) return Tissue{false, d, 0, 0};
        const u64 w = v - s;
        const u32 near = cell[w];
        return Tissue{(near & FACE_BIT(d)) != 0, d, w, near & LEVEL_BITS};
    }
    if ((own & FACE_BIT(d)) == 0) return Tissue{false, d, v, 0};
    return Tissue{true, d, v, (u32)cell[v + s] & LEVEL_BITS};
}

// The flux of the tissue face `t` of voxel `v` into it: the face's flux runs from its lower
// voxel to its upper one (`tflux` holds it so oriented).
__device__ __forceinline__ double tissue_net(u64 v, const Tissue& t, const Grid& g,
                                             const REAL* __restrict__ tflux) {
    const double q = (double)tflux[(u64)t.d * g.voxels + t.low];
    return v == t.low ? -q : q;
}

// What the faces of a cell are summed of: the tissue faces of the level `level` (those whose
// other cell is of a level at most it, for its own level, or of it, for the level above), then
// the explicit links `links[a..b]`.
struct Row {
    u32 level;
    u64 a;
    u64 b;
};

// Whether the tissue face `t` of a cell of the level `k` is of the level of `row`: of the higher
// level of its two cells.
__device__ __forceinline__ bool of_row(u32 k, const Tissue& t, const Row& row) {
    return (k > t.level ? k : t.level) == row.level;
}

// The number of tissue faces of the cell in slot `c` of the level of `row` (none for a node).
__device__ __forceinline__ u32 tissue_count(u64 c, const Row& row, const Grid& g,
                                            const unsigned char* __restrict__ cell) {
    if (c >= g.voxels) return 0;
    const u32 own = cell[c];
    u32 n = 0;
    for (u32 i = 0; i < 6; ++i) {
        const Tissue t = tissue_face(c, own, i, g, cell);
        n += t.exists && of_row(own & LEVEL_BITS, t, row);
    }
    return n;
}

// The flux into the cell in slot `c` of the `k`-th link of `row`: its `k`-th tissue face of the
// level where `k` is below their number `n`, else its explicit link `k - n`.
__device__ __forceinline__ double link_net(u64 c, u64 k, u32 n, const Row& row, const Grid& g,
                                           const unsigned char* __restrict__ cell,
                                           const REAL* __restrict__ tflux,
                                           const u32* __restrict__ links,
                                           const REAL* __restrict__ flux) {
    if (k < n) {
        const u32 own = cell[c];
        u32 seen = 0;
        for (u32 i = 0; i < 6; ++i) {
            const Tissue t = tissue_face(c, own, i, g, cell);
            if (!(t.exists && of_row(own & LEVEL_BITS, t, row))) continue;
            if (seen == k) return tissue_net(c, t, g, tflux);
            ++seen;
        }
    }
    const u32 link = links[row.a + (k - n)];
    const double q = (double)flux[link & ~SIGN];
    return (link & SIGN) ? -q : q;
}

// What a thread of a launch over the cells of a level and the cells below it works on. The cells
// of the level are its plain cells (a thread each, from `plain0` in `plain`), its linked cells of
// short rows (a thread each) and of long rows (a block each, from `linked0` in `linked`); the
// cells below the level its plain cells below (from `bplain0` in `plain`) and its linked cells
// of short and long rows (from `below0` in `below`). The blocks are in this order; a block's
// threads all have the same role.
struct Item {
    // The list: 0 the level's cells, 1 the cells below it.
    u32 list;
    // Whether the cell is linked (a row of explicit links), else plain.
    bool linked;
    // Whether the row is long: the block sums it.
    bool block;
    // Whether the thread has a cell (a short row) or its block one (a long row).
    bool active;
    // The cell's place in its list (`plain`, `linked` or `below`).
    u64 at;
};

// The cells of a launch over a level and the cells below it ([`Item`]).
struct Cells {
    u32 plain_n;
    u32 plain0;
    u32 short_n;
    u32 long_n;
    u32 linked0;
    u32 bplain_n;
    u32 bplain0;
    u32 bshort_n;
    u32 blong_n;
    u32 below0;
};

// The arrays of a transport on the device and its constants, the same for each launch (cuda.rs's
// `ArraysArg`, field for field): the grid, what a tissue cell's storage (`porosity * t *
// volume`) and a tissue face's diffusive conductance (`open * hmean(t, t')`) are of the tissue
// fractions, the arrays read, then those written, where the boundary faces' fluxes start in
// `flux` (`bound_at`), the number of boundaries and the highest level.
struct Arrays {
    Grid g;
    double porosity;
    double volume;
    double open;
    const double* __restrict__ steps;
    const REAL* __restrict__ outside;
    const unsigned char* __restrict__ cell;
    const float* __restrict__ tissue;
    const REAL* __restrict__ node_storage;
    const u32* __restrict__ plain;
    const u32* __restrict__ linked;
    const u32* __restrict__ below;
    const u32* __restrict__ own_offsets;
    const u32* __restrict__ own_links;
    const u32* __restrict__ fine_offsets;
    const u32* __restrict__ fine_links;
    const double* __restrict__ residual;
    const REAL* __restrict__ own_rate;
    const REAL* __restrict__ fine_rate;
    const REAL* __restrict__ tflow;
    const u32* __restrict__ up;
    const u32* __restrict__ down;
    const u32* __restrict__ far;
    const REAL* __restrict__ flow;
    const REAL* __restrict__ diffusive;
    const u32* __restrict__ bound_cell;
    const u32* __restrict__ bound_of;
    const REAL* __restrict__ bound_flow;
    const REAL* __restrict__ bound_diffusive;
    REAL* __restrict__ u;
    REAL* __restrict__ stage;
    double* __restrict__ reg;
    REAL* __restrict__ predicted;
    REAL* __restrict__ ceiling;
    REAL* __restrict__ tflux;
    REAL* __restrict__ flux;
    double* __restrict__ inflow;
    double* __restrict__ outflow;
    double* __restrict__ continuity;
    u32 bound_at;
    u32 boundaries;
    u32 max;
    u32 advected;
    Wells wells;
    const double* __restrict__ well_pa;
    const double* __restrict__ tissue_pa;
    const u32* __restrict__ node_well_start;
    const u32* __restrict__ node_wells;
    double* __restrict__ well_rows;
    const u32* __restrict__ level_well_start;
    const u32* __restrict__ level_wells;
    const u32* __restrict__ entry_block;
    const u32* __restrict__ level_block_start;
    const u32* __restrict__ block_entry;
    const u32* __restrict__ bin_levels;
    const unsigned char* __restrict__ well_level;
    u32 row_lanes;
};
static_assert(sizeof(Arrays) == 520, "cuda.rs's ArraysArg");

// A launch of a kernel of an event of level `l` (cuda.rs's `StepArg`, field for field): the
// substep and the event a launch of the graph starts at (`base`, 0 and 0 outside the graph), the
// event's substep `s` from them, the cells it runs over, whether it ends the level's interval
// (`end`), its index from `base[1]` (`event`), the level's explicit faces from `face0` and its
// boundary faces from `bound0`, and its first block of the compensation's amounts.
struct Step {
    const u64* __restrict__ base;
    u64 s;
    Cells r;
    u32 l;
    u32 end;
    u32 event;
    u32 face0;
    u32 n_faces;
    u32 bound0;
    u32 n_bound;
    u32 block0;
};
static_assert(sizeof(Step) == 88, "cuda.rs's StepArg");

// The offsets of the fields of `Arrays` and `Step` that cuda.rs's `ArraysArg` and `StepArg`
// assert at compile time, written to `out` for cuda.rs to compare once per transport: NVRTC has
// no `offsetof` for a `static_assert` here. One thread.
extern "C" __global__ void layout(u64* out) {
    Arrays a;
    Step e;
    const char* at = (const char*)&a;
    const char* et = (const char*)&e;
    out[0] = (u64)((const char*)&a.steps - at);
    out[1] = (u64)((const char*)&a.u - at);
    out[2] = (u64)((const char*)&a.bound_at - at);
    out[3] = (u64)((const char*)&a.wells - at);
    out[4] = (u64)((const char*)&a.node_wells - at);
    out[5] = (u64)((const char*)&e.r - et);
    out[6] = (u64)((const char*)&e.l - et);
    out[7] = (u64)((const char*)&e.block0 - et);
}

__device__ __forceinline__ u32 blocks_of(u32 n) {
    return (n + TRANSPORT_THREADS - 1) / TRANSPORT_THREADS;
}

__device__ __forceinline__ Item item_of(const Cells& r) {
    u32 b = blockIdx.x;
    const u32 t = threadIdx.x;
    const u32 lists[2][3] = {{r.plain_n, r.short_n, r.long_n},
                             {r.bplain_n, r.bshort_n, r.blong_n}};
    const u32 starts[2][3] = {{r.plain0, r.linked0, r.linked0 + r.short_n},
                              {r.bplain0, r.below0, r.below0 + r.bshort_n}};
#pragma unroll
    for (u32 list = 0; list < 2; ++list) {
#pragma unroll
        for (u32 part = 0; part < 2; ++part) {
            const u32 n = lists[list][part];
            const u32 blocks = blocks_of(n);
            if (b < blocks) {
                const u64 i = (u64)b * TRANSPORT_THREADS + t;
                return Item{list, part == 1, false, i < n, starts[list][part] + i};
            }
            b -= blocks;
        }
        const u32 n = lists[list][2];
        if (b < n || list == 1) return Item{list, true, true, b < n, (u64)starts[list][2] + b};
        b -= n;
    }
    return Item{1, true, true, false, 0};
}

// What the well links' fluxes are in a cells' kernel: the first stage's `F0` from the values
// at the event's substep (the predictions at a level's start), `F0` from the values at the start
// of the level's interval (its first stage, at its end), or the mean of `F0` and `F1` (its update,
// the values of the level's cells at its start in `predicted`).
#define WELLS_START 0u
#define WELLS_STAGE 1u
#define WELLS_MEAN 2u

// The value of the cell in slot `c` of the level `k` a well link of the level `l` reads at
// substep `s`, at the start (`end` 0) or the end (`end` 1) of its interval ([`read_of`]); with
// `snap` a cell of the level at the start reads its copy in `predicted`.
__device__ __forceinline__ REAL well_read(const Arrays& a, u64 c, u32 k, u32 l, u64 s, u32 end,
                                          bool snap) {
    if (snap && k == l && !end) return a.predicted[c];
    return read_of(c, k, l, s, end, a.max, a.u, a.stage, a.predicted, a.ceiling);
}

// The flux into the cell in slot `c` of the link of ball `w` of the conductance `g` between the
// node in slot `n` and the voxel `v`, where it is of the level of `row` (the higher of its cells'
// levels): oriented with its flow `q = g (p_node - p_voxel)` (0 without advection), the node its
// upwind cell where `q` is not below 0, first-order upwind and without diffusion, its fluxes as
// `mode` says at the substep `s`; `false` for a link of another level.
__device__ __forceinline__ bool well_net(const Arrays& a, u64 c, u64 n, u64 v, u32 w, double g,
                                         const Row& row, u32 mode, u64 s, double* net) {
    const u32 kn = level_of(a.cell, n), kv = level_of(a.cell, v);
    const u32 l = row.level;
    if ((kn > kv ? kn : kv) != l) return false;
    const double q = a.advected ? g * (a.well_pa[w] - a.tissue_pa[v]) : 0.0;
    const bool node_up = !(q < 0.0);
    const REAL flow = q > 0.0 ? (REAL)q : (q < 0.0 ? (REAL)(-q) : (REAL)0);
    const u64 up = node_up ? n : v, down = node_up ? v : n;
    const u32 ku = node_up ? kn : kv, kd = node_up ? kv : kn;
    const u64 s0 = mode == WELLS_START ? s : s - (1ull << (a.max - l));
    const bool snap = mode == WELLS_MEAN;
    REAL flux = face_flux(well_read(a, up, ku, l, s0, 0, snap),
                          well_read(a, down, kd, l, s0, 0, snap), (REAL)0, false, flow, (REAL)0);
    if (mode == WELLS_MEAN) {
        const REAL second = face_flux(well_read(a, up, ku, l, s, 1, false),
                                      well_read(a, down, kd, l, s, 1, false), (REAL)0, false,
                                      flow, (REAL)0);
        flux = (REAL)0.5 * (flux + second);
    }
    const double f = (double)flux;
    *net = (c == up) ? -f : f;
    return true;
}

// The flux into the voxel in slot `c` over its well links of the level of `row`, added to `sum`
// in the order of the balls.
__device__ __forceinline__ void voxel_wells(const Arrays& a, u64 c, const Row& row, u32 mode,
                                            u64 s, double* sum) {
    if (a.wells.count == 0) return;
    // A voxel's index fits 32 bits (the cells' lists hold them so): 32-bit divisions.
    const u32 v = (u32)c, nx = (u32)a.g.nx, layer = (u32)a.g.layer;
    const u32 i = v % nx, j = v % layer / nx, k = v / layer;
    const u32 kv = level_of(a.cell, c);
    // A link of the row's level joins a node of that level where it is above the voxel's, and of
    // the voxel's level or the one below where not (a link's cells differ by a level at most):
    // a bin without such a node has none.
    const u32 l = row.level;
    const u32 want = l > kv ? 1u << l : (1u << kv) | (kv > 0 ? 1u << (kv - 1) : 0u);
    if ((a.bin_levels[bin_of(a.wells, i, j, k)] & want) == 0) return;
    const auto of_row = [&](u32 w) {
        const u32 kn = a.well_level[w];
        return (kn > kv ? kn : kv) == l;
    };
    for_each_covering(a.wells, i, j, k, a.tissue[c], of_row, [&](u32 w, double g) {
        const u64 n = a.g.voxels + a.wells.balls[w].node;
        double net;
        if (well_net(a, c, n, c, w, g, row, mode, s, &net)) *sum += net;
    });
}

// The flux into the node of the ball `w`, `b`, over the links of its box's row `at` of the level
// `l`, as `mode` says at the substep `s`, into `a.well_rows` by `a.row_lanes` threads (the least
// power of two not below the widest box along x, at most 32): each sums the voxels `x` of the row
// with `x % row_lanes` its lane in their order, and the lanes' sums are added in a fixed tree,
// the bits of 32 lanes' (the lanes past the box would add +0, and no lane's sum is -0); the first of the row's two values
// where the node is of the level, the second where it is of the level below (its links to voxels
// of the level). Every thread of the warp calls it, those past the box's rows with nothing to
// add.
__device__ __forceinline__ void well_row(const Arrays& a, u32 w, const Ball& b, u64 at, u32 l,
                                         u32 mode, u64 s) {
    const u64 n = a.g.voxels + b.node;
    const u32 kn = a.well_level[w];
    const Row row{l, 0, 0};
    const auto of_row = [&](u64 v) {
        const u32 kv = level_of(a.cell, v);
        return (kn > kv ? kn : kv) == l;
    };
    const u32 lanes = a.row_lanes;
    const u32 lane = threadIdx.x % lanes;
    const bool valid = at < (u64)b.size[1] * b.size[2];
    double sum = 0.0;
    const auto add = [&](u64 v, double g) {
        double net;
        if (well_net(a, n, n, v, w, g, row, mode, s, &net)) sum += net;
    };
    if (valid) for_each_link_of_row(a.wells, b, at, a.tissue, of_row, add, lane, lanes);
    for (u32 offset = lanes / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset, lanes);
    }
    if (valid && lane == 0) a.well_rows[2 * (b.rows + at) + (l - kn)] = sum;
}

// The flux into the node in slot `c` over its well links of the level of `row`, added to `sum`:
// the values of its wells' rows in `a.well_rows` (computed by [`well_row`] in the faces kernel of
// the event) of the rows `at` with `at % stride == first` of its wells' boxes, its wells in their
// order and the rows in theirs (every row for a thread alone, with `stride` 1). The first stage
// at a level's end reads the values the faces kernel of the level's start left: its `F0` reads
// the cells' values at the start of the interval, which no event between changes, so they have
// the bits a voxel's `WELLS_STAGE` computes again (a row's slot is written by events of one level
// only: the node's own level, or the level above it for its second slot).
__device__ __forceinline__ void node_wells(const Arrays& a, u64 c, const Row& row, u64 first,
                                           u64 stride, double* sum) {
    const u64 node = c - a.g.voxels;
    const u32 slot = row.level - level_of(a.cell, c);
    const u32 end = a.node_well_start[node + 1];
    u64 base = 0;
    for (u32 at = a.node_well_start[node]; at < end; ++at) {
        const Ball b = a.wells.balls[a.node_wells[at]];
        const u64 rows = (u64)b.size[1] * b.size[2];
        for (u64 r = (first + stride - base % stride) % stride; r < rows; r += stride) {
            *sum += a.well_rows[2 * (b.rows + r) + slot];
        }
        base += rows;
    }
}

// The net flux into the cell in slot `c` of `item` over `row` with the explicit links `links`,
// in double, the well links' fluxes as `mode` says at the substep `s`: summed by the thread in
// the order of the cell's row for a short row; by the block for a long row (a linked cell's), each
// thread over its share (the tissue faces and the explicit links strided, then its node's rows of
// its wells' boxes strided), the threads' sums added in a tree (every thread of the block calls
// it, with `shared` TRANSPORT_THREADS values).
__device__ __forceinline__ double row_net(const Item& item, u64 c, const Row& row,
                                          const Arrays& a, const u32* __restrict__ links,
                                          u32 mode, u64 s, double* shared) {
    const Grid& g = a.g;
    if (!item.block) {
        double sum = 0.0;
        if (c < g.voxels) {
            const u32 own = a.cell[c];
#pragma unroll
            for (u32 i = 0; i < 6; ++i) {
                const Tissue t = tissue_face(c, own, i, g, a.cell);
                if (t.exists && of_row(own & LEVEL_BITS, t, row)) {
                    sum += tissue_net(c, t, g, a.tflux);
                }
            }
        }
        u64 k = row.a;
        for (; k < row.b; ++k) {
            const u32 link = links[k];
            if ((link & ~SIGN) >= a.bound_at) break;
            const double q = (double)a.flux[link & ~SIGN];
            sum += (link & SIGN) ? -q : q;
        }
        if (c < g.voxels) {
            voxel_wells(a, c, row, mode, s, &sum);
        } else {
            node_wells(a, c, row, 0, 1, &sum);
        }
        for (; k < row.b; ++k) {
            const u32 link = links[k];
            const double q = (double)a.flux[link & ~SIGN];
            sum += (link & SIGN) ? -q : q;
        }
        return sum;
    }
    double sum = 0.0;
    if (item.active) {
        const u32 n = tissue_count(c, row, g, a.cell);
        const u64 total = n + (row.b - row.a);
        for (u64 k = threadIdx.x; k < total; k += TRANSPORT_THREADS) {
            sum += link_net(c, k, n, row, g, a.cell, a.tflux, links, a.flux);
        }
        if (c < g.voxels) {
            if (threadIdx.x == 0) voxel_wells(a, c, row, mode, s, &sum);
        } else {
            node_wells(a, c, row, threadIdx.x, TRANSPORT_THREADS, &sum);
        }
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

// The slot of the cell of `item`, and its row of the level `level`: a plain cell has no explicit
// links.
__device__ __forceinline__ u64 slot_of(const Item& item, const u32* plain, const u32* linked,
                                       const u32* below) {
    if (!item.linked) return plain[item.at];
    return item.list == 0 ? linked[item.at] : below[item.at];
}

__device__ __forceinline__ Row row_of(const Item& item, u32 level, const u32* own_offsets,
                                      const u32* fine_offsets) {
    if (!item.linked) return Row{level, 0, 0};
    const u32* offsets = item.list == 0 ? own_offsets : fine_offsets;
    return Row{level, offsets[item.at], offsets[item.at + 1]};
}

// Whether the thread writes the result of the cell of `item`: its own short row's, or the first
// thread of the block of a long row.
__device__ __forceinline__ bool writes(const Item& item) {
    return item.active && (!item.block || threadIdx.x == 0);
}

// The substep and the event the launch of the graph starts at, set before each of its launches;
// 0 and 0 for the launches outside a graph.
extern "C" __global__ void set_base(u64 s, u64 event, u64* base) {
    base[0] = s;
    base[1] = event;
}

// The tissue face towards +d of the voxel `v` where it is of level `l`, the higher of the levels
// of its two cells: `v` is a cell of the level, or of the level below with a face of the level
// (a cell below the level), so each face of the level is computed once, by its lower voxel. Its
// flux is kept oriented from the lower voxel to the upper one (the negated flux from the upwind
// cell to the downwind one where the flow runs towards -d, exactly).
__device__ __forceinline__ void tissue_flux(u64 v, u32 d, u32 l, u64 s, u32 end, u32 max,
                                            const Grid& g, double open,
                                            const unsigned char* __restrict__ cell,
                                            const float* __restrict__ tissue,
                                            const REAL* __restrict__ u,
                                            const REAL* __restrict__ stage,
                                            const REAL* __restrict__ predicted,
                                            const REAL* __restrict__ ceiling,
                                            const REAL* __restrict__ tflow, REAL* tflux) {
    const u32 own = cell[v];
    if ((own & FACE_BIT(d)) == 0) return;
    const u64 stride = stride_of(g, d);
    const u64 high = v + stride;
    const u32 high_byte = cell[high];
    const u32 low_level = own & LEVEL_BITS;
    const u32 high_level = high_byte & LEVEL_BITS;
    if ((low_level > high_level ? low_level : high_level) != l) return;
    const u64 at = (u64)d * g.voxels + v;
    const REAL q_signed = tflow[at];
    const bool back = signbit(q_signed);
    const u64 up = back ? high : v;
    const u64 down = back ? v : high;
    const u32 up_level = back ? high_level : low_level;
    const u32 down_level = back ? low_level : high_level;
    // The voxel behind the upwind one along the axis, where the face carries a flow.
    bool has_far = false;
    u64 far = 0;
    u32 far_level = 0;
    if (q_signed != (REAL)0) {
        if (back) {
            has_far = (high_byte & FACE_BIT(d)) != 0;
            far = high + stride;
            if (has_far) far_level = level_of(cell, far);
        } else if (v >= stride) {
            far = v - stride;
            const u32 far_byte = cell[far];
            has_far = (far_byte & FACE_BIT(d)) != 0;
            far_level = far_byte & LEVEL_BITS;
        }
    }
    const REAL a = read_of(up, up_level, l, s, end, max, u, stage, predicted, ceiling);
    const REAL b = read_of(down, down_level, l, s, end, max, u, stage, predicted, ceiling);
    const REAL c =
        has_far ? read_of(far, far_level, l, s, end, max, u, stage, predicted, ceiling) : (REAL)0;
    const REAL diffusive = (REAL)(open * hmean((double)tissue[v], (double)tissue[high]));
    const REAL q = face_flux(a, b, c, has_far, magnitude(q_signed), diffusive);
    const REAL oriented = back ? -q : q;
    tflux[at] = end ? (REAL)0.5 * (tflux[at] + oriented) : oriented;
}

// The fluxes of the faces of the level `e.l` at the substep `e.base[0] + e.s` of the base step:
// the tissue faces towards +x, +y and +z of its cells and of the cells below it (`e.r`), a
// thread per axis of each, all the cells' of one axis after another ([`tissue_flux`]), its
// explicit faces and its boundary faces (a thread each, in this order): at the start of the
// level's interval (`e.end` 0) the first stage's fluxes, at its end (`e.end` 1) the mean of the
// two stages' fluxes in place of the first's, each boundary face's amount `h (F0 + F1) / 2` added
// to its inflow where it is positive and to its outflow where not (a compensated sum each, two
// doubles). A boundary face's flux is at `a.bound_at + b` in `flux`; its outside concentration
// is that of its boundary at the event `e.base[1] + e.event`, `outside[event * boundaries +
// boundary]`; `steps[l]` is the level's step in s. Then, from the next whole block, the rows of
// the boxes of the balls whose node is of the level, or of the level below with a link to a voxel
// of the level (the entries `level_wells[level_well_start[l]..]`), `row_lanes` threads a row and
// the rows of one ball a block: the block `b` of the level is of the entry
// `block_entry[level_block_start[l] + b]`, whose first block is `entry_block[entry]`. Each sums
// the flux into the node over the row's links of the level ([`well_row`]), the first stage's at
// the start, the mean at the end, which the cells kernels sum for the node.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    faces(const Step e, const Arrays a) {
    const Cells& r = e.r;
    const u32 l = e.l;
    const u32 end = e.end;
    const u64 s = e.s + e.base[0];
    const u32 n_linked = r.short_n + r.long_n;
    const u32 n_blinked = r.bshort_n + r.blong_n;
    if (a.wells.count > 0) {
        // The blocks after those of the faces: the rows of the boxes of the level's wells,
        // `TRANSPORT_THREADS / row_lanes` rows a block of one well each.
        const u64 head = 3 * ((u64)r.plain_n + n_linked + r.bplain_n + n_blinked) + e.n_faces +
                         e.n_bound;
        const u64 block0 = (head + TRANSPORT_THREADS - 1) / TRANSPORT_THREADS;
        if (blockIdx.x >= block0) {
            const u32 b = (u32)(blockIdx.x - block0);
            const u32 first = a.level_block_start[l];
            // A launch of no cell and no row has a block all the same.
            if (b >= a.level_block_start[l + 1] - first) return;
            const u32 entry = a.block_entry[first + b];
            const u32 w = a.level_wells[entry];
            const u64 at = (u64)(b - a.entry_block[entry]) * (TRANSPORT_THREADS / a.row_lanes) +
                           threadIdx.x / a.row_lanes;
            well_row(a, w, a.wells.balls[w], at, l, end ? WELLS_MEAN : WELLS_START, s);
            return;
        }
    }
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 n_cells = (u64)r.plain_n + n_linked + r.bplain_n + n_blinked;
    if (i < 3 * n_cells) {
        const u32 d = (u32)(i / n_cells);
        u64 k = i - d * n_cells;
        u64 v;
        if (k < r.plain_n) {
            v = a.plain[r.plain0 + k];
        } else if ((k -= r.plain_n) < n_linked) {
            v = a.linked[r.linked0 + k];
        } else if ((k -= n_linked) < r.bplain_n) {
            v = a.plain[r.bplain0 + k];
        } else {
            v = a.below[r.below0 + (k - r.bplain_n)];
        }
        if (v < a.g.voxels) {
            tissue_flux(v, d, l, s, end, a.max, a.g, a.open, a.cell, a.tissue, a.u, a.stage,
                        a.predicted, a.ceiling, a.tflow, a.tflux);
        }
        return;
    }
    i -= 3 * n_cells;
    if (i < e.n_faces) {
        const u32 f = e.face0 + (u32)i;
        const REAL upwind = read(a.up[f], l, s, end, a.max, a.cell, a.u, a.stage, a.predicted,
                                 a.ceiling);
        const REAL downwind = read(a.down[f], l, s, end, a.max, a.cell, a.u, a.stage,
                                   a.predicted, a.ceiling);
        const u32 behind = a.far[f];
        const REAL c = behind == NONE ? (REAL)0
                                      : read(behind, l, s, end, a.max, a.cell, a.u, a.stage,
                                             a.predicted, a.ceiling);
        const REAL q =
            face_flux(upwind, downwind, c, behind != NONE, a.flow[f], a.diffusive[f]);
        a.flux[f] = end ? (REAL)0.5 * (a.flux[f] + q) : q;
        return;
    }
    if (i >= (u64)e.n_faces + e.n_bound) return;
    const u32 b = e.bound0 + (u32)(i - e.n_faces);
    // A boundary face's cell is of the level.
    const u32 c = a.bound_cell[b];
    const REAL inside = end ? a.stage[c] : a.u[c];
    const u64 at_event = e.base[1] + e.event;
    const REAL there = a.outside[at_event * a.boundaries + a.bound_of[b]];
    const REAL q_in = a.bound_flow[b];
    const REAL carried = q_in > (REAL)0 ? there : inside;
    const REAL q = q_in * carried + a.bound_diffusive[b] * (there - inside);
    const u64 at = (u64)a.bound_at + b;
    if (!end) {
        a.flux[at] = q;
        return;
    }
    const REAL mean = (REAL)0.5 * (a.flux[at] + q);
    a.flux[at] = mean;
    const double amount = a.steps[l] * (double)mean;
    if (amount >= 0.0) {
        neumaier_add(a.inflow + 2 * (u64)b, amount);
    } else {
        neumaier_add(a.outflow + 2 * (u64)b, -amount);
    }
}

// The first stage of the cells of the level `e.l` (the own cells of `e.r`; their rows of their
// level): `u* = u + (h (sum(+-F0) + d u) + R) / S` into `stage`, with the level's step `h`, the
// cell's continuity residual `d`, register `R` and storage `S`, in double and rounded to REAL.
// The compensation's amount over the stage, `sum_c h d_c (u_c + u*_c) / 2`, is added to the
// compensated sum of each block, `continuity[2 (e.block0 + block)]`, the block's terms added in a
// tree in double. Each cell keeps its value `u` in `predicted` for the update's well links.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    stage_cells(const Step e, const Arrays a) {
    __shared__ double shared[TRANSPORT_THREADS];
    __shared__ double terms[TRANSPORT_THREADS];
    const u32 l = e.l;
    const u64 s = e.s + e.base[0];
    const Item item = item_of(e.r);
    const double h = a.steps[l];
    double term = 0.0;
    if (item.active || item.block) {
        const u64 c = item.active ? slot_of(item, a.plain, a.linked, a.linked) : 0;
        const Row row =
            item.active ? row_of(item, l, a.own_offsets, a.own_offsets) : Row{l, 0, 0};
        const double sum = row_net(item, c, row, a, a.own_links, WELLS_STAGE, s, shared);
        if (writes(item)) {
            const double uc = (double)a.u[c];
            // The value at the start of the interval, which the update's well links read: the
            // cell's prediction is read by no level until the level's next start sets it.
            a.predicted[c] = a.u[c];
            const double d = a.residual[c];
            const double compensated = d * (0.5 * (uc + uc));
            const double s = (double)storage_of(c, a.g.voxels, a.tissue, a.node_storage,
                                                a.porosity, a.volume);
            const REAL next = (REAL)(uc + (h * (sum + compensated) + a.reg[c]) / s);
            a.stage[c] = next;
            term = h * (d * (0.5 * (uc + (double)next)));
        }
    }
    terms[threadIdx.x] = term;
    __syncthreads();
    for (u32 w = TRANSPORT_THREADS / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) terms[threadIdx.x] += terms[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        neumaier_add(a.continuity + 2 * ((u64)e.block0 + blockIdx.x), terms[0]);
    }
}

// The end of the step of the cells of the level `e.l` and of the cells of the level below with a
// face of the level (the own and the below cells of `e.r`), with the faces' mean fluxes: a cell
// of the level takes `u + (h (sum(+-F) + d (u + u*) / 2) + R) / S` with its stage `u*`, rounded
// to REAL toward zero, and its register keeps the amount the rounding left out; a cell of the
// level below adds `h sum(+-F)` of its faces of the level to its register.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    update_cells(const Step e, const Arrays a) {
    __shared__ double shared[TRANSPORT_THREADS];
    const u32 l = e.l;
    const u64 s = e.s + e.base[0];
    const Item item = item_of(e.r);
    if (!item.active && !item.block) return;
    const double h = a.steps[l];
    const u64 c = item.active ? slot_of(item, a.plain, a.linked, a.below) : 0;
    const Row row = item.active ? row_of(item, l, a.own_offsets, a.fine_offsets) : Row{l, 0, 0};
    const u32* links = item.list == 0 ? a.own_links : a.fine_links;
    const double sum = row_net(item, c, row, a, links, WELLS_MEAN, s, shared);
    if (!writes(item)) return;
    if (item.list == 0) {
        const double uc = (double)a.u[c];
        const double s = (double)storage_of(c, a.g.voxels, a.tissue, a.node_storage, a.porosity,
                                            a.volume);
        const double compensated = a.residual[c] * (0.5 * (uc + (double)a.stage[c]));
        const double next = uc + (h * (sum + compensated) + a.reg[c]) / s;
        const REAL rounded = toward_zero(next);
        a.u[c] = rounded;
        // The amount the rounding left out stays in the register, for the cell's next step: 0 in
        // double; in single below a unit of the last place of a float times the storage, of the
        // sign of `next`, so never negative for a cell that is not.
        a.reg[c] = (next - (double)rounded) * s;
        return;
    }
    a.reg[c] = a.reg[c] + h * sum;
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

// The predictions at the start of the interval of the level `e.l`, with the first stage's
// fluxes: each cell of the level (the own cells of `e.r`; none at the finest level) sets its
// prediction to `a = u + h (sum(+-F0) + d u) / S` and its ceiling; each cell of the level below
// with a face of the level (the below cells of `e.r`, where its interval starts here too) adds `2
// h sum(+-F0) / S` of its faces of the level, its prediction then a forward Euler step over its
// interval with all its faces. `own_rate` and `fine_rate` are `K / S` over a cell's faces of its
// own level and of the level above.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    predict_cells(const Step e, const Arrays a) {
    __shared__ double shared[TRANSPORT_THREADS];
    const u32 l = e.l;
    const u64 substep = e.s + e.base[0];
    const Item item = item_of(e.r);
    if (!item.active && !item.block) return;
    const double h = a.steps[l];
    const u64 c = item.active ? slot_of(item, a.plain, a.linked, a.below) : 0;
    const Row row = item.active ? row_of(item, l, a.own_offsets, a.fine_offsets) : Row{l, 0, 0};
    const u32* links = item.list == 0 ? a.own_links : a.fine_links;
    const double fluxes = row_net(item, c, row, a, links, WELLS_START, substep, shared);
    if (!writes(item)) return;
    const double s =
        (double)storage_of(c, a.g.voxels, a.tissue, a.node_storage, a.porosity, a.volume);
    if (item.list == 0) {
        const double u0 = (double)a.u[c];
        const double sum = fluxes + a.residual[c] * u0;
        const double next = u0 + h * sum / s;
        a.predicted[c] = (REAL)next;
        const double own_share = h * (double)a.own_rate[c];
        const double fine_share = h * (double)a.fine_rate[c];
        a.ceiling[c] = (REAL)ceiling_of(u0, next, own_share, fine_share);
        return;
    }
    a.predicted[c] = (REAL)((double)a.predicted[c] + 2.0 * h * fluxes / s);
}

// The first pass of the amount `sum_c (S_c u_c + R_c)` over the slots `begin..end` between base
// steps, with each cell's register `R_c` holding the amount its last rounding left out, in
// double (an empty slot adds 0): a partial sum per block into `partial` (DOT_BLOCKS values), the
// shape of the perfusion's dot product.
extern "C" __global__ void __launch_bounds__(DOT_THREADS)
    amount_partial(u64 begin, u64 end, const Arrays a, double* partial) {
    __shared__ double s[DOT_THREADS];
    double sum = 0.0;
    for (u64 i = begin + (u64)blockIdx.x * DOT_THREADS + threadIdx.x; i < end;
         i += (u64)DOT_BLOCKS * DOT_THREADS) {
        const double storage =
            (double)storage_of(i, a.g.voxels, a.tissue, a.node_storage, a.porosity, a.volume);
        sum += storage * (double)a.u[i] + a.reg[i];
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
