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
// fractions of its voxels, a tissue cell its storage from its own. The explicit faces (edges,
// well links) are grouped by level, and within a level by kind, the boundary faces by level; the
// explicit flux array holds the explicit faces' fluxes, then the boundary faces'. A linked cell
// (a node, a tissue cell with a well or bead link) finds its explicit faces through two
// compressed rows: those of its own level (`own`) and those of the level above its own
// (`fine`), whose fluxes go to its register. A link is the index of a face in the explicit flux
// array with the bit SIGN set where the cell is the face's upwind cell; a boundary face's flux
// enters its cell. A cell sums its tissue faces towards -z, -y, -x, +x, +y, +z, then its explicit
// links, in the order of the plan's row, as the CPU does.
//
// A level's event launches its faces' kernel (a thread per axis of each cell of the level and
// below it for its tissue face towards +d, then per explicit face, then per boundary face) and
// its cells' kernels (a thread per cell, a block per cell of a long row): no value is written by
// two threads, every sum runs in a fixed order, and no atomic adds a float. The kernels of the
// finer levels' events are captured into a CUDA graph once; a base step's step lengths (one per
// level) and the inflow concentrations at each event are read from the device (`steps`,
// `outside`), written before each base step, and a launch of the graph reads the substep and the
// event it starts at from `base`.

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

// The net flux into the cell in slot `c` of `item` over `row`, in double: summed by the thread
// in their order for a short row, by the block in a tree of its strided sums for a long row
// (every thread of the block calls it, with `shared` TRANSPORT_THREADS values).
__device__ __forceinline__ double row_net(const Item& item, u64 c, const Row& row, const Grid& g,
                                          const unsigned char* __restrict__ cell,
                                          const REAL* __restrict__ tflux,
                                          const u32* __restrict__ links,
                                          const REAL* __restrict__ flux, double* shared) {
    if (!item.block) {
        double sum = 0.0;
        if (c < g.voxels) {
            const u32 own = cell[c];
#pragma unroll
            for (u32 i = 0; i < 6; ++i) {
                const Tissue t = tissue_face(c, own, i, g, cell);
                if (t.exists && of_row(own & LEVEL_BITS, t, row)) {
                    sum += tissue_net(c, t, g, tflux);
                }
            }
        }
        for (u64 k = row.a; k < row.b; ++k) {
            const u32 link = links[k];
            const double q = (double)flux[link & ~SIGN];
            sum += (link & SIGN) ? -q : q;
        }
        return sum;
    }
    double sum = 0.0;
    if (item.active) {
        const u32 n = tissue_count(c, row, g, cell);
        const u64 total = n + (row.b - row.a);
        for (u64 k = threadIdx.x; k < total; k += TRANSPORT_THREADS) {
            sum += link_net(c, k, n, row, g, cell, tflux, links, flux);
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

// The fluxes of the faces of level `l` at substep `base[0] + s` of the base step of `max`
// levels: the tissue faces towards +x, +y and +z of its cells and of the cells below it (its
// plain cells from `plain0` in `plain`, its linked cells from `linked0` in `linked`, the plain
// cells below it from `bplain0` in `plain` and the linked ones from `below0` in `below`), a
// thread per axis of each, all the cells' of one axis after another ([`tissue_flux`]), its
// `n_faces` explicit faces from `face0` and its `n_bound` boundary faces from `bound0` (a
// thread each, in this order): at the start of the level's interval (`end` 0) the first stage's
// fluxes, at its end (`end` 1) the mean of the two stages' fluxes in place of the first's, each
// boundary face's amount `h (F0 + F1) / 2` added to its inflow where it is positive and to its
// outflow where not (a compensated sum each, two doubles). A boundary face's flux is at `bound_at
// + b` in `flux`; its outside concentration is that of its boundary at the event `base[1] +
// event`, `outside[event * boundaries + boundary]`; `steps[l]` is the level's step in s.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    faces(u32 n_plain, u32 plain0, u32 n_linked, u32 linked0, u32 n_bplain, u32 bplain0,
          u32 n_blinked, u32 below0, u32 n_faces, u32 face0,
          u32 n_bound, u32 bound0, u32 bound_at, u32 l, u64 s, u32 end, u32 max, u32 event,
          u32 boundaries, Grid g, double open, const u64* __restrict__ base,
          const double* __restrict__ steps, const REAL* __restrict__ outside,
          const unsigned char* __restrict__ cell, const float* __restrict__ tissue,
          const u32* __restrict__ plain, const u32* __restrict__ linked,
          const u32* __restrict__ below, const REAL* __restrict__ u,
          const REAL* __restrict__ stage, const REAL* __restrict__ predicted,
          const REAL* __restrict__ ceiling, const REAL* __restrict__ tflow, REAL* tflux,
          const u32* __restrict__ up,
          const u32* __restrict__ down, const u32* __restrict__ far,
          const REAL* __restrict__ flow, const REAL* __restrict__ diffusive,
          const u32* __restrict__ bound_cell, const u32* __restrict__ bound_of,
          const REAL* __restrict__ bound_flow, const REAL* __restrict__ bound_diffusive,
          REAL* flux, double* inflow, double* outflow) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    s += base[0];
    const u64 n_cells = (u64)n_plain + n_linked + n_bplain + n_blinked;
    if (i < 3 * n_cells) {
        const u32 d = (u32)(i / n_cells);
        u64 k = i - d * n_cells;
        u64 v;
        if (k < n_plain) {
            v = plain[plain0 + k];
        } else if ((k -= n_plain) < n_linked) {
            v = linked[linked0 + k];
        } else if ((k -= n_linked) < n_bplain) {
            v = plain[bplain0 + k];
        } else {
            v = below[below0 + (k - n_bplain)];
        }
        if (v < g.voxels) {
            tissue_flux(v, d, l, s, end, max, g, open, cell, tissue, u, stage, predicted,
                        ceiling, tflow, tflux);
        }
        return;
    }
    i -= 3 * n_cells;
    if (i < n_faces) {
        const u32 f = face0 + (u32)i;
        const REAL a = read(up[f], l, s, end, max, cell, u, stage, predicted, ceiling);
        const REAL b = read(down[f], l, s, end, max, cell, u, stage, predicted, ceiling);
        const u32 behind = far[f];
        const REAL c = behind == NONE
                           ? (REAL)0
                           : read(behind, l, s, end, max, cell, u, stage, predicted, ceiling);
        const REAL q = face_flux(a, b, c, behind != NONE, flow[f], diffusive[f]);
        flux[f] = end ? (REAL)0.5 * (flux[f] + q) : q;
        return;
    }
    if (i >= (u64)n_faces + n_bound) return;
    const u32 b = bound0 + (u32)(i - n_faces);
    // A boundary face's cell is of the level.
    const u32 c = bound_cell[b];
    const REAL inside = end ? stage[c] : u[c];
    const u64 at_event = base[1] + event;
    const REAL there = outside[at_event * boundaries + bound_of[b]];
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

// The first stage of the cells of level `l` (the own cells of `r`; their rows of their level):
// `u* = u + (h (sum(+-F0) + d u) + R) / S` into `stage`, with the level's step `h`, the cell's
// continuity residual `d`, register `R` and storage `S`, in double and rounded to REAL. The
// compensation's amount over the stage, `sum_c h d_c (u_c + u*_c) / 2`, is added to the
// compensated sum of each block, `continuity[2 (block0 + block)]`, the block's terms added in a
// tree in double.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    stage_cells(Cells r, u32 l, u32 block0, Grid g, double porosity, double volume,
                const double* __restrict__ steps, const unsigned char* __restrict__ cell,
                const float* __restrict__ tissue, const REAL* __restrict__ node_storage,
                const REAL* __restrict__ tflux, const u32* __restrict__ plain,
                const u32* __restrict__ linked, const u32* __restrict__ own_offsets,
                const u32* __restrict__ own_links, const REAL* __restrict__ flux,
                const REAL* __restrict__ u, const double* __restrict__ reg,
                const double* __restrict__ residual, REAL* stage, double* continuity) {
    __shared__ double shared[TRANSPORT_THREADS];
    __shared__ double terms[TRANSPORT_THREADS];
    const Item item = item_of(r);
    const double h = steps[l];
    double term = 0.0;
    if (item.active || item.block) {
        const u64 c = item.active ? slot_of(item, plain, linked, linked) : 0;
        const Row row = item.active ? row_of(item, l, own_offsets, own_offsets) : Row{l, 0, 0};
        const double sum =
            row_net(item, c, row, g, cell, tflux, own_links, flux, shared);
        if (writes(item)) {
            const double uc = (double)u[c];
            const double d = residual[c];
            const double compensated = d * (0.5 * (uc + uc));
            const double s = (double)storage_of(c, g.voxels, tissue, node_storage, porosity,
                                                volume);
            const REAL next = (REAL)(uc + (h * (sum + compensated) + reg[c]) / s);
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

// The end of the step of the cells of level `l` and of the cells of level `l - 1` with a face of
// level `l` (the own and the below cells of `r`), with the faces' mean fluxes: a cell of the
// level takes `u + (h (sum(+-F) + d (u + u*) / 2) + R) / S` with its stage `u*`, rounded to REAL
// toward zero, and its register keeps the amount the rounding left out; a cell of the level
// below adds `h sum(+-F)` of its faces of level `l` to its register.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    update_cells(Cells r, u32 l, Grid g, double porosity, double volume,
                 const double* __restrict__ steps, const unsigned char* __restrict__ cell,
                 const float* __restrict__ tissue, const REAL* __restrict__ node_storage,
                 const REAL* __restrict__ tflux, const u32* __restrict__ plain,
                 const u32* __restrict__ linked, const u32* __restrict__ own_offsets,
                 const u32* __restrict__ own_links, const u32* __restrict__ below,
                 const u32* __restrict__ fine_offsets, const u32* __restrict__ fine_links,
                 const REAL* __restrict__ flux, const REAL* __restrict__ stage,
                 const double* __restrict__ residual, REAL* u, double* reg) {
    __shared__ double shared[TRANSPORT_THREADS];
    const Item item = item_of(r);
    if (!item.active && !item.block) return;
    const double h = steps[l];
    const u64 c = item.active ? slot_of(item, plain, linked, below) : 0;
    const Row row = item.active ? row_of(item, l, own_offsets, fine_offsets) : Row{l, 0, 0};
    const u32* links = item.list == 0 ? own_links : fine_links;
    const double sum = row_net(item, c, row, g, cell, tflux, links, flux, shared);
    if (!writes(item)) return;
    if (item.list == 0) {
        const double uc = (double)u[c];
        const double s =
            (double)storage_of(c, g.voxels, tissue, node_storage, porosity, volume);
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

// The predictions at the start of the interval of level `l`, with the first stage's fluxes: each
// cell of the level (the own cells of `r`; none at the finest level) sets its prediction to `a =
// u + h (sum(+-F0) + d u) / S` and its ceiling; each cell of level `l - 1` with a face of level
// `l` (the below cells of `r`, where its interval starts here too) adds `2 h sum(+-F0) / S` of
// its faces of level `l`, its prediction then a forward Euler step over its interval with all
// its faces. `own_rate` and `fine_rate` are `K / S` over a cell's faces of its own level and of
// the level above.
extern "C" __global__ void __launch_bounds__(TRANSPORT_THREADS)
    predict_cells(Cells r, u32 l, Grid g, double porosity, double volume,
                  const double* __restrict__ steps, const unsigned char* __restrict__ cell,
                  const float* __restrict__ tissue, const REAL* __restrict__ node_storage,
                  const REAL* __restrict__ tflux, const u32* __restrict__ plain,
                  const u32* __restrict__ linked, const u32* __restrict__ own_offsets,
                  const u32* __restrict__ own_links, const u32* __restrict__ below,
                  const u32* __restrict__ fine_offsets, const u32* __restrict__ fine_links,
                  const REAL* __restrict__ flux, const REAL* __restrict__ u,
                  const double* __restrict__ residual, const REAL* __restrict__ own_rate,
                  const REAL* __restrict__ fine_rate, REAL* predicted, REAL* ceiling) {
    __shared__ double shared[TRANSPORT_THREADS];
    const Item item = item_of(r);
    if (!item.active && !item.block) return;
    const double h = steps[l];
    const u64 c = item.active ? slot_of(item, plain, linked, below) : 0;
    const Row row = item.active ? row_of(item, l, own_offsets, fine_offsets) : Row{l, 0, 0};
    const u32* links = item.list == 0 ? own_links : fine_links;
    const double fluxes = row_net(item, c, row, g, cell, tflux, links, flux, shared);
    if (!writes(item)) return;
    const double s = (double)storage_of(c, g.voxels, tissue, node_storage, porosity, volume);
    if (item.list == 0) {
        const double u0 = (double)u[c];
        const double sum = fluxes + residual[c] * u0;
        const double a = u0 + h * sum / s;
        predicted[c] = (REAL)a;
        const double own_share = h * (double)own_rate[c];
        const double fine_share = h * (double)fine_rate[c];
        ceiling[c] = (REAL)ceiling_of(u0, a, own_share, fine_share);
        return;
    }
    predicted[c] = (REAL)((double)predicted[c] + 2.0 * h * fluxes / s);
}

// The first pass of the amount `sum_c (S_c u_c + R_c)` over the slots `begin..end` between base
// steps, with each cell's register `R_c` holding the amount its last rounding left out, in
// double (an empty slot adds 0): a partial sum per block into `partial` (DOT_BLOCKS values), the
// shape of the perfusion's dot product.
extern "C" __global__ void __launch_bounds__(DOT_THREADS)
    amount_partial(u64 begin, u64 end, u64 voxels, double porosity, double volume,
                   const float* tissue, const REAL* node_storage, const REAL* u,
                   const double* reg, double* partial) {
    __shared__ double s[DOT_THREADS];
    double sum = 0.0;
    for (u64 i = begin + (u64)blockIdx.x * DOT_THREADS + threadIdx.x; i < end;
         i += (u64)DOT_BLOCKS * DOT_THREADS) {
        const double storage =
            (double)storage_of(i, voxels, tissue, node_storage, porosity, volume);
        sum += storage * (double)u[i] + reg[i];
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
