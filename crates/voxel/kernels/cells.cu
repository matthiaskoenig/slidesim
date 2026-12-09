// The cells of a voxel run on the device (crates/voxel/src/cells/gpu.rs): the coupled step of
// each voxel's cell model over a split step, one thread per slot, the CPU's reference
// `cells::coupling::couple` operation for operation (in double the same operations, so the same
// bits but where the cell model's libm calls differ from the host's); the start of the stored
// states; and the amounts in the cells per fixed brick of the grid (kernels/reduce.cuh), the
// CPU's `grid_sum` shape. Compiled without fused multiply-adds (--fmad=false).
//
// The program is the cell model's CUDA source (sbmlsim-core's `cuda` target, its per-point entry
// CELL_POINT a `static inline __host__ __device__` function of this translation unit), the
// model's constants the engine writes after it (the laws, the stored states, the parameters,
// the fixed compartments' litres, CELL_BILE_LINK, CELL_RTOL, CELL_LITRES_PER_UM3;
// crates/voxel/src/cells/gpu.rs), reduce.cuh and this file; common.cuh before them all. The
// engine defines CELL_POINT, CELL_N (the states), CELL_LINK (the state of the blood's linked
// species) and CELL_MAX_STEPS (the most step attempts of a voxel in a split step); CELL_BILE_LINK
// is the state of the bile's linked species, -1 without a bile link.
//
// The slots are the blood's transport's (kernels/sweep.cu): a slot whose word has the NODE bit is
// a node of the trees and holds no cell; a tissue cell's word is the bits of its tissue fraction,
// a `float` above 0, and its storage `blood * tissue * volume` in double. The stored states of
// the cells are `y[j * slots + s]` for the stored state j (the states but the linked ones,
// ascending) and the slot s, each cell's step `h[s]`, in REAL. With a bile link the bile's
// transport holds the voxel's bile at its own slot `bile_slot[s]`, of the storage `bile * tissue
// * volume`.
//
// The model's point parameters are its compartments in units of the voxel's volume (the CPU's
// `CellModel::point`): the blood `blood t`, the hepatocytes `(1 - blood - bile) t`, the bile
// `bile t` (CELL_BILE), each fixed compartment its litres over the voxel's, `litres / (volume
// CELL_LITRES_PER_UM3)`, then the study's parameters; the integrator's absolute tolerance is the
// argument `atol` (`CellModel::integration_atol`).
//
// A split step of the cells (`couple`): per tissue cell its blood amount `A` in double (`S u` in
// double; in single precision the transport's fixed-point amount over its scale, kernels/sweep.cu,
// 0 where it is below 0) and with a bile link its bile's `B` alike, of the bile's transport, the
// linked species `y[CELL_LINK] = REAL(A / volume)` and `y[CELL_BILE_LINK] = REAL(B / volume)` for
// the integrator, each law's total in double with the linked terms `w * A / volume` and `w * B /
// volume`, the integration over `[0, span]` of the model's time from the cell's step, the species
// below 0 set to 0, each law projected back onto its total by scaling its states but the linked
// ones, the bile `B' = volume y[CELL_BILE_LINK]`, `u_bile = REAL(B' / S_bile)` (0 where B' <= 0),
// the blood `A' = volume (T - sum_{k != CELL_LINK} w_k y_k) / w_link`, `u = REAL(A' / S)` (0 where
// A' <= 0); in single each field's fixed-point amount `rint(A' scale)` and `rint(B' scale_bile)`
// and the units the cells took from it, the old amount less the new, the warp's sum added to its
// transport's slots of the exchange (an integer atomic, whose sum has no order), so each
// transport's balance in fixed point stays exact. A cell whose integration fails changes nothing.
// The counts of the split step are integer atomics (`counts`): the failure as the least `slot <<
// 32 | status` (the integrator's status as it returns it, its 32 bits: 1 where the step fell below
// its least, 2 where the step attempts ran out, any other a status it does not define), the
// accepted and rejected step attempts, and the largest projection `|T - s| / max(T, atol sum_k
// |w_k|)` as the bits of a non-negative double, whose order is that of the doubles. No atomic adds
// a float and no value is written by two threads: a split step gives the same bits on every run.

#if !defined(CELL_POINT) || !defined(CELL_N) || !defined(CELL_LINK) || !defined(CELL_MAX_STEPS)
#error "CELL_POINT, CELL_N, CELL_LINK, CELL_MAX_STEPS: undefined (the engine defines them)"
#endif

// Whether the values are in single precision, with a fixed-point amount per slot.
constexpr bool CELL_SINGLE = sizeof(REAL) == 4;

// The slots of the transport's exchange with the cells (`transport::gpu::CONTINUITY_SLOTS`), which
// the transport's next step folds into their totals.
constexpr unsigned CELL_EXCHANGE_SLOTS = 1024;

// A slot's word: a node's bit (`transport::device_plan::NODE`); no slot (`transport::plan::NONE`).
constexpr u32 CELL_NODE = 0x80000000u;
constexpr u32 CELL_NONE = 0xffffffffu;

// The words of `counts`: the failure, the accepted and the rejected step attempts, the largest
// projection's bits (`cuda::memory::CELL_COUNTS`).
constexpr unsigned CELL_FAILURE = 0, CELL_ACCEPTED = 1, CELL_REJECTED = 2, CELL_PROJECTION = 3;

// The arguments of the kernels: the Rust `cells::gpu::CellsArg`, field for field, 8 bytes each.
struct Cells {
    u64 slots;         // the slots
    double blood;      // the blood's share of the tissue, the field's porosity
    double bile;       // the bile's share of the tissue, 0 without bile
    double volume;     // the volume of a voxel in um^3
    double span;       // the split step in the model's time, (t1 - t0) / time_unit_s
    double atol;       // the integrator's absolute tolerance, in units of the voxel's volume
    REAL* u;           // per slot: the blood's concentration in mM
    long long* amount; // per slot: the blood's amount in fixed point (single precision alone)
    double scale;      // the fixed point's units per mM um^3, 2^e (single precision alone)
    long long* exchanged;  // the transport's slots of the exchange (single precision alone)
    const u32* word;   // per slot: its word
    REAL* y;           // per stored state and slot: the stored states
    REAL* h;           // per slot: the cell's step in the model's time, 0 for an estimate
    u64* counts;       // the counts of the split step (above)
    REAL* bile_u;      // per bile slot: the bile's concentration in mM (with a bile link)
    long long* bile_amount;  // per bile slot: the bile's amount in fixed point (single alone)
    double bile_scale;       // the bile's fixed point's units per mM um^3 (single alone)
    long long* bile_exchanged;  // the bile's transport's slots of the exchange (single alone)
    const u32* bile_slot;  // per slot: the bile's slot of its voxel (with a bile link)
    u64* overflow;         // the blood's transport's overflow word (single precision alone)
    u64* bile_overflow;    // the bile's transport's overflow word (single precision alone)
};
static_assert(sizeof(Cells) == 21 * 8, "the Rust CellsArg");

// The units of the amount `x` mM um^3 at the scale `scale`, `rint(x scale)`, the word `overflow`
// set where they are not within 2^62 in magnitude (`sweep.cu`'s `FIXED_RANGE`: the cells fed the
// field past the concentrations its scale was set for), where `llrint` would saturate or wrap.
__device__ __forceinline__ long long cell_units(double x, double scale, u64* overflow) {
    const double y = x * scale;
    if (!(fabs(y) < 0x1p62)) *overflow = 1;
    return llrint(y);
}

// The size of the compartment of the stored state j in a cell of the tissue fraction t, in units
// of the voxel's volume: the blood's `blood t`, the hepatocytes' `(1 - blood - bile) t`, the
// bile's `bile t`, a fixed compartment's litres over the voxel's, or 1 for a state which is no
// species (the CPU's `cells::size`).
__device__ __forceinline__ double cell_size(const Cells& a, int j, double t) {
    switch (CELL_COMPARTMENT[j]) {
        case 1:
            return a.blood * t;
        case 2:
            return (1.0 - a.blood - a.bile) * t;
        case 3:
            return CELL_FIXED[j] / (a.volume * CELL_LITRES_PER_UM3);
        case 4:
            return a.bile * t;
        default:
            return 1.0;
    }
}

// The stored states of each tissue cell at their start (a species at its concentration in its
// compartment of the voxel, another state at its value) and its step 0, which the allocation
// gave: a thread per slot.
extern "C" __global__ void start(const Cells a) {
    const u64 s = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= a.slots) return;
    const u32 w = a.word[s];
    if (w & CELL_NODE) return;
    const double t = (double)slot_tissue(w);
    for (int j = 0; j < CELL_STORED_N; j++) {
        const double value = CELL_START_CONCENTRATION[j] ? CELL_START[j] * cell_size(a, j, t)
                                                         : CELL_START[j];
        a.y[(u64)j * a.slots + s] = (REAL)value;
    }
}

// What the coupled step of a cell gives the counts.
struct Counted {
    u64 accepted;       // the accepted step attempts
    u64 rejected;       // the rejected step attempts
    double projection;  // the largest |T - s| / max(T, atol sum |w|) of its projection, 0 for none
    long long taken;    // in single precision the fixed-point units taken from the blood
    long long bile_taken;  // in single precision the fixed-point units taken from the bile
};

// The coupled step of the tissue cell in slot `s` of the tissue fraction `t`, the CPU's `couple`
// (see the top of the file); a failure joins the counts' least.
__device__ Counted couple_cell(const Cells& a, u64 s, float t32) {
    Counted counted = {0, 0, 0.0, 0, 0};
    const double t = (double)t32;
    const double storage = a.blood * t * a.volume;
    REAL p[CELL_P];
    p[0] = (REAL)(a.blood * t);
    p[1] = (REAL)((1.0 - a.blood - a.bile) * t);
    int next = 2;
    if (CELL_BILE) p[next++] = (REAL)(a.bile * t);
    for (int f = 0; f < CELL_FIXED_N; f++) {
        p[next++] = (REAL)(CELL_FIXED_LITRES[f] / (a.volume * CELL_LITRES_PER_UM3));
    }
    for (int q = 0; next < CELL_P; next++, q++) p[next] = (REAL)CELL_PARAMETER[q];
    // In single precision the fixed-point amount, which the rounding of the transport's amounts
    // may leave a few units below 0 where the value is 0: taken as 0, so no law's total is below
    // 0 (its projection would turn the cell's states negative); the units the cells take are
    // booked from the amount as it was. The bile's alike, from its own transport.
    const long long units = CELL_SINGLE ? a.amount[s] : 0;
    const double amount =
        CELL_SINGLE ? (double)(units > 0 ? units : 0) / a.scale : storage * (double)a.u[s];
    const bool bile = CELL_BILE_LINK >= 0;
    const u64 bs = bile ? (u64)a.bile_slot[s] : 0;
    const double bile_storage = bile ? a.bile * t * a.volume : 0.0;
    const long long bile_units = bile && CELL_SINGLE ? a.bile_amount[bs] : 0;
    const double bile_amount =
        !bile         ? 0.0
        : CELL_SINGLE ? (double)(bile_units > 0 ? bile_units : 0) / a.bile_scale
                      : bile_storage * (double)a.bile_u[bs];
    REAL y[CELL_N];
    for (int k = 0; k < CELL_N; k++) y[k] = (REAL)0;
    for (int j = 0; j < CELL_STORED_N; j++) y[CELL_STORED[j]] = a.y[(u64)j * a.slots + s];
    // The linked terms of each total are the fields' amounts in double, not y[CELL_LINK] (in
    // single its rounding to `float` would move the voxel's total every split step).
    const double linked = amount / a.volume;
    const double bile_linked = bile_amount / a.volume;
    y[CELL_LINK] = (REAL)linked;
    if (bile) y[CELL_BILE_LINK] = (REAL)bile_linked;
    double totals[CELL_LAWS];
    for (int l = 0; l < CELL_LAWS; l++) {
        double total = 0.0;
        for (int i = CELL_LAW_START[l]; i < CELL_LAW_START[l + 1]; i++) {
            const int k = CELL_LAW_STATE[i];
            total += CELL_LAW_W[i] * (k == CELL_LINK        ? linked
                                      : k == CELL_BILE_LINK ? bile_linked
                                                            : (double)y[k]);
        }
        totals[l] = total;
    }
    REAL h = a.h[s];
    int status = 0;
    int steps[2] = {0, 0};
    CELL_POINT(0, 1, (REAL)0, (REAL)a.span, y, p, &h, &status, steps, (REAL)CELL_RTOL,
               (REAL)a.atol, CELL_MAX_STEPS);
    counted.accepted = (u64)steps[0];
    counted.rejected = (u64)steps[1];
    if (status != 0) {
        atomicMin(&a.counts[CELL_FAILURE], (s << 32) | (u64)(u32)status);
        return counted;
    }
    for (int k = 0; k < CELL_N; k++) {
        if (CELL_SPECIES[k] && y[k] < (REAL)0) y[k] = (REAL)0;
    }
    for (int l = 0; l < CELL_LAWS; l++) {
        double sum = 0.0;
        for (int i = CELL_LAW_START[l]; i < CELL_LAW_START[l + 1]; i++) {
            sum += CELL_LAW_W[i] * (double)y[CELL_LAW_STATE[i]];
        }
        if (sum > 0.0) {
            const double ratio = totals[l] / sum;
            for (int i = CELL_LAW_START[l]; i < CELL_LAW_START[l + 1]; i++) {
                const int k = CELL_LAW_STATE[i];
                if (k != CELL_LINK && k != CELL_BILE_LINK) y[k] = (REAL)((double)y[k] * ratio);
            }
            // The projection's move against the larger of the total and the law's floor, its
            // absolute tolerance: atol times the sum of its coefficients' magnitudes.
            double weights = 0.0;
            for (int i = CELL_LAW_START[l]; i < CELL_LAW_START[l + 1]; i++) {
                weights += fabs(CELL_LAW_W[i]);
            }
            const double least = a.atol * weights;
            const double moved = fabs(totals[l] - sum) / fmax(totals[l], least);
            counted.projection = fmax(counted.projection, moved);
        }
    }
    // The bile's term of the law as the bile holds it after the write-back.
    double bile_held = 0.0;
    if (bile) {
        // The bile takes the model's bile species as it is: not negative, its amount exact.
        const double after = a.volume * (double)y[CELL_BILE_LINK];
        const REAL ub = after <= 0.0 ? (REAL)0 : (REAL)(after / bile_storage);
        a.bile_u[bs] = ub;
        bile_held = (double)y[CELL_BILE_LINK];
        if (CELL_SINGLE) {
            const long long written = cell_units(after, a.bile_scale, a.bile_overflow);
            a.bile_amount[bs] = written;
            counted.bile_taken = bile_units - written;
            // In fixed point the bile holds its rounded amount, which the next split step reads:
            // the blood takes the rounding, so the voxel's pool keeps it.
            bile_held = (double)written / a.bile_scale / a.volume;
        }
    }
    double rest = 0.0, w_link = 0.0;
    for (int i = CELL_LAW_START[0]; i < CELL_LAW_START[1]; i++) {
        const int k = CELL_LAW_STATE[i];
        if (k == CELL_LINK) {
            w_link = CELL_LAW_W[i];
        } else {
            rest += CELL_LAW_W[i] * (k == CELL_BILE_LINK ? bile_held : (double)y[k]);
        }
    }
    const double blood = a.volume * (totals[0] - rest) / w_link;
    const REAL u = blood <= 0.0 ? (REAL)0 : (REAL)(blood / storage);
    a.u[s] = u;
    if (CELL_SINGLE) {
        const long long written = cell_units(blood, a.scale, a.overflow);
        a.amount[s] = written;
        counted.taken = units - written;
    }
    for (int j = 0; j < CELL_STORED_N; j++) a.y[(u64)j * a.slots + s] = y[CELL_STORED[j]];
    a.h[s] = h;
    return counted;
}

// A split step of every tissue cell, a thread per slot: the counts of a warp summed (integers)
// and maxed (the projection) across its lanes, then joined to `counts` by its lane 0.
extern "C" __global__ void couple(const Cells a) {
    const u64 s = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    Counted counted = {0, 0, 0.0, 0, 0};
    if (s < a.slots) {
        const u32 w = a.word[s];
        if (!(w & CELL_NODE)) counted = couple_cell(a, s, slot_tissue(w));
    }
    // Every thread of the warp is here: the launch is of whole warps.
    for (int offset = 16; offset > 0; offset /= 2) {
        counted.accepted += __shfl_down_sync(0xffffffffu, counted.accepted, offset);
        counted.rejected += __shfl_down_sync(0xffffffffu, counted.rejected, offset);
        counted.projection =
            fmax(counted.projection, __shfl_down_sync(0xffffffffu, counted.projection, offset));
        counted.taken += __shfl_down_sync(0xffffffffu, counted.taken, offset);
        counted.bile_taken += __shfl_down_sync(0xffffffffu, counted.bile_taken, offset);
    }
    if (threadIdx.x % 32 == 0) {
        if (counted.accepted > 0) atomicAdd(&a.counts[CELL_ACCEPTED], counted.accepted);
        if (counted.rejected > 0) atomicAdd(&a.counts[CELL_REJECTED], counted.rejected);
        if (counted.projection > 0.0) {
            atomicMax(&a.counts[CELL_PROJECTION], (u64)__double_as_longlong(counted.projection));
        }
        const u64 slot = (s / 32) % CELL_EXCHANGE_SLOTS;
        if (CELL_SINGLE && counted.taken != 0) {
            atomicAdd((unsigned long long*)&a.exchanged[slot], (unsigned long long)counted.taken);
        }
        if (CELL_SINGLE && counted.bile_taken != 0) {
            atomicAdd((unsigned long long*)&a.bile_exchanged[slot],
                      (unsigned long long)counted.bile_taken);
        }
    }
}

// The value of the amount q of the cell in slot `s`: a species' stored state, or (q =
// CELL_AMOUNTS - 1) the law of the links' states in the cell, `sum_{k in law, k not linked} (w_k
// / w_link) y_k`, in the order of the law.
__device__ __forceinline__ double cell_amount(const Cells& a, u64 s, int q) {
    if (q < CELL_AMOUNTS - 1) return (double)a.y[(u64)CELL_AMOUNT_STORED[q] * a.slots + s];
    double sum = 0.0;
    for (int i = 0; i < CELL_COUPLED_N; i++) {
        sum += CELL_COUPLED_W[i] * (double)a.y[(u64)CELL_COUPLED_STORED[i] * a.slots + s];
    }
    return sum;
}

// The amounts in the cells per fixed brick of the grid of nx by ny by nz voxels, a warp per
// brick (the bricks numbered x fastest): per brick and amount q its compensated sum over the
// voxels that hold a cell, `partials[2 (brick CELL_AMOUNTS + q)]` and the compensation after it,
// in the shape of reduce.cuh. `voxel_slot` is the slot of each voxel, CELL_NONE where it is no
// cell.
extern "C" __global__ void amounts(const Cells a, const u32* voxel_slot, u64 nx, u64 ny, u64 nz,
                                   double* partials) {
    const u64 thread = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 brick = thread / LANES;
    const unsigned lane = (unsigned)(thread % LANES);
    const u64 bx = (nx + BRICK - 1) / BRICK, by = (ny + BRICK - 1) / BRICK,
              bz = (nz + BRICK - 1) / BRICK;
    // A warp's threads leave together: the launch is of whole warps, a warp per brick.
    if (brick >= bx * by * bz) return;
    const unsigned long long dims[3] = {nx, ny, nz};
    unsigned int origin[3];
    brick_origin(brick, dims, origin);
    for (int q = 0; q < CELL_AMOUNTS; q++) {
        const Neumaier sum = brick_lane_sum(origin, dims, lane, [&](u64 v, bool* present) {
            const u32 s = voxel_slot[v];
            *present = s != CELL_NONE;
            return *present ? cell_amount(a, s, q) : 0.0;
        });
        const Neumaier total = brick_merge_lanes(sum);
        if (lane == 0) {
            const u64 at = 2 * (brick * CELL_AMOUNTS + q);
            partials[at] = total.sum;
            partials[at + 1] = total.compensation;
        }
    }
}

// Level 0 of the chunk `c` (common.cuh) of the image of the stored state j (kernels/pyramid.cu
// makes its coarse levels): per voxel its concentration in its compartment as a `float`, the
// state's value over its compartment's size in double (`cell_size`, the host's
// `cells::DeviceCells::each_state`), `f32::NAN`'s bits where the voxel holds no cell, the value
// is NaN or the voxel is outside the grid; a thread per value of the chunk. `voxel_slot` is the
// slot of each voxel, CELL_NONE where it is no cell.
extern "C" __global__ void state_level(const Cells a, const u32* voxel_slot, const LevelChunk c,
                                       u64 j, float* out) {
    const u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= c.count * LEVEL_BLOCK) return;
    const u64 v = chunk_voxel(c, t);
    const u32 s = v == NO_VOXEL ? CELL_NONE : voxel_slot[v];
    float value = __int_as_float(0x7fc00000);
    if (s != CELL_NONE) {
        const double t = (double)slot_tissue(a.word[s]);
        value = (float)((double)a.y[j * a.slots + s] / cell_size(a, (int)j, t));
        if (isnan(value)) value = __int_as_float(0x7fc00000);
    }
    out[t] = value;
}
