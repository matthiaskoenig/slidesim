// The cells of a voxel run on the device (crates/voxel/src/cells/gpu.rs): the coupled step of
// each voxel's cell model over a split step, one thread per slot, the CPU's reference
// `cells::coupling::couple` operation for operation (in double the same operations, so the same
// bits but where the cell model's libm calls differ from the host's); the start of the stored
// states; the amounts in the cells and what the cells gave each field in no law per fixed brick
// of the grid (kernels/reduce.cuh), the CPU's `grid_sum` shape. Compiled without fused
// multiply-adds (--fmad=false).
//
// The program is the cell model's CUDA source (sbmlsim-core's `cuda` target, its per-point entry
// CELL_POINT a `static inline __host__ __device__` function of this translation unit), the
// model's constants the engine writes after it (the links, the laws, the stored states, the
// parameters, the fixed compartments' litres, CELL_RTOL, CELL_LITRES_PER_UM3;
// crates/voxel/src/cells/gpu.rs), reduce.cuh and this file; common.cuh before them all. The
// engine defines CELL_POINT, CELL_N (the states) and CELL_MAX_STEPS (the most step attempts of a
// voxel in a split step), and compiles with -default-device (the coupling's loops are lambdas).
//
// The links (`CellModel::links`, in their order): CELL_LINKS of them, each its linked species'
// state CELL_LINK_STATE[l], its field's phase CELL_LINK_PHASE[l] (0 the blood, 1 the bile),
// whether it closes its law CELL_LINK_CLOSES[l], and its place among the links in no law
// CELL_LINK_UNLAWED[l] (-1 for a link in a law; CELL_UNLAWED of them); per state whether it is
// linked, CELL_LINKED[k]; per law its closing link CELL_LAW_CLOSING[j] (-1 for none). These, the
// laws (CELL_LAW_START, CELL_LAW_STATE, CELL_LAW_W), the stored states (CELL_STORED) and the
// species (CELL_SPECIES) are `constexpr` and read at compile-time indices alone (`cell_for`): so
// the coupling keeps its values per state and per link in registers, no local memory.
//
// The slots are those of the blood's flows (kernels/sweep.cu), which every field of the blood
// phase shares: a slot whose word has the NODE bit is a node of the trees and holds no cell; a
// tissue cell's word is the bits of its tissue fraction, a `float` above 0. The stored states of
// the cells are `y[j * slots + s]` for the stored state j (the states but the linked ones,
// ascending) and the slot s, each cell's step `h[s]`, in REAL. Each link's field is read and
// written through its `LinkArgs`: of the blood phase at the slot s, of the bile at its flows'
// slot of the voxel, `slot[s]`; the storage of a cell in a field is `blood * tissue * volume`, or
// `bile * tissue * volume` in the bile.
//
// The model's point parameters are its compartments in units of the voxel's volume (the CPU's
// `CellModel::point`): the blood `blood t`, the hepatocytes `(1 - blood - bile) t`, the bile
// `bile t` (CELL_BILE), each fixed compartment its litres over the voxel's, `litres / (volume
// CELL_LITRES_PER_UM3)`, then the study's parameters: a number CELL_PARAMETER[q], or where
// CELL_PARAMETER_MAPPED[q] = m >= 0 (a table over the lobules' zonation) the slot's own value
// `mapped[m * slots + s]`, which the host computed in double from the voxel's zonation
// (`CellModel::mapped_at`) and rounded to REAL; the integrator's absolute tolerance is the
// argument `atol` (`CellModel::integration_atol`).
//
// A split step of the cells (`couple`): per tissue cell and link its field's amount `A_l` in
// double (`S u` in double; in single precision the transport's fixed-point amount over its scale,
// kernels/sweep.cu, 0 where it is below 0), the linked species `y[state_l] = REAL(A_l / volume)`
// for the integrator, each law's total in double with each linked term `w A_l / volume`, the
// integration over `[0, span]` of the model's time from the cell's step, the species below 0 set
// to 0, each law projected back onto its total by scaling its states but its closing link (so
// the closing link's remainder is `T y_c / s >= 0`, up to the other links' rounding); then
// each link that does not close its law (in link order) takes the model's species,
// `A_l' = volume y[state_l]`, and the closing link `c` of each law what the law leaves for it,
// `A_c' = volume (T - sum_{k != c} w_k y'_k) / w_c`, `y'_k` of another link the value its
// written-back amount gives (in single after the rounding of its fixed point); each written back
// `u = REAL(A' / S)` (0 where A' <= 0), in single its fixed-point amount `rint(A' scale)` and the
// units the cells took from it, the old amount less the new, the warp's sum added to its
// transport's slots of the exchange (an integer atomic, whose sum has no order), so each
// transport's balance in fixed point stays exact. For a link in no law the cell writes what it
// gave the field, `S u' - S u` (in single the units written less those read over the scale), to
// `gave`, which `gave_sums` sums per fixed brick. A cell whose integration fails changes nothing
// (what it gave is 0). The counts of the split step are integer atomics (`counts`): the failure
// as the least `slot << 32 | status` (the integrator's status as it returns it, its 32 bits: 1
// where the step fell below its least, 2 where the step attempts ran out, any other a status it
// does not define), the accepted and rejected step attempts, and the largest projection
// `|T - s| / max(T, atol sum_k |w_k|)` as the bits of a non-negative double, whose order is that
// of the doubles. No atomic adds a float and no value is written by two threads: a split step
// gives the same bits on every run.

#if !defined(CELL_POINT) || !defined(CELL_N) || !defined(CELL_MAX_STEPS)
#error "CELL_POINT, CELL_N, CELL_MAX_STEPS: undefined (the engine defines them)"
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

// The field of a link: the Rust `cells::gpu::LinkArg`, field for field, 8 bytes each, a table of
// one per link in device memory.
struct LinkArgs {
    REAL* u;               // per slot of its flows: the field's concentration in mM
    long long* amount;     // per slot: its amount in fixed point (single precision alone)
    double scale;          // its fixed point's units per mM um^3, 2^e (single precision alone)
    long long* exchanged;  // its transport's slots of the exchange (single precision alone)
    u64* overflow;         // its transport's overflow word (single precision alone)
    const u32* slot;       // per slot of the cells: the field's slot of the voxel; null for the
                           // blood's, whose flows are the cells'
};
static_assert(sizeof(LinkArgs) == 6 * 8, "the Rust LinkArg");

// The arguments of the kernels: the Rust `cells::gpu::CellsArg`, field for field, 8 bytes each.
struct Cells {
    u64 slots;              // the slots
    double blood;           // the blood's share of the tissue, the porosity of its fields
    double bile;            // the bile's share of the tissue, 0 without bile
    double volume;          // the volume of a voxel in um^3
    double span;            // the split step in the model's time, (t1 - t0) / time_unit_s
    double atol;            // the integrator's absolute tolerance, in units of the voxel's volume
    const LinkArgs* links;  // per link: its field
    double* gave;           // per link in no law and slot: what the cell gave its field in the
                            // last split step in mM um^3
    const u32* word;        // per slot: its word
    REAL* y;                // per stored state and slot: the stored states
    REAL* h;                // per slot: the cell's step in the model's time, 0 for an estimate
    u64* counts;            // the counts of the split step (above)
    const REAL* mapped;     // per mapped parameter and slot: its value in the slot's voxel; null
                            // without mapped parameters
};
static_assert(sizeof(Cells) == 13 * 8, "the Rust CellsArg");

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
    u64 accepted;                 // the accepted step attempts
    u64 rejected;                 // the rejected step attempts
    double projection;            // the largest |T - s| / max(T, atol sum |w|), 0 for none
    long long taken[CELL_LINKS];  // in single precision the fixed-point units taken per link
};

// The field of a link of a tissue cell as the cell reads it: its slot in the field's flows, its
// storage in um^3, in single its fixed-point units, and its amount in mM um^3 in double.
struct Linked {
    u64 at;
    double storage;
    long long units;
    double amount;
};

// A compile-time index for `cell_for`.
template <int I>
struct CellIndex {
    static constexpr int value = I;
};

// `f(CellIndex<i>{})` for each i from B to E - 1 in order, each i a compile-time constant: the
// coupling reads the model's tables (`constexpr`, crates/voxel/src/cells/gpu.rs) only at such
// indices, so every value it keeps per state or per link stays in registers, as no index of an
// array is known only at run time (one would put the array in local memory).
template <int B, int E, typename F>
__device__ __forceinline__ void cell_for(F&& f) {
    if constexpr (B < E) {
        f(CellIndex<B>{});
        cell_for<B + 1, E>(f);
    }
}

// The amount `after` in mM um^3 written back to the field of the link L of the cell in slot `s`,
// read as `field` (the CPU's `write_back`): its concentration `REAL(after / storage)`, 0 where
// `after <= 0`; in single its fixed-point amount `rint(after scale)` and the units taken, the
// units read less those written, into `taken`; for a link in no law what the cell gave the field
// into `gave`. Returns the linked species as the field holds it, in units of the voxel's volume,
// for the closing links' remainders: `y` as it is in double, in single the fixed-point amount
// written over its scale and the volume.
template <int L>
__device__ __forceinline__ double cell_write_back(const Cells& a, u64 s, const Linked& field,
                                                  double after, REAL y, long long* taken) {
    const LinkArgs& k = a.links[L];
    const REAL u = after <= 0.0 ? (REAL)0 : (REAL)(after / field.storage);
    k.u[field.at] = u;
    double held = (double)y;
    double gave = field.storage * (double)u - field.amount;
    if (CELL_SINGLE) {
        const long long written = cell_units(after, k.scale, k.overflow);
        k.amount[field.at] = written;
        *taken = field.units - written;
        gave = (double)(written - field.units) / k.scale;
        held = (double)written / k.scale / a.volume;
    }
    constexpr int unlawed = CELL_LINK_UNLAWED[L];
    if constexpr (unlawed >= 0) a.gave[(u64)unlawed * a.slots + s] = gave;
    return held;
}

// The coupled step of the tissue cell in slot `s` of the tissue fraction `t`, the CPU's `couple`
// (see the top of the file); a failure joins the counts' least.
__device__ __forceinline__ Counted couple_cell(const Cells& a, u64 s, float t32) {
    Counted counted = {0, 0, 0.0, {}};
    const double t = (double)t32;
    REAL p[CELL_P];
    p[0] = (REAL)(a.blood * t);
    p[1] = (REAL)((1.0 - a.blood - a.bile) * t);
    int next = 2;
    if (CELL_BILE) p[next++] = (REAL)(a.bile * t);
    for (int f = 0; f < CELL_FIXED_N; f++) {
        p[next++] = (REAL)(CELL_FIXED_LITRES[f] / (a.volume * CELL_LITRES_PER_UM3));
    }
    for (int q = 0; next < CELL_P; next++, q++) {
        const int m = CELL_PARAMETER_MAPPED[q];
        p[next] = m >= 0 ? a.mapped[(u64)m * a.slots + s] : (REAL)CELL_PARAMETER[q];
    }
    // Each field's amount in double. In single precision the fixed-point amount, which the
    // rounding of the transport's amounts may leave a few units below 0 where the value is 0:
    // taken as 0, so no law's total is below 0 (its projection would turn the cell's states
    // negative); the units the cells take are booked from the amount as it was.
    Linked fields[CELL_LINKS];
    cell_for<0, CELL_LINKS>([&](auto li) {
        constexpr int l = decltype(li)::value;
        const LinkArgs& k = a.links[l];
        Linked& field = fields[l];
        field.at = k.slot != nullptr ? (u64)k.slot[s] : s;
        constexpr int phase = CELL_LINK_PHASE[l];
        field.storage = (phase ? a.bile : a.blood) * t * a.volume;
        field.units = CELL_SINGLE ? k.amount[field.at] : 0;
        field.amount = CELL_SINGLE ? (double)(field.units > 0 ? field.units : 0) / k.scale
                                   : field.storage * (double)k.u[field.at];
        // A cell which fails gives its field nothing.
        constexpr int unlawed = CELL_LINK_UNLAWED[l];
        if constexpr (unlawed >= 0) a.gave[(u64)unlawed * a.slots + s] = 0.0;
    });
    // Per state its value, and for a linked state its field's amount over the volume.
    REAL y[CELL_N];
    double linked[CELL_N];
    cell_for<0, CELL_N>([&](auto ki) { y[decltype(ki)::value] = (REAL)0; });
    cell_for<0, CELL_STORED_N>([&](auto ji) {
        constexpr int j = decltype(ji)::value;
        constexpr int k = CELL_STORED[j];
        y[k] = a.y[(u64)j * a.slots + s];
    });
    cell_for<0, CELL_LINKS>([&](auto li) {
        constexpr int l = decltype(li)::value;
        constexpr int k = CELL_LINK_STATE[l];
        const double x = fields[l].amount / a.volume;
        linked[k] = x;
        y[k] = (REAL)x;
    });
    // The value of the state K in a law's sum: a linked state's from `linked`, another's from y.
    const auto term = [&](auto ki) -> double {
        constexpr int k = decltype(ki)::value;
        if constexpr (CELL_LINKED[k]) {
            return linked[k];
        } else {
            return (double)y[k];
        }
    };
    // The linked terms of each total are the fields' amounts in double, not y[link] (in single
    // its rounding to `float` would move the voxel's total every split step).
    double totals[CELL_LAWS > 0 ? CELL_LAWS : 1];
    cell_for<0, CELL_LAWS>([&](auto ji) {
        constexpr int j = decltype(ji)::value;
        double total = 0.0;
        cell_for<CELL_LAW_START[j], CELL_LAW_START[j + 1]>([&](auto ii) {
            constexpr int i = decltype(ii)::value;
            constexpr double w = CELL_LAW_W[i];
            total += w * term(CellIndex<CELL_LAW_STATE[i]>{});
        });
        totals[j] = total;
    });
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
    cell_for<0, CELL_N>([&](auto ki) {
        constexpr int k = decltype(ki)::value;
        if constexpr (CELL_SPECIES[k]) {
            if (y[k] < (REAL)0) y[k] = (REAL)0;
        }
    });
    cell_for<0, CELL_LAWS>([&](auto ji) {
        constexpr int j = decltype(ji)::value;
        constexpr int b = CELL_LAW_START[j], e = CELL_LAW_START[j + 1];
        double sum = 0.0;
        cell_for<b, e>([&](auto ii) {
            constexpr int i = decltype(ii)::value;
            constexpr int k = CELL_LAW_STATE[i];
            constexpr double w = CELL_LAW_W[i];
            sum += w * (double)y[k];
        });
        if (sum > 0.0) {
            // Every state of the law but its closing link, the links that do not close included
            // (the CPU's order): scaling the cell's states alone would leave such a link its share
            // of the clamp's excess where s > T, the remainder below 0 where the closing field is
            // drained.
            const double ratio = totals[j] / sum;
            constexpr int c = CELL_LAW_CLOSING[j];
            constexpr int closing = c >= 0 ? CELL_LINK_STATE[c] : -1;
            cell_for<b, e>([&](auto ii) {
                constexpr int k = CELL_LAW_STATE[decltype(ii)::value];
                if constexpr (k != closing) y[k] = (REAL)((double)y[k] * ratio);
            });
            // The projection's move against the larger of the total and the law's floor, its
            // absolute tolerance: atol times the sum of its coefficients' magnitudes.
            double weights = 0.0;
            cell_for<b, e>([&](auto ii) {
                constexpr double w = CELL_LAW_W[decltype(ii)::value];
                weights += fabs(w);
            });
            const double least = a.atol * weights;
            const double moved = fabs(totals[j] - sum) / fmax(totals[j], least);
            counted.projection = fmax(counted.projection, moved);
        }
    });
    // The links that do not close their law (or are in none) take the model's species as it is:
    // not negative, its amount exact; each linked state as its field then holds it (`linked`).
    cell_for<0, CELL_LINKS>([&](auto li) {
        constexpr int l = decltype(li)::value;
        if constexpr (!CELL_LINK_CLOSES[l]) {
            constexpr int k = CELL_LINK_STATE[l];
            const double after = a.volume * (double)y[k];
            linked[k] = cell_write_back<l>(a, s, fields[l], after, y[k], &counted.taken[l]);
        }
    });
    // The closing link of each law what the law leaves for it: in fixed point each other link of
    // the law holds its rounded amount, which the next split step reads, so the closing field
    // takes the rounding and the voxel's pool keeps it.
    cell_for<0, CELL_LAWS>([&](auto ji) {
        constexpr int j = decltype(ji)::value;
        constexpr int c = CELL_LAW_CLOSING[j];
        if constexpr (c >= 0) {
            constexpr int closing = CELL_LINK_STATE[c];
            double rest = 0.0, w_closing = 0.0;
            cell_for<CELL_LAW_START[j], CELL_LAW_START[j + 1]>([&](auto ii) {
                constexpr int i = decltype(ii)::value;
                constexpr int k = CELL_LAW_STATE[i];
                constexpr double w = CELL_LAW_W[i];
                if constexpr (k == closing) {
                    w_closing = w;
                } else {
                    rest += w * term(CellIndex<k>{});
                }
            });
            const double after = a.volume * (totals[j] - rest) / w_closing;
            cell_write_back<c>(a, s, fields[c], after, y[closing], &counted.taken[c]);
        }
    });
    cell_for<0, CELL_STORED_N>([&](auto ji) {
        constexpr int j = decltype(ji)::value;
        constexpr int k = CELL_STORED[j];
        a.y[(u64)j * a.slots + s] = y[k];
    });
    a.h[s] = h;
    return counted;
}

// A split step of every tissue cell, a thread per slot: the counts of a warp summed (integers)
// and maxed (the projection) across its lanes, then joined to `counts` by its lane 0, and the
// units each link's field gave to its transport's slots of the exchange.
extern "C" __global__ void couple(const Cells a) {
    const u64 s = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    Counted counted = {0, 0, 0.0, {}};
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
        cell_for<0, CELL_LINKS>([&](auto li) {
            constexpr int l = decltype(li)::value;
            counted.taken[l] += __shfl_down_sync(0xffffffffu, counted.taken[l], offset);
        });
    }
    if (threadIdx.x % 32 == 0) {
        if (counted.accepted > 0) atomicAdd(&a.counts[CELL_ACCEPTED], counted.accepted);
        if (counted.rejected > 0) atomicAdd(&a.counts[CELL_REJECTED], counted.rejected);
        if (counted.projection > 0.0) {
            atomicMax(&a.counts[CELL_PROJECTION], (u64)__double_as_longlong(counted.projection));
        }
        const u64 slot = (s / 32) % CELL_EXCHANGE_SLOTS;
        cell_for<0, CELL_LINKS>([&](auto li) {
            constexpr int l = decltype(li)::value;
            if (CELL_SINGLE && counted.taken[l] != 0) {
                atomicAdd((unsigned long long*)&a.links[l].exchanged[slot],
                          (unsigned long long)counted.taken[l]);
            }
        });
    }
}

// The value of the amount q of the cell in slot `s`: a species' stored state (q below
// CELL_SPECIES_AMOUNTS), or the law of the closing link c = q - CELL_SPECIES_AMOUNTS in the cell,
// `sum_{k in law, k not linked} (w_k / w_closing) y_k`, in the order of the law.
__device__ __forceinline__ double cell_amount(const Cells& a, u64 s, int q) {
    if (q < CELL_SPECIES_AMOUNTS) return (double)a.y[(u64)CELL_AMOUNT_STORED[q] * a.slots + s];
    const int c = q - CELL_SPECIES_AMOUNTS;
    double sum = 0.0;
    for (int i = CELL_COUPLED_START[c]; i < CELL_COUPLED_START[c + 1]; i++) {
        sum += CELL_COUPLED_W[i] * (double)a.y[(u64)CELL_COUPLED_STORED[i] * a.slots + s];
    }
    return sum;
}

// The sums of N quantities per fixed brick of the grid of nx by ny by nz voxels, a warp per brick
// (the bricks numbered x fastest): per brick and quantity q its compensated sum over the voxels
// that hold a cell of `value(slot, q)`, `partials[2 (brick N + q)]` and the compensation after
// it, in the shape of reduce.cuh. `voxel_slot` is the slot of each voxel, CELL_NONE where it is
// no cell.
template <int N, typename Value>
__device__ __forceinline__ void cell_brick_sums(const u32* voxel_slot, u64 nx, u64 ny, u64 nz,
                                                double* partials, Value value) {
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
    for (int q = 0; q < N; q++) {
        const Neumaier sum = brick_lane_sum(origin, dims, lane, [&](u64 v, bool* present) {
            const u32 s = voxel_slot[v];
            *present = s != CELL_NONE;
            return *present ? value((u64)s, q) : 0.0;
        });
        const Neumaier total = brick_merge_lanes(sum);
        if (lane == 0) {
            const u64 at = 2 * (brick * N + q);
            partials[at] = total.sum;
            partials[at + 1] = total.compensation;
        }
    }
}

// The amounts in the cells per fixed brick ([`cell_brick_sums`] of the CELL_AMOUNTS amounts).
extern "C" __global__ void amounts(const Cells a, const u32* voxel_slot, u64 nx, u64 ny, u64 nz,
                                   double* partials) {
    cell_brick_sums<CELL_AMOUNTS>(voxel_slot, nx, ny, nz, partials,
                                  [&](u64 s, int q) { return cell_amount(a, s, q); });
}

// What the cells gave each field in no law in the last split step per fixed brick
// ([`cell_brick_sums`] of the CELL_UNLAWED links in no law, `gave`).
extern "C" __global__ void gave_sums(const Cells a, const u32* voxel_slot, u64 nx, u64 ny, u64 nz,
                                     double* partials) {
    cell_brick_sums<CELL_UNLAWED>(voxel_slot, nx, ny, nz, partials,
                                  [&](u64 s, int q) { return a.gave[(u64)q * a.slots + s]; });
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
