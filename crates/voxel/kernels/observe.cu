// The observation of a voxel run on the device (crates/voxel/src/observe/gpu.rs): the MRI signal
// and the CT attenuation of each voxel, the sums of the region curves per fixed brick of the grid
// (kernels/reduce.cuh), and level 0 of the images `mri` and `ct`; the CPU's `observe::cpu`
// operation for operation, in double whatever REAL is. Compiled without fused multiply-adds
// (--fmad=false), so each product and sum rounds as the CPU's do: in double the amounts and the
// CT are the CPU's bits, the MRI theirs but where `exp` differs from the host's. No float atomic
// and no value written by two threads: the same bits on every run.
//
// The program is common.cuh, the observation's constants the engine writes (observe/gpu.rs
// `program`), reduce.cuh and this file. The constants:
// - OBS_FIELDS, the study's fields; OBS_PHASE[f], each one's phase (0 the blood, 1 the bile);
//   OBS_IN_PHASE[f], its place among its phase's fields; OBS_BLOOD_FIELDS and OBS_BILE_FIELDS,
//   the fields of each phase; OBS_POROSITY[f], its phase's share of the tissue (its porosity, or
//   the bile's); OBS_BILE, the bile's share of the tissue (0 without the bile); OBS_VOLUME, the
//   volume of a voxel in um^3; OBS_TREES, whether the lumen is transported (the trees mode, no
//   beads);
// - OBS_FIELD_CELLS[f], whether the region curves hold field f's amount in the cells (a field of
//   the blood whose link closes its law), and OBS_FIELD_FIRST[f], its first quantity (4 per
//   field, 6 with the cells); OBS_CELLS_POROSITY, the porosity of the fields of the blood the
//   cells link; per field f the terms OBS_IN_CELLS_START[f] to OBS_IN_CELLS_START[f + 1] of its
//   amount in the cells, OBS_IN_CELLS_J[i] (a stored state) and OBS_IN_CELLS_W[i] (its
//   coefficient), its law's species in the hepatocytes;
// - OBS_REGIONS, the regions (`all` first); OBS_BOX[6 r], region r's voxel indices from (x, y, z)
//   to (x, y, z) exclusive; OBS_Q, the quantities summed per region;
// - OBS_MRI (0 or 1), OBS_MRI_N agents, OBS_MRI_FIELD[i], OBS_MRI_CELL[i] (a stored state, -1
//   none), OBS_MRI_R1[3 i] and OBS_MRI_R2S[3 i] (in the compartments of the field's phase: the
//   blood, the lumen and the cells, or the bile, the lumen and none), the protocol's OBS_M0,
//   OBS_SIN_A, OBS_COS_A, OBS_TR, OBS_TE, OBS_R1_0 and OBS_R2S_0;
// - OBS_CT (0 or 1), OBS_CT_N agents, OBS_CT_FIELD[i], OBS_CT_CELL[i], OBS_CT_K[3 i], OBS_HU0.
//
// A voxel holds per phase its share of the tissue (`porosity t` of a field, t its tissue fraction,
// the bits of its slot's word in the phase's flows: the blood or the bile) and in the trees mode
// its share of the phase's lumen (the concentration of its group of the phase's lumen map), and
// its cells (`(1 - porosity - OBS_BILE) t`, where it holds a cell); a voxel without a slot holds
// no tissue (the transport's tissue cells are the voxels with tissue but the held ones), a held
// voxel no signal (NaN). Each phase's lumen map is the host's (`observe::LumenMap`), as it is: the
// voxels with lumen ascending with their share and their group (OBS_NONE where none), the voxels
// holding pieces ascending (a group each) with their pieces in compressed rows, the pieces outside
// the box ascending.

constexpr u32 OBS_NONE = 0xffffffffu;

// Whether the values are in single precision, with a fixed-point amount per slot.
constexpr bool OBS_SINGLE = sizeof(REAL) == 4;

// The threads of a block of every kernel, whole warps (`sums` is a warp per brick).
#ifndef OBSERVE_THREADS
#error "the engine defines OBSERVE_THREADS, the threads of a block of the observation's kernels"
#endif

// The flows and the lumen map of a phase: the Rust `observe::gpu::PhaseArg`, field for field, 8
// bytes each; null arrays (and counts 0) for a phase without fields.
struct ObservePhase {
    const u32* voxel_slot;       // per voxel: its slot, OBS_NONE where it is no cell
    const u32* word;             // per slot: a tissue cell's fraction's bits
    const u32* node_slot;        // per node: its slot
    const double* node_storage;  // per node: its storage in um^3
    u64 slots;                   // the slots
    const u32* lumen_voxels;     // the voxels with lumen of the phase, ascending
    u64 lumen_n;                 // their count
    const float* lumen_shares;   // per voxel with lumen: the share of it the phase's lumen fills
    const u32* lumen_groups;     // per voxel with lumen: its group, OBS_NONE where none
    const u32* piece_voxels;     // per group: the voxel holding its pieces, ascending
    u64 groups;                  // the groups
    const u32* offsets;          // per group: where its pieces start, and the end of the last
    const u32* pieces;           // the pieces of the groups
    const u32* outside;          // the pieces outside the box, ascending
    u64 outside_n;               // their count
    double* group_sums;          // per field of the phase and group: the amount and the volume
};
static_assert(sizeof(ObservePhase) == 16 * 8, "the Rust PhaseArg");

// The arguments of the kernels: the Rust `observe::gpu::ObserveArg`, field for field, 8 bytes
// each.
struct Observe {
    u64 nx, ny, nz;              // the voxels along x, y and z
    const REAL* y;               // per stored state and slot of the blood: the cells' states
    const u32* held;             // a bit per voxel, set for a held one; null without held voxels
    const u64* fields;           // per field: the addresses of its values and its amounts in fixed
                                 // point (single precision), and the bits of the double scale
                                 // of the fixed point, 2^e
    double* outside_sums;        // per field: the compensated sums of the pieces outside the box
    double* partials;            // per brick, region and quantity: a compensated sum
    ObservePhase phase[2];       // the blood's and the bile's
};
static_assert(sizeof(Observe) == 40 * 8, "the Rust ObserveArg");

// The NaN of the host: `f32::NAN` and `f64::NAN`, the bits Rust writes.
__device__ __forceinline__ float obs_nan_f() { return __int_as_float(0x7fc00000); }
__device__ __forceinline__ double obs_nan_d() {
    return __longlong_as_double(0x7ff8000000000000ll);
}

// The thread's index over the launch.
__device__ __forceinline__ u64 obs_thread() { return (u64)blockIdx.x * blockDim.x + threadIdx.x; }

// The values of field f.
__device__ __forceinline__ const REAL* field_u(const Observe& a, int f) {
    return (const REAL*)a.fields[3 * f];
}

// The amount `S u` of a cell of the storage `s` at slot `slot` of field f; in single precision
// its fixed-point amount over its scale (the transport's amounts, kernels/sweep.cu).
__device__ __forceinline__ double amount_of(const Observe& a, int f, double s, u32 slot) {
    if (OBS_SINGLE) {
        const double scale = __longlong_as_double((long long)a.fields[3 * f + 2]);
        return (double)((const long long*)a.fields[3 * f + 1])[slot] / scale;
    }
    return s * (double)field_u(a, f)[slot];
}

// The place of `key` among the ascending `values[0..n]`, or n where it is none.
__device__ __forceinline__ u64 obs_find(const u32* values, u64 n, u32 key) {
    u64 lo = 0, hi = n;
    while (lo < hi) {
        const u64 mid = lo + (hi - lo) / 2;
        if (values[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < n && values[lo] == key ? lo : n;
}

// The fields of the phase p, a constant of the compiler where p is.
__device__ __forceinline__ int phase_fields(int p) {
    return p == 0 ? OBS_BLOOD_FIELDS : OBS_BILE_FIELDS;
}

// Whether the field f is of the blood: a constant of the compiler where the study has fields of
// one phase alone.
__device__ __forceinline__ bool of_blood(int f) {
    return OBS_BILE_FIELDS == 0 || (OBS_BLOOD_FIELDS != 0 && OBS_PHASE[f] == 0);
}

// The field of the place `k` among the fields of the phase p.
__device__ __forceinline__ int phase_field(int p, int k) {
    for (int f = 0; f < OBS_FIELDS; f++) {
        if (OBS_PHASE[f] == p && OBS_IN_PHASE[f] == k) return f;
    }
    return -1;
}

// The amount and the volume of the pieces of each group of the phase p's lumen map per field of
// the phase, a thread per field of the phase and group (`group_sums[2 (k groups + g)]` of the
// phase, k the field's place among its fields, and the volume after it): the CPU's plain sums
// over the pieces in their order.
extern "C" __global__ void __launch_bounds__(OBSERVE_THREADS) groups(const Observe a, const u32 p) {
    const ObservePhase& ph = a.phase[p];
    const u64 t = obs_thread();
    if (t >= (u64)phase_fields((int)p) * ph.groups) return;
    const int f = phase_field((int)p, (int)(t / ph.groups));
    const u64 g = t % ph.groups;
    double amount = 0.0, volume = 0.0;
    for (u32 i = ph.offsets[g]; i < ph.offsets[g + 1]; i++) {
        const u32 n = ph.pieces[i];
        const double s = ph.node_storage[n];
        amount += amount_of(a, f, s, ph.node_slot[n]);
        volume += s;
    }
    ph.group_sums[2 * t] = amount;
    ph.group_sums[2 * t + 1] = volume;
}

// The amount and the volume of the pieces of its phase outside the box per field as compensated
// sums over them ascending, a thread per field: `outside_sums[4 f ..]` the amount's sum and
// compensation, then the volume's.
extern "C" __global__ void __launch_bounds__(OBSERVE_THREADS) outside(const Observe a) {
    const u64 f = obs_thread();
    if (f >= (u64)OBS_FIELDS) return;
    const ObservePhase& ph = a.phase[OBS_PHASE[f]];
    Neumaier amount = neumaier_zero(), volume = neumaier_zero();
    for (u64 i = 0; i < ph.outside_n; i++) {
        const u32 n = ph.outside[i];
        const double s = ph.node_storage[n];
        neumaier_add(&amount, amount_of(a, (int)f, s, ph.node_slot[n]));
        neumaier_add(&volume, s);
    }
    a.outside_sums[4 * f] = amount.sum;
    a.outside_sums[4 * f + 1] = amount.compensation;
    a.outside_sums[4 * f + 2] = volume.sum;
    a.outside_sums[4 * f + 3] = volume.compensation;
}

// A voxel of a phase as the signal sees it: its slot, its tissue fraction (that of its slot's
// word, 0 without a slot), its share of the phase's lumen and the group of that lumen.
struct VoxelPhase {
    u32 slot;
    double t;
    double lumen;
    u32 group;
};

// A voxel as the signal sees it, of the blood and of the bile: two values, not an array, so the
// values of a phase chosen at run time are selected in registers (an array indexed so would take
// local memory).
struct Voxel {
    VoxelPhase blood;
    VoxelPhase bile;
};

// Whether the voxel v is held.
__device__ __forceinline__ bool held_voxel(const Observe& a, u64 v) {
    return a.held != nullptr && ((a.held[v >> 5] >> (v & 31)) & 1u) != 0;
}

// The voxel v (not held) of the phase p, none (no slot, no lumen) where the phase has no fields.
__device__ __forceinline__ VoxelPhase voxel_phase(const Observe& a, u64 v, int p) {
    VoxelPhase x;
    x.slot = OBS_NONE;
    x.t = 0.0;
    x.lumen = 0.0;
    x.group = OBS_NONE;
    if (phase_fields(p) == 0) return x;
    const ObservePhase& ph = a.phase[p];
    x.slot = ph.voxel_slot[v];
    // A voxel that is no cell and not held has no tissue.
    x.t = x.slot != OBS_NONE ? (double)slot_tissue(ph.word[x.slot]) : 0.0;
    // The lumen is transported in the trees mode alone; a voxel all tissue has none.
    if (OBS_TREES && x.t < 1.0) {
        const u64 l = obs_find(ph.lumen_voxels, ph.lumen_n, (u32)v);
        if (l < ph.lumen_n) {
            x.lumen = (double)ph.lumen_shares[l];
            x.group = ph.lumen_groups[l];
        }
    }
    return x;
}

// The voxel v (not held), of the phases with fields.
__device__ __forceinline__ Voxel voxel_of(const Observe& a, u64 v) {
    Voxel x;
    x.blood = voxel_phase(a, v, 0);
    x.bile = voxel_phase(a, v, 1);
    return x;
}

// `base` and the terms `(k v) C` of the n agents of the fields `field`, the cell states `cell`
// and the coefficients `k` (three per agent) in the voxel x, added in order: per agent by its
// field's phase, of the blood its blood, its lumen and its cells, of the bile its bile and its
// lumen (the CPU's `signal::rate`).
__device__ __forceinline__ double agent_rate(const Observe& a, const Voxel& x, double base, int n,
                                             const int* field, const int* cell,
                                             const double* k) {
    double sum = base;
    for (int i = 0; i < n; i++) {
        const int f = field[i];
        const bool blood = of_blood(f);
        // The phase's values, each chosen by value: a phase chosen at run time selects them in
        // registers.
        const u32 slot = blood ? x.blood.slot : x.bile.slot;
        const double t = blood ? x.blood.t : x.bile.t;
        const double lumen = blood ? x.blood.lumen : x.bile.lumen;
        const u32 group = blood ? x.blood.group : x.bile.group;
        const double* group_sums = blood ? a.phase[0].group_sums : a.phase[1].group_sums;
        const u64 groups = blood ? a.phase[0].groups : a.phase[1].groups;
        const double porosity = OBS_POROSITY[f];
        const double own = slot == OBS_NONE ? 0.0 : (double)field_u(a, f)[slot];
        double in_lumen = 0.0;
        if (group != OBS_NONE) {
            const double* g = group_sums + 2 * ((u64)OBS_IN_PHASE[f] * groups + group);
            in_lumen = g[0] / g[1];
        }
        sum = sum + k[3 * i] * (porosity * t) * own;
        sum = sum + k[3 * i + 1] * lumen * in_lumen;
        if (blood) {
            const double cells = (1.0 - porosity - OBS_BILE) * t;
            double in_cells = 0.0;
            if (cell[i] >= 0 && a.y != nullptr && slot != OBS_NONE) {
                in_cells = (double)a.y[(u64)cell[i] * a.phase[0].slots + slot] / cells;
            }
            sum = sum + k[3 * i + 2] * cells * in_cells;
        }
    }
    return sum;
}

// The MRI signal (mri) or the CT attenuation of the voxel v, NaN in a held voxel (the CPU's
// `View::signal`).
__device__ __forceinline__ double voxel_signal(const Observe& a, u64 v, bool mri) {
    if (held_voxel(a, v)) return obs_nan_d();
    const Voxel x = voxel_of(a, v);
    if (mri) {
        const double r1 = agent_rate(a, x, OBS_R1_0, OBS_MRI_N, OBS_MRI_FIELD, OBS_MRI_CELL,
                                     OBS_MRI_R1);
        const double r2s = agent_rate(a, x, OBS_R2S_0, OBS_MRI_N, OBS_MRI_FIELD, OBS_MRI_CELL,
                                      OBS_MRI_R2S);
        // The spoiled gradient echo (`signal::spgr`).
        const double e1 = exp(-OBS_TR * r1);
        return OBS_M0 * OBS_SIN_A * (1.0 - e1) / (1.0 - OBS_COS_A * e1) * exp(-OBS_TE * r2s);
    }
    return agent_rate(a, x, OBS_HU0, OBS_CT_N, OBS_CT_FIELD, OBS_CT_CELL, OBS_CT_K);
}

// The parts of the quantities a launch of `sums` sums at once: per field its own (4, or 6 for a
// field of the cells), then the MRI's and the CT's (2 each); at most OBS_PART_Q quantities, so a
// thread's sums take as many registers whatever the fields.
constexpr int OBS_PARTS = OBS_FIELDS + OBS_MRI + OBS_CT;
constexpr int OBS_PART_Q = 6;

// The first quantity of the part p and its count.
__device__ __forceinline__ void part_range(int p, int* first, int* count) {
    if (p < OBS_FIELDS) {
        *first = OBS_FIELD_FIRST[p];
        *count = OBS_FIELD_CELLS[p] ? 6 : 4;
    } else {
        // The MRI's, then the CT's, last.
        *first = OBS_Q - 2 * (OBS_PARTS - p);
        *count = 2;
    }
}

// The quantities of the part p of the voxel v (the CPU's `View::voxel`), `x[k]` where
// `present[k]`, k from 0 in the part, of a part of a field (`SIGNAL` false, p the field) or of a
// signal (`SIGNAL` true, p the MRI's or the CT's part): of a field f the amount and volume in its
// phase's share of the tissue (the blood or the bile), the lumen's of the pieces of its phase the
// voxel holds, and for a field of the cells the hepatocytes' amount over the voxel volume and
// their share of the voxel; of the MRI its signal and a count of 1 where it is finite, and of the
// CT the same.
template <bool SIGNAL>
__device__ __forceinline__ void part_quantities(const Observe& a, u64 v, int p, double* x,
                                                bool* present) {
    if constexpr (!SIGNAL) {
        const int f = p;
        // The arrays of the field's phase, each chosen by value (a phase indexed at run time
        // would take local memory).
        const bool blood = of_blood(f);
        const ObservePhase& b = a.phase[0];
        const ObservePhase& c = a.phase[1];
        const u32* voxel_slot = blood ? b.voxel_slot : c.voxel_slot;
        const u32* word = blood ? b.word : c.word;
        const u32* piece_voxels = blood ? b.piece_voxels : c.piece_voxels;
        const u64 groups = blood ? b.groups : c.groups;
        const double* group_sums = blood ? b.group_sums : c.group_sums;
        const u32 slot = voxel_slot[v];
        const double t = slot != OBS_NONE ? (double)slot_tissue(word[slot]) : 0.0;
        const u64 pieces = obs_find(piece_voxels, groups, (u32)v);
        if (slot != OBS_NONE) {
            const double s = OBS_POROSITY[f] * t * OBS_VOLUME;
            x[0] = amount_of(a, f, s, slot);
            x[1] = s;
            present[0] = present[1] = true;
        }
        if (pieces < groups) {
            const double* g = group_sums + 2 * ((u64)OBS_IN_PHASE[f] * groups + pieces);
            x[2] = g[0];
            x[3] = g[1];
            present[2] = present[3] = true;
        }
        if (OBS_FIELD_CELLS[f] && slot != OBS_NONE && a.y != nullptr) {
            double sum = 0.0;
            for (int i = OBS_IN_CELLS_START[f]; i < OBS_IN_CELLS_START[f + 1]; i++) {
                sum += OBS_IN_CELLS_W[i] * (double)a.y[(u64)OBS_IN_CELLS_J[i] * b.slots + slot];
            }
            x[4] = sum;
            x[5] = (1.0 - OBS_CELLS_POROSITY - OBS_BILE) * t * OBS_VOLUME;
            present[4] = present[5] = true;
        }
        return;
    }
    // The MRI's part comes before the CT's.
    const bool mri = OBS_MRI && p == OBS_FIELDS;
    const double s = voxel_signal(a, v, mri);
    if (isfinite(s)) {
        x[0] = s;
        x[1] = 1.0;
        present[0] = present[1] = true;
    }
}

// The sums of the quantities of the part p (`part_range`) of the region r per fixed brick, a warp
// per brick (the bricks numbered x fastest), a launch per region and part: per brick and quantity
// k of the part its compensated sum over the voxels of the region in the brick,
// `partials[2 ((brick OBS_REGIONS + r) OBS_Q + k)]` and the compensation after it, in the shape
// of reduce.cuh (the CPU's `observe::cpu::region_sums`): each lane's voxels of the region
// ascending, the lanes merged in order; where the brick does not meet the region its sums 0
// unmerged. Each quantity's sums are its own, so the parts give the bits one launch would. A
// thread holds the sums of one part of one region alone, at most OBS_PART_Q for a field's part and
// two for a signal's (whose signal of every agent of both phases takes the more registers), so no
// kernel takes local memory however many regions and fields the study has.
template <int Q, bool SIGNAL>
__device__ __forceinline__ void brick_sums(const Observe& a, u32 r, u32 p, unsigned lane,
                                           const unsigned int origin[3],
                                           const unsigned long long dims[3], int count,
                                           double* partials) {
    Neumaier acc[Q];
    for (int k = 0; k < Q; k++) acc[k] = neumaier_zero();
    double x[Q];
    bool present[Q];
    for (unsigned int q = lane; q < REDUCE_BRICK_VOXELS; q += LANES) {
        unsigned long long v;
        if (!brick_voxel(origin, dims, q, &v)) continue;
        const unsigned int ijk[3] = {origin[0] + q % BRICK, origin[1] + (q / BRICK) % BRICK,
                                     origin[2] + q / (BRICK * BRICK)};
        bool in = true;
        for (int d = 0; d < 3; d++) {
            in = in && OBS_BOX[6 * r + d] <= ijk[d] && ijk[d] < OBS_BOX[6 * r + 3 + d];
        }
        if (!in) continue;
        for (int k = 0; k < Q; k++) present[k] = false;
        part_quantities<SIGNAL>(a, v, (int)p, x, present);
        for (int k = 0; k < Q; k++) {
            if (present[k]) neumaier_add(&acc[k], x[k]);
        }
    }
    for (int k = 0; k < Q; k++) {
        // `count` is the launch's, the same in every lane: the warp merges together.
        if (k >= count) break;
        const Neumaier total = brick_merge_lanes(acc[k]);
        if (lane == 0) {
            partials[2 * k] = total.sum;
            partials[2 * k + 1] = total.compensation;
        }
    }
}

extern "C" __global__ void __launch_bounds__(OBSERVE_THREADS)
    sums(const Observe a, const u32 r, const u32 p) {
    const u64 thread = obs_thread();
    const u64 brick = thread / LANES;
    const unsigned lane = (unsigned)(thread % LANES);
    const u64 bx = (a.nx + BRICK - 1) / BRICK, by = (a.ny + BRICK - 1) / BRICK,
              bz = (a.nz + BRICK - 1) / BRICK;
    // A warp's threads leave together: the launch is of whole warps, a warp per brick.
    if (brick >= bx * by * bz) return;
    int first, count;
    part_range((int)p, &first, &count);
    const unsigned int origin[3] = {(unsigned)((brick % bx) * BRICK),
                                    (unsigned)((brick / bx % by) * BRICK),
                                    (unsigned)((brick / (bx * by)) * BRICK)};
    const unsigned long long dims[3] = {a.nx, a.ny, a.nz};
    bool meets = true;
    for (int d = 0; d < 3; d++) {
        const u64 end = min((u64)origin[d] + BRICK, (u64)dims[d]);
        meets = meets && OBS_BOX[6 * r + d] < end && origin[d] < OBS_BOX[6 * r + 3 + d];
    }
    double* partials = a.partials + 2 * ((brick * OBS_REGIONS + r) * OBS_Q + first);
    // `meets` is the brick's, the same in every lane: the warp leaves or merges together.
    if (!meets) {
        if (lane == 0) {
            for (int k = 0; k < 2 * count; k++) partials[k] = 0.0;
        }
        return;
    }
    // `p` is the launch's: a field's part or a signal's, each with its own accumulators.
    if ((int)p < OBS_FIELDS) {
        brick_sums<OBS_PART_Q, false>(a, r, p, lane, origin, dims, count, partials);
    } else {
        brick_sums<2, true>(a, r, p, lane, origin, dims, count, partials);
    }
}

// The MRI signal (`mri` 1) or the CT attenuation of each of the `voxels` voxels in double to
// `values`, a thread each.
extern "C" __global__ void __launch_bounds__(OBSERVE_THREADS)
    signal_values(const Observe a, u64 voxels, u64 mri, double* values) {
    const u64 v = obs_thread();
    if (v >= voxels) return;
    values[v] = voxel_signal(a, v, mri != 0);
}

// Level 0 of the chunk `c` (common.cuh) of the image of the MRI signal (`mri` 1) or the CT
// attenuation to `level`, a thread per value of the chunk: each voxel's as a `float`, `f32::NAN`'s
// bits where it is NaN (the CPU's `as_value`) or the voxel is outside the grid.
extern "C" __global__ void __launch_bounds__(OBSERVE_THREADS)
    signal_level(const Observe a, const LevelChunk c, u64 mri, float* level) {
    const u64 t = obs_thread();
    if (t >= c.count * LEVEL_BLOCK) return;
    const u64 v = chunk_voxel(c, t);
    float f = obs_nan_f();
    if (v != NO_VOXEL) {
        f = (float)voxel_signal(a, v, mri != 0);
        if (isnan(f)) f = obs_nan_f();
    }
    level[t] = f;
}
