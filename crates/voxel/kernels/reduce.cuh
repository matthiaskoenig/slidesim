// Sums over the voxels of a grid per fixed brick, the same bits as the CPU's (the Rust module
// `crate::reduce`): the grid is cut into bricks of BRICK^3 voxels, a brick's voxels at the
// in-brick position q = x + BRICK (y + BRICK z) are dealt to LANES lanes, lane j adding the
// voxels q = j, j + LANES, j + 2 LANES, ... in ascending order (those inside the grid only), and
// the lanes are merged 0, 1, .., LANES - 1. The bricks' sums are combined by `tree_combine` over
// the brick ids: aligned pairs level by level, an odd last one carried up.
//
// A kernel that sums includes this file after `common.cuh` (the engine prepends both) and is
// compiled with `--fmad=false`, so that no addition fuses with a product. There are no float
// atomics: every sum has one writer and a fixed order. The sums are `double` whatever REAL is:
// the values are converted before they are added, as the CPU adds `f64`.

// BRICK and LANES come as options from the Rust constants `reduce::{BRICK, LANES}`
// (crates/voxel/src/cuda/mod.rs).
#if !defined(BRICK) || !defined(LANES)
#error "BRICK, LANES: undefined (the engine defines them from crate::reduce)"
#endif

static_assert(LANES == 32, "the lanes of a brick are the lanes of a warp (brick_merge_lanes shuffles)");

#define REDUCE_BRICK_VOXELS (BRICK * BRICK * BRICK)

// A compensated (Neumaier) sum: the running sum and the rounding errors of its additions
// (`reduce::Neumaier`).
struct Neumaier {
    double sum;
    double compensation;
};

__device__ __forceinline__ Neumaier neumaier_zero() {
    Neumaier a;
    a.sum = 0.0;
    a.compensation = 0.0;
    return a;
}

// `x` added to `a`.
__device__ __forceinline__ void neumaier_add(Neumaier* a, double x) {
    const double t = a->sum + x;
    if (fabs(a->sum) >= fabs(x)) {
        a->compensation += (a->sum - t) + x;
    } else {
        a->compensation += (x - t) + a->sum;
    }
    a->sum = t;
}

// `b` added to `a`: its running sum, then its compensation.
__device__ __forceinline__ void neumaier_merge(Neumaier* a, Neumaier b) {
    neumaier_add(a, b.sum);
    neumaier_add(a, b.compensation);
}

// The compensated sum.
__device__ __forceinline__ double neumaier_value(Neumaier a) {
    return a.sum + a.compensation;
}

// The voxel at in-brick position `q` of the brick at voxel `origin` (its lowest corner), or false
// when it is outside the grid of `dims` voxels; `global` its global index `i + nx (j + ny k)`,
// 64-bit.
__device__ __forceinline__ bool brick_voxel(const unsigned int origin[3], const unsigned long long dims[3],
                                            unsigned int q, unsigned long long* global) {
    const unsigned long long i = origin[0] + (q % BRICK);
    const unsigned long long j = origin[1] + (q / BRICK) % BRICK;
    const unsigned long long k = origin[2] + q / (BRICK * BRICK);
    if (i >= dims[0] || j >= dims[1] || k >= dims[2]) return false;
    *global = i + dims[0] * (j + dims[1] * k);
    return true;
}

// The sum of lane `lane`'s share of the brick at voxel `origin` (its lowest corner) in a grid of
// `dims` voxels, by the thread of that lane: `value_of(global, &present)` gives the value of the
// voxel of global index `global` and sets `present` false for none.
template <typename F>
__device__ __forceinline__ Neumaier brick_lane_sum(const unsigned int origin[3],
                                                   const unsigned long long dims[3], unsigned int lane,
                                                   F value_of) {
    Neumaier sum = neumaier_zero();
    for (unsigned int q = lane; q < REDUCE_BRICK_VOXELS; q += LANES) {
        unsigned long long global;
        if (!brick_voxel(origin, dims, q, &global)) continue;
        bool present = false;
        const double x = value_of(global, &present);
        if (present) neumaier_add(&sum, x);
    }
    return sum;
}

// The warp's 32 lane sums merged in the order 0, 1, .., 31, into every lane's return value: a
// full warp calls this, `sum` its lane's.
__device__ __forceinline__ Neumaier brick_merge_lanes(Neumaier sum) {
    Neumaier total = neumaier_zero();
    for (unsigned int j = 0; j < LANES; j++) {
        Neumaier other;
        other.sum = __shfl_sync(0xffffffffu, sum.sum, j);
        other.compensation = __shfl_sync(0xffffffffu, sum.compensation, j);
        neumaier_merge(&total, other);
    }
    return total;
}
