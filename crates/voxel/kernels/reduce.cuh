// Sums over the voxels of a grid per fixed brick, the same bits as the CPU's (the Rust module
// `crate::reduce`): the grid is cut into bricks of BRICK^3 voxels, a brick's voxels at the
// in-brick position q = x + BRICK (y + BRICK z) are dealt to LANES lanes, lane j adding the
// voxels q = j, j + LANES, j + 2 LANES, ... in ascending order (those inside the grid only), and
// the lanes are merged 0, 1, .., LANES - 1. The bricks' sums are combined by `tree_combine` over
// the brick ids: aligned pairs level by level, an odd last one carried up (on the host, or on the
// device by `block_tree_combine`, the same bits). A list that no partition cuts (the nodes) is
// summed alike per chunk of REDUCE_BRICK_VOXELS items (`reduce::chunk_sum`).
//
// The sums are compensated (`Neumaier`, `reduce::Neumaier`) or plain (`Plain`, `reduce::Plain`);
// the functions below take either, through `accumulate`, `combine` and `shuffle`.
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

static_assert(LANES == 32,
              "the lanes of a brick are the lanes of a warp (brick_merge_lanes shuffles)");

#define REDUCE_BRICK_VOXELS (BRICK * BRICK * BRICK)

// The values a lane reads at once before it adds them (`brick_lane_sum`, `chunk_lane_sum`): a
// lane's 128 values of a brick in batches of 16 (on set 10 with beads at 200 um 16 took the
// least time of 4, 8, 16 and 32).
#define REDUCE_BATCH 16u
static_assert(REDUCE_BRICK_VOXELS % (LANES * REDUCE_BATCH) == 0, "whole batches in a brick");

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

// A plain sum: one rounding per addition (`reduce::Plain`).
struct Plain {
    double sum;
};

// `x` added to the sum `a`.
__device__ __forceinline__ void accumulate(Neumaier* a, double x) { neumaier_add(a, x); }
__device__ __forceinline__ void accumulate(Plain* a, double x) { a->sum += x; }

// The sum `b` merged into the sum `a` (`Accumulator::merge`).
__device__ __forceinline__ void combine(Neumaier* a, Neumaier b) { neumaier_merge(a, b); }
__device__ __forceinline__ void combine(Plain* a, Plain b) { a->sum += b.sum; }

// The sum `a` of lane `j` of the warp, by every lane of a full warp.
__device__ __forceinline__ Neumaier shuffle(Neumaier a, unsigned int j) {
    Neumaier other;
    other.sum = __shfl_sync(0xffffffffu, a.sum, j);
    other.compensation = __shfl_sync(0xffffffffu, a.compensation, j);
    return other;
}
__device__ __forceinline__ Plain shuffle(Plain a, unsigned int j) {
    Plain other;
    other.sum = __shfl_sync(0xffffffffu, a.sum, j);
    return other;
}

// The voxel `origin` at the lowest corner of brick `brick` of a grid of `dims` voxels, the bricks
// numbered x fastest (`reduce::brick_of`).
__device__ __forceinline__ void brick_origin(unsigned long long brick,
                                             const unsigned long long dims[3],
                                             unsigned int origin[3]) {
    const unsigned long long bx = (dims[0] + BRICK - 1) / BRICK, by = (dims[1] + BRICK - 1) / BRICK;
    origin[0] = (unsigned int)((brick % bx) * BRICK);
    origin[1] = (unsigned int)((brick / bx % by) * BRICK);
    origin[2] = (unsigned int)((brick / (bx * by)) * BRICK);
}

// The voxel at in-brick position `q` of the brick at voxel `origin` (its lowest corner), or false
// when it is outside the grid of `dims` voxels; `global` its global index `i + nx (j + ny k)`,
// 64-bit.
__device__ __forceinline__ bool brick_voxel(const unsigned int origin[3],
                                            const unsigned long long dims[3], unsigned int q,
                                            unsigned long long* global) {
    const unsigned long long i = origin[0] + (q % BRICK);
    const unsigned long long j = origin[1] + (q / BRICK) % BRICK;
    const unsigned long long k = origin[2] + q / (BRICK * BRICK);
    if (i >= dims[0] || j >= dims[1] || k >= dims[2]) return false;
    *global = i + dims[0] * (j + dims[1] * k);
    return true;
}

// The sum of lane `lane`'s share of the brick at voxel `origin` (its lowest corner) in a grid of
// `dims` voxels, by the thread of that lane, a compensated sum unless `A` says otherwise:
// `value_of(global, &present)` gives the value of the voxel of global index `global` and sets
// `present` false for none.
//
// The values are read REDUCE_BATCH at a time before they are added in their order, so that the
// lane's loads (a voxel's slot, then the values at it) are in flight together rather than one
// after the other: the order of the additions, and so the bits, are those of one at a time.
template <typename A = Neumaier, typename F>
__device__ __forceinline__ A brick_lane_sum(const unsigned int origin[3],
                                            const unsigned long long dims[3], unsigned int lane,
                                            F value_of) {
    A sum{};
    for (unsigned int first = lane; first < REDUCE_BRICK_VOXELS; first += LANES * REDUCE_BATCH) {
        double x[REDUCE_BATCH];
        bool present[REDUCE_BATCH];
#pragma unroll
        for (unsigned int k = 0; k < REDUCE_BATCH; k++) {
            unsigned long long global;
            present[k] = false;
            x[k] = 0.0;
            if (brick_voxel(origin, dims, first + k * LANES, &global)) {
                x[k] = value_of(global, &present[k]);
            }
        }
#pragma unroll
        for (unsigned int k = 0; k < REDUCE_BATCH; k++) {
            if (present[k]) accumulate(&sum, x[k]);
        }
    }
    return sum;
}

// The present voxels of a brick numbered 0, 1, .. in ascending in-brick position (the Rust
// `reduce::brick_voxels` order, filtered): by a full warp, `run` its lanes' presence at the 32
// positions of a run of the brick (lane j at the run's j-th), `before` the present voxels of the
// runs before it, which it advances past the run; the rank of the lane's voxel.
__device__ __forceinline__ unsigned int brick_rank(bool present, unsigned int lane,
                                                   unsigned int* before) {
    const unsigned int run = __ballot_sync(0xffffffffu, present);
    const unsigned int rank = *before + __popc(run & ((1u << lane) - 1u));
    *before += __popc(run);
    return rank;
}

// `brick_lane_sum` where a value needs the rank of its voxel among the brick's present ones
// (`brick_rank`), so that it can read a list in that order side by side with the other lanes: by
// a full warp, `item_of(global, &present)` gives the item of the voxel of global index `global`
// and sets `present` false for none, `value_of(item, rank)` the value of a present one. The
// values and their order are those of `brick_lane_sum`, and so the bits.
template <typename A = Neumaier, typename I, typename F>
__device__ __forceinline__ A brick_lane_sum_ranked(const unsigned int origin[3],
                                                   const unsigned long long dims[3],
                                                   unsigned int lane, I item_of, F value_of) {
    A sum{};
    unsigned int before = 0;
    for (unsigned int first = lane; first < REDUCE_BRICK_VOXELS; first += LANES * REDUCE_BATCH) {
        unsigned int item[REDUCE_BATCH], rank[REDUCE_BATCH];
        bool present[REDUCE_BATCH];
#pragma unroll
        for (unsigned int k = 0; k < REDUCE_BATCH; k++) {
            unsigned long long global;
            present[k] = false;
            item[k] = 0;
            if (brick_voxel(origin, dims, first + k * LANES, &global)) {
                item[k] = item_of(global, &present[k]);
            }
        }
        // The lane's position `first + k LANES` is the run `first / LANES + k`'s j-th: the
        // runs in ascending order.
#pragma unroll
        for (unsigned int k = 0; k < REDUCE_BATCH; k++) {
            rank[k] = brick_rank(present[k], lane, &before);
        }
        double x[REDUCE_BATCH];
#pragma unroll
        for (unsigned int k = 0; k < REDUCE_BATCH; k++) {
            x[k] = present[k] ? value_of(item[k], rank[k]) : 0.0;
        }
#pragma unroll
        for (unsigned int k = 0; k < REDUCE_BATCH; k++) {
            if (present[k]) accumulate(&sum, x[k]);
        }
    }
    return sum;
}

// The sum of lane `lane`'s share of chunk `chunk` of a list of `n` items, by the thread of that
// lane, a compensated sum unless `A` says otherwise: the chunk's items `lane, lane + LANES, ..`
// ascending, those in the list, `value_of(i)` the value of item `i` (`reduce::chunk_sum`).
template <typename A = Neumaier, typename F>
__device__ __forceinline__ A chunk_lane_sum(unsigned long long chunk, unsigned long long n,
                                            unsigned int lane, F value_of) {
    A sum{};
    const unsigned long long first = chunk * REDUCE_BRICK_VOXELS;
    for (unsigned int q = lane; q < REDUCE_BRICK_VOXELS && first + q < n;
         q += LANES * REDUCE_BATCH) {
        double x[REDUCE_BATCH];
#pragma unroll
        for (unsigned int k = 0; k < REDUCE_BATCH; k++) {
            const unsigned long long i = first + q + k * LANES;
            x[k] = i < n ? value_of(i) : 0.0;
        }
#pragma unroll
        for (unsigned int k = 0; k < REDUCE_BATCH; k++) {
            if (first + q + k * LANES < n) accumulate(&sum, x[k]);
        }
    }
    return sum;
}

// The warp's 32 lane sums merged in the order 0, 1, .., 31, into every lane's return value: a
// full warp calls this, `sum` its lane's.
template <typename A>
__device__ __forceinline__ A brick_merge_lanes(A sum) {
    A total{};
    for (unsigned int j = 0; j < LANES; j++) combine(&total, shuffle(sum, j));
    return total;
}

// The sums `values[0..n]` combined in place in the tree of `reduce::tree_combine` into
// `values[0]`, by every thread of one block: level k merges into each sum at a multiple of
// 2^(k+1) the one 2^k after it, where there is one, a barrier between the levels.
template <typename A>
__device__ __forceinline__ void block_tree_combine(A* values, unsigned long long n) {
    for (unsigned long long stride = 1; stride < n; stride *= 2) {
        for (unsigned long long i = 2 * stride * threadIdx.x; i + stride < n;
             i += 2 * stride * blockDim.x) {
            combine(&values[i], values[i + stride]);
        }
        __syncthreads();
    }
}

// `N` sums of aligned blocks of items, each already in the tree of `reduce::tree_combine` (a
// block of 2^k items, the last one shorter where it is cut, its missing items `-0.0`, the
// identity of the addition), pushed one block after the other (`push`) and combined in that
// tree over all the items: a stack of subtrees, `N` values each in `sums` and its blocks in
// `blocks` (32 entries each, room for 2^32 blocks), joined while the top two hold as many
// blocks. The sums are those of `tree_combine` over the items bit for bit (an odd last one
// carried up unchanged). The transport's ball sums (`sweep.cu`'s balls' tasks 32 rows a block,
// its rates a row a block) combine their rows' sums with it; `ball_warp_sum` (`wells.cuh`) with
// its warp's `WarpTreeStack`.
template <int N, typename T = double>
struct TreeStack {
    T* sums;
    unsigned int* blocks;
    unsigned int depth;

    __device__ __forceinline__ void push(const T (&block)[N]) {
        T v[N];
        for (int i = 0; i < N; ++i) v[i] = block[i];
        unsigned int size = 1;
        while (depth > 0 && blocks[depth - 1] == size) {
            --depth;
            for (int i = 0; i < N; ++i) v[i] = sums[N * depth + i] + v[i];
            size *= 2;
        }
        for (int i = 0; i < N; ++i) sums[N * depth + i] = v[i];
        blocks[depth] = size;
        ++depth;
    }

    // The sums into `out`: the subtrees from the top down, each the right side of the one below
    // it; 0 for no block (`tree_combine` of none).
    __device__ __forceinline__ void sum(T (&out)[N]) const {
        for (int i = 0; i < N; ++i) out[i] = (T)0;
        if (depth == 0) return;
        for (int i = 0; i < N; ++i) out[i] = sums[N * (depth - 1) + i];
        for (unsigned int j = depth - 1; j > 0; --j) {
            for (int i = 0; i < N; ++i) out[i] = sums[N * (j - 1) + i] + out[i];
        }
    }
};

// `TreeStack<1>` held across the lanes of a full warp rather than in memory: lane d holds the
// sum and the blocks of the stack's level d. Every lane pushes the same blocks and gets the same
// sum, the bits of `TreeStack`'s.
struct WarpTreeStack {
    double level = -0.0;
    unsigned int blocks = 0;
    unsigned int depth = 0;

    __device__ __forceinline__ void push(double v) {
        const unsigned int lane = threadIdx.x % 32;
        unsigned int size = 1;
        while (depth > 0 && __shfl_sync(0xffffffffu, blocks, depth - 1) == size) {
            --depth;
            v = __shfl_sync(0xffffffffu, level, depth) + v;
            size *= 2;
        }
        if (lane == depth) {
            level = v;
            blocks = size;
        }
        ++depth;
    }

    // The sum: the subtrees from the top down, each the right side of the one below it; 0 for
    // no block (`tree_combine` of none).
    __device__ __forceinline__ double sum() const {
        if (depth == 0) return 0.0;
        double out = __shfl_sync(0xffffffffu, level, depth - 1);
        for (unsigned int j = depth - 1; j > 0; --j) {
            out = __shfl_sync(0xffffffffu, level, j - 1) + out;
        }
        return out;
    }
};
