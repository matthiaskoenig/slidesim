// Exclusive scans of 32-bit or 64-bit counts in place on the device, in tiles of SCAN_THREADS *
// SCAN_ITEMS values: each tile scanned by a block, the tiles' totals scanned the same way and
// added (the Rust `crate::cuda::scan::Scan`). The engine prepends this file, after `common.cuh`,
// to the sources that scan, with SCAN_ITEMS, the values of a thread of a tile, among their
// options.

#ifndef SCAN_ITEMS
#error "the engine defines SCAN_ITEMS, the values of a thread of a scan's tile"
#endif

// The threads of a block of a scan.
constexpr u32 SCAN_THREADS = 256;

// The exclusive scan of the warp's values `x` (lane `lane`): the sum of the lanes below.
template <typename T>
__device__ __forceinline__ T warp_exclusive(T x, u32 lane) {
    T sum = x;
    for (u32 off = 1; off < 32; off <<= 1) {
        const T y = __shfl_up_sync(0xffffffffu, sum, off);
        if (lane >= off) sum += y;
    }
    return sum - x;
}

// The exclusive scan of a block's values `x` (a thread's, in the order of the threads), and the
// block's total into `total` (shared), the warps' sums in `warp_sums` (shared); a block of
// SCAN_THREADS threads.
template <typename T>
__device__ __forceinline__ T block_exclusive(T x, T* total, T* warp_sums) {
    constexpr u32 WARPS = SCAN_THREADS / 32;
    const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const T within = warp_exclusive(x, lane);
    if (lane == 31) warp_sums[warp] = within + x;
    __syncthreads();
    if (warp == 0) {
        const T s = lane < WARPS ? warp_sums[lane] : (T)0;
        const T before = warp_exclusive(s, lane);
        if (lane < WARPS) warp_sums[lane] = before;
        if (lane == WARPS - 1) *total = before + s;
    }
    __syncthreads();
    return warp_sums[warp] + within;
}

// Each tile of `data[0..n]` scanned in place (exclusive), its total to `sums[tile]`.
template <typename T>
__device__ __forceinline__ void scan_tile(T* data, u64 n, T* sums) {
    __shared__ T total;
    __shared__ T warp_sums[SCAN_THREADS / 32];
    const u64 first =
        (u64)blockIdx.x * SCAN_THREADS * SCAN_ITEMS + (u64)threadIdx.x * SCAN_ITEMS;
    T values[SCAN_ITEMS];
    T own = 0;
#pragma unroll
    for (int i = 0; i < SCAN_ITEMS; ++i) {
        values[i] = first + i < n ? data[first + i] : (T)0;
        own += values[i];
    }
    T at = block_exclusive(own, &total, warp_sums);
#pragma unroll
    for (int i = 0; i < SCAN_ITEMS; ++i) {
        if (first + i < n) data[first + i] = at;
        at += values[i];
    }
    if (threadIdx.x == 0) sums[blockIdx.x] = total;
}

// Each tile of `data[0..n]` offset by its tile's scanned total `sums[tile]`.
template <typename T>
__device__ __forceinline__ void scan_offset(T* data, u64 n, const T* sums) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += sums[i / ((u64)SCAN_THREADS * SCAN_ITEMS)];
}

extern "C" __global__ void __launch_bounds__(SCAN_THREADS)
    scan_tiles(u32* data, u64 n, u32* sums) {
    scan_tile(data, n, sums);
}

extern "C" __global__ void __launch_bounds__(SCAN_THREADS)
    scan_add(u32* data, u64 n, const u32* sums) {
    scan_offset(data, n, sums);
}

// The scans of 64-bit counts: the starts of the compact table of the well links (wells.cu).
extern "C" __global__ void __launch_bounds__(SCAN_THREADS)
    scan_tiles_wide(u64* data, u64 n, u64* sums) {
    scan_tile(data, n, sums);
}

extern "C" __global__ void __launch_bounds__(SCAN_THREADS)
    scan_add_wide(u64* data, u64 n, const u64* sums) {
    scan_offset(data, n, sums);
}
