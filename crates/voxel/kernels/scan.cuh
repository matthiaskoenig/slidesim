// Exclusive scans of 32-bit counts in place on the device, in tiles of SCAN_THREADS * SCAN_ITEMS
// values: each tile scanned by a block, the tiles' totals scanned the same way and added (the
// Rust `crate::cuda::scan::Scan`). The engine prepends this file, after `common.cuh`, to the
// sources that scan, with SCAN_ITEMS, the values of a thread of a tile, among their options.

#ifndef SCAN_ITEMS
#error "the engine defines SCAN_ITEMS, the values of a thread of a scan's tile"
#endif

// The threads of a block of a scan.
constexpr u32 SCAN_THREADS = 256;

// The exclusive scan of the warp's values `x` (lane `lane`): the sum of the lanes below.
__device__ __forceinline__ u32 warp_exclusive(u32 x, u32 lane) {
    u32 sum = x;
    for (u32 off = 1; off < 32; off <<= 1) {
        const u32 y = __shfl_up_sync(0xffffffffu, sum, off);
        if (lane >= off) sum += y;
    }
    return sum - x;
}

// The exclusive scan of a block's values `x` (a thread's, in the order of the threads), and the
// block's total into `total` (shared); a block of SCAN_THREADS threads.
__device__ __forceinline__ u32 block_exclusive(u32 x, u32* total) {
    constexpr u32 WARPS = SCAN_THREADS / 32;
    __shared__ u32 warp_sums[WARPS];
    const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const u32 within = warp_exclusive(x, lane);
    if (lane == 31) warp_sums[warp] = within + x;
    __syncthreads();
    if (warp == 0) {
        const u32 s = lane < WARPS ? warp_sums[lane] : 0;
        const u32 before = warp_exclusive(s, lane);
        if (lane < WARPS) warp_sums[lane] = before;
        if (lane == WARPS - 1) *total = before + s;
    }
    __syncthreads();
    return warp_sums[warp] + within;
}

// Each tile of `data[0..n]` scanned in place (exclusive), its total to `sums[tile]`.
extern "C" __global__ void __launch_bounds__(SCAN_THREADS)
    scan_tiles(u32* data, u64 n, u32* sums) {
    __shared__ u32 total;
    const u64 first =
        (u64)blockIdx.x * SCAN_THREADS * SCAN_ITEMS + (u64)threadIdx.x * SCAN_ITEMS;
    u32 values[SCAN_ITEMS];
    u32 own = 0;
#pragma unroll
    for (int i = 0; i < SCAN_ITEMS; ++i) {
        values[i] = first + i < n ? data[first + i] : 0;
        own += values[i];
    }
    u32 at = block_exclusive(own, &total);
#pragma unroll
    for (int i = 0; i < SCAN_ITEMS; ++i) {
        if (first + i < n) data[first + i] = at;
        at += values[i];
    }
    if (threadIdx.x == 0) sums[blockIdx.x] = total;
}

// Each tile of `data[0..n]` offset by its tile's scanned total `sums[tile]`.
extern "C" __global__ void __launch_bounds__(SCAN_THREADS)
    scan_add(u32* data, u64 n, const u32* sums) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += sums[i / ((u64)SCAN_THREADS * SCAN_ITEMS)];
}
