// The held links as the flows keep them (crates/voxel/src/transport/device_plan.rs): the faces
// between a tissue cell and a held voxel (a bead's, a lobule vein's), numbered by the cell's
// voxel and then by the direction in the order of a row (-z, -y, -x, +x, +y, +z), so in the order
// of their keys `6 v + k`. Per group of HELD_GROUP voxels a record of 32 bytes: the group's first
// held link, then per voxel of the group a byte of the directions of its held links (bit k for
// the direction k). A cell finds its held links from its voxel alone, in one load. The engine
// defines HELD_GROUP (the Rust `cuda::memory::HELD_GROUP`) before this file and puts it before
// the kernels that take the held links (plan.cu, sweep.cu).

#ifndef HELD_GROUP
#error "the engine defines HELD_GROUP, the voxels of a record of the held links"
#endif
static_assert(4 + HELD_GROUP == 32, "a record of the held links is 32 bytes");

// The directions of the held links of the voxel `v` (bit k for the direction k) of the records
// `records`, its first held link into `first`.
__device__ __forceinline__ u32 held_links_of(const u32* records, u64 v, u32& first) {
    const u64 g = v / HELD_GROUP;
    const u32 r = (u32)(v - g * HELD_GROUP);
    const uint4* record = (const uint4*)(records + 8 * g);
    const uint4 low = record[0], high = record[1];
    const u32 words[8] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
    // The voxel's byte, 4 + r of the record: in the word `at`, from the bit `shift`.
    const u32 at = 1 + r / 4, shift = 8 * (r % 4);
    u32 before = 0, mask = 0;
#pragma unroll
    for (u32 i = 1; i < 8; ++i) {
        if (i < at) before += __popc(words[i]);
        if (i == at) {
            before += __popc(words[i] & ((1u << shift) - 1u));
            mask = (words[i] >> shift) & 0x3fu;
        }
    }
    first = words[0] + before;
    return mask;
}

// The held link of the direction `k` of a voxel whose held links are `mask` from `first`.
__device__ __forceinline__ u32 held_link_at(u32 mask, u32 first, int k) {
    return first + __popc(mask & ((1u << k) - 1u));
}
