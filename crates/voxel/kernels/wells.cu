// The wells' terms of the perfusion solve (crates/voxel/src/perfusion/cuda.rs), from the balls
// of `wells.cuh`, which the engine prepends: compiled with `--fmad=false`, so each sum has the
// bits of the CPU's (crates/voxel/src/perfusion/cpu.rs).

// The flows into each voxel from the nodes of its wells, `sum g x_w` over its links in the order
// of the balls with `node[w]` the value of ball `w`'s node, added to 0. At the voxels with a link:
// `apply` (`load` 0) takes it from `y`, `y -= sum`; `load` (1) sets the multigrid's right-hand
// side to it plus the conjugate gradient's `r`, `b = r + sum` in `REAL`.
extern "C" __global__ void to_voxels(u32 nx, u32 ny, u32 nz, Wells wells, const float* tissue,
                                     const double* node, u32 load, const double* r, double* y,
                                     REAL* b) {
    const u64 i = row_thread();
    const u32 j = blockIdx.y, k = blockIdx.z;
    if (i >= nx) return;
    const u64 at = cell(i, j, k, nx, ny);
    double sum = 0.0;
    bool any = false;
    const auto every = [](u32) { return true; };
    for_each_covering(wells, (u32)i, j, k, tissue[at], every, [&](u32 w, double g) {
        sum += g * node[w];
        any = true;
    });
    if (!any) return;
    if (load) {
        b[at] = (REAL)(r[at] + sum);
    } else {
        y[at] -= sum;
    }
}

// The sum over each ball's links in the order of its voxels, a thread per ball: with `magnitude`
// 0, `sum g x[v]` from -0 (the flow into its node from voxels at `x`); with `magnitude` 1,
// `sum g (node[w] + |x[v]|)` from 0 (its couplings' magnitude, `node[w]` the absolute value of
// its node's).
extern "C" __global__ void ball_sums(Wells wells, const float* tissue, const double* x,
                                     const double* node, u32 magnitude, double* out) {
    const u64 w = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= wells.count) return;
    double sum;
    if (magnitude) {
        const double n = node[w];
        sum = 0.0;
        for_each_link(wells, (u32)w, tissue, [&](u64 v, double g) { sum += g * (n + fabs(x[v])); });
    } else {
        sum = -0.0;
        for_each_link(wells, (u32)w, tissue, [&](u64 v, double g) { sum += g * x[v]; });
    }
    out[w] = sum;
}
