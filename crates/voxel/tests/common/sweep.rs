//! Helpers of the tests of the implicit sweep: the explicit scheme's stable step, the steps of the
//! properties, a transport on one CPU thread, the partitions of a grid and the results compared
//! between transports, random states, and the couplings of each cell found from the perfusion's
//! own arrays, of which a test computes what the sweep must give.

use contracts::{Coefficient, FieldSpec, PERFUSION_RTOL, Precision, VoxelOptions, VoxelWellLinks};
use std::sync::Arc;
use voxel::partition::{Axis, Partition, layer_weights};

use voxel::perfusion::{self, DevicePerfusion, PerfusionSolution, VolumeSource};
use voxel::transport::{DeviceFlows, Transport, TransportPlan};
use voxel::{CudaDevice, PerfusionProblem};

use super::box_with_bead_faces;
use super::transport::{field, on_one_thread};

/// The steps of the property tests, in multiples of the explicit scheme's stable step
/// ([`explicit_limit`]).
pub const MULTIPLES: [f64; 3] = [1.0, 10.0, 100.0];

/// The stable step of the explicit scheme the sweep replaces: `min_c 0.45 S_c / (in_c + out_c +
/// D_c + max(0, -d_c))` over the cells, with the sums of the flows into and out of the cell, of
/// its diffusive conductances and its continuity residual `d_c = out_c - in_c - Q_c` net of its
/// volume source `Q_c` ([`TransportPlan::source`], 0 without one); infinite where no cell has a
/// flow or diffuses. Computed on one thread.
pub fn explicit_limit(plan: &TransportPlan) -> f64 {
    let (in_flows, diffusive) = on_one_thread(|| (plan.in_flows(), plan.diffusive_conductances()));
    (plan.storage().iter().enumerate())
        .map(|(c, &s)| {
            let d = plan.continuity()[c];
            let source = plan.source().get(c).copied().unwrap_or(0.0);
            let out = in_flows[c] + source + d;
            let rate = in_flows[c] + out + diffusive[c] + (-d).max(0.0);
            if rate > 0.0 {
                0.45 * s / rate
            } else {
                f64::INFINITY
            }
        })
        .fold(f64::INFINITY, f64::min)
}

/// `plan` with the sweep's step `k` times its [`explicit_limit`]. Computed on one thread.
pub fn at_multiple(plan: TransportPlan, k: f64) -> TransportPlan {
    let dt = k * explicit_limit(&plan);
    assert!(dt.is_finite() && dt > 0.0, "the step {dt} s");
    on_one_thread(|| plan.with_step(dt)).unwrap()
}

/// The voxel size of a channel ([`source_channel`]) in um.
pub const CHANNEL_UM: f64 = 100.0;

/// A channel of `n` full tissue voxels of [`CHANNEL_UM`] in a row along x between an arterial
/// bead (tag 1, the voxel at `x = 0`) and a venous one (tag 3, at `x = n + 1`), and steady flows
/// that carry a volume source of `rate_per_s` on every voxel ([`VolumeSource`]): the face below
/// the channel's voxel `i` (from 0, the arterial bead's face for `i = 0`) carries `q0 + i
/// rate_per_s h^3` um^3/s towards +x and the venous bead's face `q0 + n rate_per_s h^3`, so each
/// voxel's out-flow exceeds its in-flow by its source `rate_per_s h^3`. The pressures fall along
/// x by 1 Pa a voxel, the direction of every flow, and the conductance of each face along x is
/// its flow over that 1 Pa: a device, which computes the flows `g (p_v - p_w)` from the
/// conductances and the pressures, has the same flows to the bit.
pub fn source_channel(n: usize, q0: f64, rate_per_s: f64) -> (PerfusionProblem, PerfusionSolution) {
    let mut problem = box_with_bead_faces([n + 2, 1, 1], CHANNEL_UM, (n + 1) as f64, 0.0);
    let voxels = problem.grid.len();
    let volume = problem.grid.voxel_volume_um3();
    let face = |i: usize| q0 + i as f64 * rate_per_s * volume;
    let along_x: Vec<f64> = (0..voxels)
        .map(|i| if i <= n { face(i) } else { 0.0 })
        .collect();
    problem.face_g[0].clone_from(&along_x);
    let flow = PerfusionSolution {
        tissue_pa: (0..voxels).map(|x| (n + 1 - x) as f64).collect(),
        node_pa: Vec::new(),
        face_flux: [along_x, vec![0.0; voxels], vec![0.0; voxels]],
        edge_flow: Vec::new(),
        held_flow: vec![face(0), 0.0, -face(n)],
        root_flow: Vec::new(),
        terminal_flow: Vec::new(),
        iterations: 0,
        residual: 0.0,
        imbalance: 0.0,
        imbalance_tolerance: 0.0,
        volume_source: Some(VolumeSource {
            rate_per_s,
            voxels: None,
        }),
        well_links: None,
    };
    (problem, flow)
}

/// The rate per s of the secretion of the sourced perfusions ([`perfused_on_device`]).
pub const SECRETION_PER_S: f64 = 1e-4;

/// The perfusion of `problem` solved on `dev` in single precision (at [`PERFUSION_RTOL`]), held
/// on the device for the build of its flows (four buffers of 8 bytes per voxel); where `sourced`
/// with a secretion of [`SECRETION_PER_S`] on every other voxel, a word of bits per 64 voxels as a
/// bile run's source, uploaded again with it (the same four buffers).
pub fn perfused_on_device(
    problem: &PerfusionProblem,
    dev: &CudaDevice,
    sourced: bool,
) -> DevicePerfusion {
    let (mut solution, perfusion) =
        perfusion::solve_on_device(problem, dev, Precision::Single, PERFUSION_RTOL).unwrap();
    if !sourced {
        return perfusion;
    }
    drop(perfusion);
    let words = problem.grid.len().div_ceil(64);
    solution.volume_source = Some(VolumeSource {
        rate_per_s: SECRETION_PER_S,
        voxels: Some(Arc::from(vec![0x5555_5555_5555_5555u64; words])),
    });
    (DevicePerfusion::upload(problem, &solution, dev).unwrap()).with_precision(Precision::Single)
}

/// The field of the channels ([`source_channel`]): the gadoxetate field (porosity 0.15) at 0 mM,
/// advected, held at 1 mM at the arterial bead, with the diffusion coefficient `diffusion`
/// um^2/s.
pub fn channel_field(diffusion: f64) -> FieldSpec {
    let mut field = field(0.0, true, &["A_terminal"], 1.0);
    field.diffusion = Coefficient::Constant(diffusion);
    field
}

/// The transport of `plan` on one CPU thread, in double precision.
pub fn cpu(plan: TransportPlan) -> Transport {
    Transport::new(plan, 1).unwrap()
}

/// The partition of `problem`'s grid along `axis` into `cards` slabs of `blocks` blocks each,
/// balancing the tissue of its layers ([`layer_weights`]).
pub fn cut(problem: &PerfusionProblem, axis: Axis, cards: usize, blocks: usize) -> Partition {
    let weights = layer_weights(problem, axis);
    Partition::new(problem.grid.dims, axis, cards, blocks, &weights).unwrap()
}

/// What a test compares of two transports bit for bit: the state, the amounts, the boundary's
/// totals and the compensation, each value's bits.
pub fn results(transport: &Transport) -> Vec<u64> {
    let amounts = transport.amounts().unwrap();
    let totals = transport.boundary().unwrap();
    (transport.state().unwrap().into_iter())
        .chain([amounts.tissue, amounts.lumen, totals.continuity])
        .chain(totals.inflow)
        .chain(totals.outflow)
        .map(f64::to_bits)
        .collect()
}

/// The implicit sweep of `field` through `problem` with its perfusion `flow` and `options` at the
/// step `dt` s on the CUDA device `dev` in `precision`: the one place the CUDA tests build a
/// transport, the perfusion uploaded to the device and the flows built there
/// ([`DeviceFlows::build`]).
pub fn on_cuda(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    field: &FieldSpec,
    options: &VoxelOptions,
    dt: f64,
    dev: &CudaDevice,
    precision: Precision,
) -> Transport {
    let perfusion = DevicePerfusion::upload(problem, flow, dev)
        .unwrap()
        .with_precision(precision);
    let flows = DeviceFlows::build(problem, perfusion, dev, VoxelWellLinks::Table).unwrap();
    Transport::on_device(&flows, problem, field, options, dt, precision).unwrap()
}

/// [`on_cuda`] of each of `fields` on the same flows, built once on `dev`, as a run of several
/// fields builds them.
pub fn fields_on_cuda(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    fields: &[FieldSpec],
    options: &VoxelOptions,
    dt: f64,
    dev: &CudaDevice,
    precision: Precision,
) -> Vec<Transport> {
    let perfusion = DevicePerfusion::upload(problem, flow, dev)
        .unwrap()
        .with_precision(precision);
    let flows = DeviceFlows::build(problem, perfusion, dev, VoxelWellLinks::Table).unwrap();
    (fields.iter())
        .map(|field| Transport::on_device(&flows, problem, field, options, dt, precision).unwrap())
        .collect()
}

/// `n` concentrations in `[0, 1)` from the seed `seed`: splitmix64's sequence, the top 53 bits of
/// each draw over `2^53`.
pub fn random_state(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64
        })
        .collect()
}

/// What is at the other end of a coupling of a cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Other {
    /// A cell of the plan.
    Cell(usize),
    /// A boundary of the plan, by its index in [`TransportPlan::boundaries`].
    Boundary(usize),
}

/// A face, edge, well link, held link or root of a cell: what is at its other end, the flow into
/// the cell (negative where blood leaves) and the diffusive conductance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coupling {
    /// The other end.
    pub other: Other,
    /// The flow into the cell in um^3/s.
    pub q: f64,
    /// The diffusive conductance in um^3/s.
    pub d: f64,
}

/// The couplings of each cell of `plan`, the plan of `field` through `problem` with its
/// perfusion `flow`, found from the perfusion's own arrays and not from the plan's faces: the
/// tissue faces between two cells and the held links in the order of their lower voxel and then
/// their axis, the edges, the well links and the roots. A tissue face and a held link of an
/// inflow diffuse with `d phi h hmean(tissue)`, a wall face with `d phi h t / theta` of its
/// cell's tissue fraction `t`; nothing flows where the field is not advected.
pub fn couplings(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    field: &FieldSpec,
    plan: &TransportPlan,
) -> Vec<Vec<Coupling>> {
    let constant = |c: &Coefficient| match c {
        Coefficient::Constant(x) => *x,
        Coefficient::Table(_) => panic!("a coefficient by map"),
    };
    let grid = &problem.grid;
    let open = constant(&field.diffusion) * constant(&field.porosity) * grid.voxel_um;
    let tissue = problem.fractions.tissue_values();
    let hmean = |a: f32, b: f32| {
        let (a, b) = (f64::from(a), f64::from(b));
        if a > 0.0 && b > 0.0 {
            2.0 * a * b / (a + b)
        } else {
            0.0
        }
    };
    let advected = |q: f64| if field.advection { q } else { 0.0 };
    let mut couplings = vec![Vec::new(); plan.cells()];
    let [nx, ny, _] = grid.dims;
    let stride = [1, nx, nx * ny];
    for v in 0..grid.len() {
        for d in 0..3 {
            if grid.ijk(v)[d] + 1 == grid.dims[d] {
                continue;
            }
            let w = v + stride[d];
            let q = advected(flow.face_flux[d][v]);
            let conductance = open * hmean(tissue[v], tissue[w]);
            match (plan.cell_of_voxel(v), plan.cell_of_voxel(w)) {
                (Some(a), Some(b)) => {
                    let face = |other, q| Coupling {
                        other: Other::Cell(other),
                        q,
                        d: conductance,
                    };
                    couplings[a].push(face(b, -q));
                    couplings[b].push(face(a, q));
                }
                (Some(cell), None) | (None, Some(cell)) => {
                    // The cell's voxel and the direction from it to the held voxel, its key.
                    let (tag, into, key) = if plan.cell_of_voxel(v).is_some() {
                        (problem.held_at(w), -q, 6 * v as u64 + 3 + d as u64)
                    } else {
                        (problem.held_at(v), q, 6 * w as u64 + 2 - d as u64)
                    };
                    if tag == 0 {
                        continue;
                    }
                    let cell_voxel = (key / 6) as usize;
                    let diffusive = match problem.wall_face(key) {
                        _ if !problem.held[usize::from(tag) - 1].inflow => 0.0,
                        Some(wall) => {
                            open * (f64::from(tissue[cell_voxel]) / f64::from(wall.theta))
                        }
                        None => conductance,
                    };
                    couplings[cell].push(Coupling {
                        other: Other::Boundary(usize::from(tag) - 1),
                        q: into,
                        d: diffusive,
                    });
                }
                (None, None) => {}
            }
        }
    }
    let node = |n: u32| plan.tissue_cells() + n as usize;
    let edge = |other, q| Coupling {
        other: Other::Cell(other),
        q,
        d: 0.0,
    };
    for (e, link) in problem.graph.edges.iter().enumerate() {
        let q = advected(flow.edge_flow[e]);
        couplings[node(link.a)].push(edge(node(link.b), -q));
        couplings[node(link.b)].push(edge(node(link.a), q));
    }
    for (w, well) in problem.wells.wells().iter().enumerate() {
        let (voxels, flows) = flow.well_flows(problem, w);
        for (&v, &q) in voxels.iter().zip(&flows) {
            let cell = plan.cell_of_voxel(v as usize).unwrap();
            let q = advected(q);
            couplings[cell].push(edge(node(well.node), q));
            couplings[node(well.node)].push(edge(cell, -q));
        }
    }
    let beads = if problem.held_tag.is_empty() {
        0
    } else {
        problem.held.len()
    };
    for (r, root) in problem.graph.roots.iter().enumerate() {
        couplings[node(root.node)].push(Coupling {
            other: Other::Boundary(beads + r),
            q: advected(flow.root_flow[r]),
            d: 0.0,
        });
    }
    couplings
}

/// The largest residual over the storage of a cell, `|S (u' - u) - dt sum_in Q (u_up' - u')| /
/// S`, of a step of `dt` s from the concentrations `u` at `t` s to `next` through `plan` with its
/// `couplings`: the backward Euler upwind system of the sweep, a boundary's value its inflow at
/// the step's end where blood enters (a field that does not diffuse: the diffusion's own system
/// follows the sweep).
pub fn residual(
    plan: &TransportPlan,
    couplings: &[Vec<Coupling>],
    (u, next): (&[f64], &[f64]),
    t: f64,
    dt: f64,
) -> f64 {
    let boundaries = plan.boundaries();
    let after = |other: Other| match other {
        Other::Cell(o) => next[o],
        Other::Boundary(b) => boundaries[b].inflow.at(t + dt),
    };
    (plan.storage().iter().enumerate())
        .map(|(c, &s)| {
            let mut r = s * (next[c] - u[c]);
            for k in &couplings[c] {
                assert_eq!(
                    k.d, 0.0,
                    "the sweep's system alone: a field that does not diffuse"
                );
                if k.q > 0.0 {
                    r -= dt * k.q * (after(k.other) - next[c]);
                }
            }
            (r / s).abs()
        })
        .fold(0.0, f64::max)
}
