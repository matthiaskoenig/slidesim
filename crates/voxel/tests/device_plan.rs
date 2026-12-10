//! The transport's plan built on a CUDA device ([`DeviceFlows`]) against the host's
//! ([`TransportPlan`] and its order), on set 10: every flow, each cell's depth and every
//! wavefront the host's bits (in single the host's flows rounded once, and with balls whose
//! rows hold more than 32 links, more than a warp's), a flow against the
//! pressures refused as a cycle naming its voxels, a run on the device's plan and one of a field
//! not advected the CPU's bits, the compact table of the well links each voxel's wells in their
//! order, the well links read from it and walked from the balls' bins the stored ones' bits, and
//! the build within 64 bytes per voxel in single at its estimate, its buffers' bytes those
//! counted.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `SLIDESIM_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use contracts::{FieldSpec, Precision, VoxelOptions, VoxelWellLinks};
use voxel::cuda::memory::{
    BYTES_PER_VOXEL_MAX, FlowCounts, compact_link_bytes, early_need, flows_buffers, output_buffers,
    plan_build_bytes, stores_well_links,
};
use voxel::fractions::SAMPLES;
use voxel::perfusion::{self, DevicePerfusion, PerfusionSolution};
use voxel::testing::{
    BoundaryKey, cuda_or_skip, device_boundary_order, plan_boundary_order, sweep_ball_chunks,
    sweep_rates,
};
use voxel::transport::{DeviceFlows, PlanSizes, Transport, TransportPlan, Upwind};
use voxel::wells::segments;
use voxel::{CudaDevice, Device, PerfusionProblem, VoxelError};

mod common;

use common::reference::{Case, DEFAULT_DT};
use common::sweep::{on_cuda, perfused_on_device};
use common::transport::set_10;

/// The threads of the host's work: the problems, the perfusions, the plans.
const THREADS: usize = 8;

/// `f` on a pool of `threads` threads.
fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

/// Set 10 in `mode` at `voxel_um` with its perfusion on the CPU in double to 1e-10: the problem,
/// the perfusion, the study's field and the bolus case's options.
fn perfused(
    mode: &str,
    voxel_um: f64,
) -> (PerfusionProblem, PerfusionSolution, FieldSpec, VoxelOptions) {
    perfused_with(mode, voxel_um, None)
}

/// [`perfused`] with the terminals' balls of radius `ball_um` where given (the scene's
/// otherwise).
fn perfused_with(
    mode: &str,
    voxel_um: f64,
    ball_um: Option<f64>,
) -> (PerfusionProblem, PerfusionSolution, FieldSpec, VoxelOptions) {
    on_threads(THREADS, || {
        let (mut spec, perfusion_spec, field, raw) = set_10(mode, voxel_um);
        if ball_um.is_some() {
            spec.terminal_ball_um = ball_um;
        }
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
        let cpu = Device::Cpu { threads: THREADS };
        let flow = perfusion::solve(&problem, &cpu, Precision::Double, 1e-10).unwrap();
        let options = Case::named(&format!("set10_{mode}_400um_bolus")).options();
        (problem, flow, field, options)
    })
}

/// The flows of `problem` with its perfusion `flow` built on `dev` in `precision`, from the
/// perfusion uploaded.
fn flows_in(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    dev: &CudaDevice,
    precision: Precision,
) -> Result<DeviceFlows, VoxelError> {
    let perfusion = DevicePerfusion::upload(problem, flow, dev)?.with_precision(precision);
    on_threads(THREADS, || {
        DeviceFlows::build(problem, perfusion, dev, VoxelWellLinks::Stored)
    })
}

/// The flows of `problem` with its perfusion `flow` built on `dev` in double.
fn flows_of(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    dev: &CudaDevice,
) -> Result<DeviceFlows, VoxelError> {
    flows_in(problem, flow, dev, Precision::Double)
}

/// The flows into a cell, each with where it comes from ([`DeviceFlows::view`]).
type InFlows = [(Upwind, f64)];

/// The flows `flows` with the bits of each flow rounded by `round`.
fn rounded(flows: &InFlows, round: impl Fn(f64) -> f64) -> Vec<(Upwind, u64)> {
    flows
        .iter()
        .map(|&(u, q)| (u, round(q).to_bits()))
        .collect()
}

/// The bits of `values`.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

/// The bits of the amounts of `transport` and of its boundaries' totals.
fn sums(transport: &Transport) -> Vec<u64> {
    let amounts = transport.amounts().unwrap();
    let totals = transport.boundary().unwrap();
    let mut sums = vec![amounts.tissue, amounts.lumen, totals.continuity];
    sums.extend(totals.inflow.iter().chain(&totals.outflow));
    bits(&sums)
}

#[test]
fn the_device_flows_equal_the_host_plan_bit_for_bit() {
    // Set 10 in its trees and its beads mode at 1000 and 400 um from a perfusion on the CPU
    // uploaded to the device. In double: the device's order (its cells by wavefront, so each
    // cell's depth and every wavefront's list) is the host's order's, every flow into each cell
    // (as the sweep holds it, with the cell or the boundary it comes from) and each cell's
    // continuity residual are the host plan's bits, and a transport's diffusion bound and
    // Courant number at the default step are the plan's bits. In single: the same order, every
    // flow the host's rounded to `float` once, the well links' those of single precision
    // (`link_flow_single`, in float from the pressures split into pairs of floats), and each
    // residual summed from them the host's bits.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for mode in ["trees", "beads"] {
        for voxel_um in [1000.0, 400.0] {
            let name = format!("set 10 {mode} at {voxel_um} um");
            let (problem, flow, field, options) = perfused(mode, voxel_um);
            let plan = on_threads(THREADS, || {
                TransportPlan::new(&problem, &flow, &field, &options).unwrap()
            });
            let order = plan.order();
            for precision in [Precision::Double, Precision::Single] {
                let name = format!("{name} in {precision:?}");
                let host = on_threads(THREADS, || plan.upwind_flows_in(precision));
                let segment_links = on_threads(THREADS, || plan.ball_segment_links_in(precision));
                let flows = flows_in(&problem, &flow, &dev, precision).unwrap();
                let view = flows.view().unwrap();
                // The boundary faces in the order of their totals: the bead links by the keys
                // the device wrote (their cells' voxels, then the directions), then the roots.
                let faces = device_boundary_order(&flows);
                assert_eq!(
                    faces,
                    plan_boundary_order(&plan),
                    "{name}: the faces' order"
                );
                let links = (faces.iter())
                    .filter(|f| matches!(f, BoundaryKey::BeadLink { .. }))
                    .count();
                assert_eq!(links > 0, mode == "beads", "{name}: {links} bead links");
                eprintln!(
                    "{name}: {} cells, {} wavefronts, built in {:.3} s",
                    plan.cells(),
                    order.depth(),
                    flows.build_time()
                );
                assert_eq!(flows.depth(), order.depth(), "{name}: the depth");
                assert_eq!(view.cells, order.cells(), "{name}: the cells by wavefront");
                for d in 0..order.depth() {
                    let list = &view.cells[view.offsets[d]..view.offsets[d + 1]];
                    assert_eq!(list, order.wavefront(d), "{name}: wavefront {d}");
                    for &c in list {
                        assert_eq!(order.depth_of(c as usize) as usize, d, "{name}: cell {c}");
                    }
                }
                for (c, (device, host)) in view.in_flows.iter().zip(&host).enumerate() {
                    assert_eq!(
                        rounded(device, |q| q),
                        rounded(host, |q| q),
                        "{name}: the flows into cell {c}"
                    );
                }
                // The links into the balls' nodes split at the grid's multiples of 16 along x,
                // where the sweep's segments of the ball sums end: with the flows above, the
                // links of each segment are the host's.
                assert_eq!(
                    view.segment_links, segment_links,
                    "{name}: the links into the nodes per segment of their balls' rows"
                );
                let split = (segment_links.iter())
                    .filter(|counts| counts.iter().filter(|&&n| n > 0).count() > 1)
                    .count();
                eprintln!("{name}: {split} nodes' balls flow into them from several segments");
                if mode == "trees" && voxel_um == 400.0 {
                    assert!(split > 0, "{name}: no ball flows in from several segments");
                }
                let continuity = on_threads(THREADS, || plan.continuity_in(precision));
                assert_eq!(
                    bits(&view.continuity),
                    bits(&continuity),
                    "{name}: the continuity residuals"
                );
                // In single the sum of each node's in-flows, the sweep's `q_in` of the node.
                let node_in_flows = match precision {
                    Precision::Single => on_threads(THREADS, || plan.node_in_flows_single()),
                    Precision::Double => Vec::new(),
                };
                let f32_bits = |q: &[f32]| q.iter().map(|q| q.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    f32_bits(&view.node_in_flows),
                    f32_bits(&node_in_flows),
                    "{name}: the nodes' in-flows"
                );
                if precision == Precision::Double {
                    let transport = Transport::on_device(
                        &flows, &problem, &field, &options, DEFAULT_DT, precision,
                    )
                    .unwrap();
                    assert_eq!(
                        transport.bound_dt().to_bits(),
                        plan.bound_dt().to_bits(),
                        "{name}: the diffusion bound"
                    );
                    let courant = on_threads(THREADS, || plan.courant(DEFAULT_DT));
                    assert_eq!(
                        transport.courant().to_bits(),
                        courant.to_bits(),
                        "{name}: the Courant number"
                    );
                }
            }
        }
    }
}

/// The most links of one row along x of a well's box in `problem`: a node's residual sums a row
/// 32 voxels at a time on the device.
fn widest_row(problem: &PerfusionProblem) -> usize {
    let nx = problem.grid.dims[0];
    let mut widest = 0;
    for w in 0..problem.wells.len() {
        let (voxels, _) = problem.wells.links(w, &problem.fractions);
        for row in voxels.chunk_by(|a, b| *a as usize / nx == *b as usize / nx) {
            widest = widest.max(row.len());
        }
    }
    widest
}

#[test]
fn a_ball_row_wider_than_a_warp_gives_the_host_residuals_bit_for_bit() {
    // Set 10 trees at 400 um with balls of 8000 um (the scene's are 4000 um), so that a row of a
    // ball's box holds more than 32 links and a node's residual takes its warp over a row more
    // than once. In double the device's depths, the cells by wavefront, the flows into each cell
    // and each continuity residual are the host plan's bits.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let name = "set 10 trees at 400 um with balls of 8000 um";
    let (problem, flow, field, options) = perfused_with("trees", 400.0, Some(8000.0));
    let widest = widest_row(&problem);
    assert!(
        widest > 32,
        "{name}: the widest row holds {widest} links, not above 32"
    );
    let plan = on_threads(THREADS, || {
        TransportPlan::new(&problem, &flow, &field, &options).unwrap()
    });
    let order = plan.order();
    let flows = flows_of(&problem, &flow, &dev).unwrap();
    let view = flows.view().unwrap();
    eprintln!("{name}: widest row {widest}, D {}", order.depth());
    assert_eq!(flows.depth(), order.depth(), "{name}: the depth");
    assert_eq!(view.cells, order.cells(), "{name}: the cells by wavefront");
    for d in 0..order.depth() {
        let list = &view.cells[view.offsets[d]..view.offsets[d + 1]];
        assert_eq!(list, order.wavefront(d), "{name}: wavefront {d}");
        for &c in list {
            assert_eq!(order.depth_of(c as usize) as usize, d, "{name}: cell {c}");
        }
    }
    let host = on_threads(THREADS, || plan.upwind_flows());
    for (c, (device, host)) in view.in_flows.iter().zip(&host).enumerate() {
        assert_eq!(
            rounded(device, |q| q),
            rounded(host, |q| q),
            "{name}: the flows into cell {c}"
        );
    }
    assert_eq!(
        bits(&view.continuity),
        bits(plan.continuity()),
        "{name}: the continuity residuals"
    );
    let segment_links = on_threads(THREADS, || plan.ball_segment_links());
    assert_eq!(
        view.segment_links, segment_links,
        "{name}: the links into the nodes per segment of their balls' rows"
    );
}

/// The most segments of a row of a ball's box that links into its node lie in, over the nodes
/// of `plan` of `problem`, from the links per segment `segment_links`
/// ([`TransportPlan::ball_segment_links`]).
fn most_segments_in_a_row(
    problem: &PerfusionProblem,
    plan: &TransportPlan,
    segment_links: &[Vec<u32>],
) -> usize {
    let wells = problem.wells.wells();
    let mut most = 0;
    for (n, counts) in segment_links[plan.tissue_cells()..].iter().enumerate() {
        if counts.is_empty() {
            continue;
        }
        let mut at = 0;
        for well in wells.iter().filter(|w| w.node as usize == n) {
            let per_row = segments(well.origin[0] as usize, well.size[0] as usize).count();
            let rows = (well.size[1] * well.size[2]) as usize;
            for row in counts[at..at + rows * per_row].chunks(per_row) {
                most = most.max(row.iter().filter(|&&k| k > 0).count());
            }
            at += rows * per_row;
        }
        assert_eq!(at, counts.len(), "node {n}'s segments");
    }
    most
}

#[test]
fn a_ball_of_rows_of_several_segments_steps_as_the_cpu_bit_for_bit() {
    // Set 10 trees at 400 um with balls of 8000 um: rows of a ball's box of 41 voxels flow into
    // its node from three segments and more, whose sums a device adding them in another order
    // (or whole rows) would round otherwise. In double, from concentrations over 16 decades, the
    // rate of every cell (the parts of the Courant number), the concentrations after each of three
    // steps and the sums of the balls' tasks of each step are the CPU's bits.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let name = "set 10 trees at 400 um with balls of 8000 um";
    let (problem, flow, field, options) = perfused_with("trees", 400.0, Some(8000.0));
    let plan = on_threads(THREADS, || {
        TransportPlan::new(&problem, &flow, &field, &options)
            .unwrap()
            .with_step(DEFAULT_DT)
            .unwrap()
    });
    let segment_links = on_threads(THREADS, || plan.ball_segment_links());
    let most = most_segments_in_a_row(&problem, &plan, &segment_links);
    eprintln!("{name}: a row of a ball flows in from up to {most} segments");
    assert!(most >= 3, "{name}: rows of {most} segments at most");
    let values: Vec<f64> = (common::spread_values(plan.cells(), 17).iter())
        .map(|u| u.abs())
        .collect();
    let mut cpu = Transport::new(plan, THREADS).unwrap();
    let mut gpu = on_threads(THREADS, || {
        on_cuda(
            &problem,
            &flow,
            &field,
            &options,
            DEFAULT_DT,
            &dev,
            Precision::Double,
        )
    });
    let (g, c) = (sweep_rates(&gpu).unwrap(), sweep_rates(&cpu).unwrap());
    assert_eq!(g.len(), c.len(), "{name}: the cells");
    let differing: Vec<usize> = (0..c.len())
        .filter(|&i| g[i].to_bits() != c[i].to_bits())
        .collect();
    assert!(
        differing.is_empty(),
        "{name}: {} cells' rates differ, the first {:?}",
        differing.len(),
        differing.first().map(|&i| (i, g[i], c[i]))
    );
    cpu.set_state(&values).unwrap();
    gpu.set_state(&values).unwrap();
    for step in 1..=3 {
        let t = f64::from(step) * DEFAULT_DT;
        cpu.advance(t).unwrap();
        gpu.advance(t).unwrap();
        let (g, c) = (gpu.state().unwrap(), cpu.state().unwrap());
        let differing = (0..c.len())
            .filter(|&i| g[i].to_bits() != c[i].to_bits())
            .count();
        assert_eq!(differing, 0, "{name}: step {step}, concentrations differ");
        // The parts of the nodes' sums: each task's 32 rows, a box's last ones padded with -0.0
        // on the device (a chunk of rows without links into the node sums to -0.0, which a
        // padding of +0.0 would make +0.0).
        let (g, c) = (
            sweep_ball_chunks(&gpu).unwrap(),
            sweep_ball_chunks(&cpu).unwrap(),
        );
        assert_eq!(
            g.iter().map(|(key, _)| *key).collect::<Vec<_>>(),
            c.iter().map(|(key, _)| *key).collect::<Vec<_>>(),
            "{name}: step {step}, the balls' tasks"
        );
        let differing: Vec<_> = (g.iter().zip(&c))
            .filter(|((_, g), (_, c))| g.map(f64::to_bits) != c.map(f64::to_bits))
            .collect();
        assert!(
            differing.is_empty(),
            "{name}: step {step}, {} of {} tasks' sums differ, the first (well, chunk) and the \
             sums on the device and the CPU: {:?}",
            differing.len(),
            g.len(),
            differing.first()
        );
        let empty = (c.iter())
            .filter(|(_, [q, _])| q.to_bits() == (-0.0f64).to_bits())
            .count();
        assert!(
            empty > 0,
            "{name}: no chunk of rows without links into its node"
        );
    }
}

#[test]
fn a_negative_conductance_is_refused_as_a_cycle() {
    // Set 10 trees at 1000 um: one tissue face's conductance negated before the flows are built
    // makes its flow run against the pressures, from the lower voxel's pressure to the higher;
    // the build refuses it as a cycle naming both voxels and their pressures.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (mut problem, flow, _, _) = perfused("trees", 1000.0);
    let [nx, ny, _] = problem.grid.dims;
    let free = |v: usize| problem.fractions.tissue(v) > 0.0;
    let v = (0..problem.grid.len() - 1)
        .find(|&v| {
            v % nx + 1 < nx
                && free(v)
                && free(v + 1)
                && problem.face_g[0][v] > 0.0
                && flow.tissue_pa[v] != flow.tissue_pa[v + 1]
        })
        .expect("a face along x between two cells with a flow");
    problem.face_g[0][v] = -problem.face_g[0][v];
    let name = |v: usize| format!("voxel [{}, {}, {}]", v % nx, v / nx % ny, v / (nx * ny));
    let error = flows_of(&problem, &flow, &dev).unwrap_err();
    let VoxelError::Cycle {
        up,
        down,
        up_pa,
        down_pa,
    } = error
    else {
        panic!("{error:?}");
    };
    let (high, low) = if flow.tissue_pa[v] > flow.tissue_pa[v + 1] {
        (v, v + 1)
    } else {
        (v + 1, v)
    };
    assert_eq!((up, down), (name(low), name(high)));
    assert_eq!(
        (up_pa.to_bits(), down_pa.to_bits()),
        (
            flow.tissue_pa[low].to_bits(),
            flow.tissue_pa[high].to_bits()
        )
    );
}

#[test]
fn a_run_on_the_device_plan_equals_the_cpu_bit_for_bit() {
    // Set 10 trees at 400 um with the bolus in double, 60 s at the default step: the
    // concentrations, the amounts, the boundaries' totals and the compensation's amount of the
    // sweep on the device's plan are the CPU's bits.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (problem, flow, field, options) = perfused("trees", 400.0);
    let plan = on_threads(THREADS, || {
        TransportPlan::new(&problem, &flow, &field, &options)
            .unwrap()
            .with_step(DEFAULT_DT)
            .unwrap()
    });
    let mut cpu = Transport::new(plan, THREADS).unwrap();
    let mut gpu = on_threads(THREADS, || {
        on_cuda(
            &problem,
            &flow,
            &field,
            &options,
            DEFAULT_DT,
            &dev,
            Precision::Double,
        )
    });
    assert_eq!(gpu.depth(), cpu.depth(), "the depth");
    assert_eq!(gpu.bound_dt().to_bits(), cpu.bound_dt().to_bits());
    assert_eq!(gpu.courant().to_bits(), cpu.courant().to_bits());
    for t in [DEFAULT_DT, 5.0, 20.0, 60.0] {
        cpu.advance(t).unwrap();
        gpu.advance(t).unwrap();
        let (g, c) = (gpu.state().unwrap(), cpu.state().unwrap());
        let differing: Vec<usize> = (0..c.len())
            .filter(|&i| g[i].to_bits() != c[i].to_bits())
            .collect();
        assert!(
            differing.is_empty(),
            "at {t} s: {} concentrations differ, the first cell {:?}: {} on the GPU, {} \
             on the CPU",
            differing.len(),
            differing.first(),
            differing.first().map_or(f64::NAN, |&i| g[i]),
            differing.first().map_or(f64::NAN, |&i| c[i])
        );
        assert_eq!(sums(&gpu), sums(&cpu), "at {t} s: the sums");
    }
}

#[test]
fn a_still_field_on_the_device_equals_the_cpu_bit_for_bit() {
    // Set 10 beads at 1000 um with the bolus in double, its field not advected (diffusion alone,
    // the flows unread, every cell stepped in one launch), 60 s at the default step: the
    // concentrations, the amounts and the boundaries' totals are the CPU's bits, as are the
    // diffusion bound (the beads' links among its faces), the depth (one wavefront) and the
    // Courant number (0).
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (problem, flow, mut field, options) = perfused("beads", 1000.0);
    field.advection = false;
    let plan = on_threads(THREADS, || {
        TransportPlan::new(&problem, &flow, &field, &options)
            .unwrap()
            .with_step(DEFAULT_DT)
            .unwrap()
    });
    let courant = on_threads(THREADS, || plan.courant(DEFAULT_DT));
    let mut cpu = Transport::new(plan, THREADS).unwrap();
    let mut gpu = on_threads(THREADS, || {
        on_cuda(
            &problem,
            &flow,
            &field,
            &options,
            DEFAULT_DT,
            &dev,
            Precision::Double,
        )
    });
    assert_eq!(gpu.depth(), cpu.depth(), "the depth");
    assert_eq!(gpu.bound_dt().to_bits(), cpu.bound_dt().to_bits());
    assert_eq!(gpu.courant().to_bits(), courant.to_bits());
    for t in [DEFAULT_DT, 5.0, 20.0, 60.0] {
        cpu.advance(t).unwrap();
        gpu.advance(t).unwrap();
        let (g, c) = (gpu.state().unwrap(), cpu.state().unwrap());
        let differing = (0..c.len()).filter(|&i| g[i].to_bits() != c[i].to_bits());
        assert_eq!(differing.count(), 0, "at {t} s: the concentrations");
        assert_eq!(sums(&gpu), sums(&cpu), "at {t} s: the sums");
    }
}

#[test]
fn the_plan_build_peaks_within_64_bytes_per_voxel_in_single() {
    // Set 10 trees at 200 um in single precision (2.5e7 voxels, 33 wells, 8.2e5 links), the
    // perfusion solved on the device, without and with a volume source (a secretion on every
    // other voxel, its bits and a `REAL` per cell): over the build of the flows (the perfusion's
    // pressures and conductances on the device, freed by the build) the engine's buffers take at
    // most BYTES_PER_VOXEL_MAX bytes per voxel at the build's peak, the estimate the build checks
    // against the free memory counts them, at most 2 % above, and the flows hold the bytes of
    // the buffers counted with the build's counts. The well links are stored here, as walking
    // them would take more (`stores_well_links`), whatever the card's free memory.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (spec, perfusion_spec, _, raw) = set_10("trees", 200.0);
    let problem = on_threads(THREADS, || {
        PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap()
    });
    for sourced in [false, true] {
        let perfusion = on_threads(THREADS, || perfused_on_device(&problem, &dev, sourced));
        let sizes = PlanSizes {
            source: sourced,
            ..PlanSizes::of(&problem)
        };
        let voxels = sizes.voxels as f64;
        let need = |stored| early_need(&sizes, 1, None, None, Precision::Single, stored);
        assert!(stores_well_links(
            &sizes,
            need(true),
            need(false),
            0,
            24 << 30
        ));
        // The solve's own peak is the perfusion's: the build's starts here, with the perfusion's
        // buffers held, four of 8 bytes per voxel, which the build takes and frees.
        let before = dev.live_bytes() - 32 * sizes.voxels;
        dev.reset_peak_bytes();
        let flows = on_threads(THREADS, || {
            DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Stored)
        })
        .unwrap();
        let peak = dev.peak_bytes() - before;
        assert!(flows.stores_well_links(), "the links stored");
        let counts = flows.counts();
        let held = dev.live_bytes() - before;
        let exact: u64 = (flows_buffers(&sizes, &counts, Precision::Single).iter())
            .chain(&output_buffers(&sizes))
            .sum();
        assert_eq!(
            held, exact,
            "source {sourced}: the bytes held and those of the buffers counted"
        );
        let room = FlowCounts::room(&sizes);
        let estimate = plan_build_bytes(&sizes, &room, Precision::Single);
        eprintln!(
            "set 10 trees at 200 um, source {sourced}: {} voxels, {} cells, {} well links \
             stored: the build's buffers {peak} bytes at the peak ({:.2} per voxel), the estimate \
             {estimate} ({:.2} per voxel, {:.4} of the peak); the flows hold {held} ({:.2} per \
             voxel), built in {:.3} s",
            sizes.voxels,
            sizes.cells,
            counts.well_links,
            peak as f64 / voxels,
            estimate as f64 / voxels,
            estimate as f64 / peak as f64,
            held as f64 / voxels,
            flows.build_time(),
        );
        assert!(
            peak as f64 / voxels <= BYTES_PER_VOXEL_MAX as f64,
            "source {sourced}: {:.2} bytes per voxel at the build's peak",
            peak as f64 / voxels
        );
        assert!(
            estimate >= peak && estimate as f64 <= 1.02 * peak as f64,
            "source {sourced}: the estimate {estimate} against the peak {peak}"
        );
        drop(flows);
        assert_eq!(dev.live_bytes(), before, "the flows freed all");
    }
}

#[test]
fn each_stored_link_into_a_node_is_held_once_by_the_cell_it_flows_from() {
    // Set 10 trees at 1000 and 400 um with the well links stored: in single precision each
    // tissue cell holds the flow of every link out of it into a ball's node, the bits of that
    // link's entry in the node's rows, each link once and no other (with which the cell takes the
    // link's amount itself, the node's tasks adding it to the node's: a link held twice or not
    // at all would book its amount twice or never); a node holds none. In double no cell holds
    // any (the double sweep sums the links at the node).
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    for voxel_um in [1000.0, 400.0] {
        let (problem, flow, _, _) = perfused("trees", voxel_um);
        let tissue = PlanSizes::of(&problem).cells as usize - problem.graph.nodes.len();
        for precision in [Precision::Double, Precision::Single] {
            let name = format!("set 10 trees at {voxel_um} um in {precision:?}");
            let view = flows_in(&problem, &flow, &dev, precision)
                .unwrap()
                .view()
                .unwrap();
            if precision == Precision::Double {
                assert!(
                    view.out_flows.is_empty(),
                    "{name}: the cells hold links out"
                );
                continue;
            }
            // The links into the nodes by the tissue cell they flow from: the flows into a node
            // from a tissue cell (its edges come from nodes).
            let mut into_nodes = vec![Vec::new(); view.cells.len()];
            for into in &view.in_flows[tissue..] {
                for &(from, q) in into {
                    if let Upwind::Cell(c) = from
                        && (c as usize) < tissue
                    {
                        into_nodes[c as usize].push((q as f32).to_bits());
                    }
                }
            }
            assert_eq!(
                view.out_flows.len(),
                view.cells.len(),
                "{name}: a list per cell"
            );
            let mut links = 0;
            for (c, (held, into)) in view.out_flows.iter().zip(&mut into_nodes).enumerate() {
                let mut held: Vec<u32> = held.iter().map(|&q| (q as f32).to_bits()).collect();
                held.sort_unstable();
                into.sort_unstable();
                assert_eq!(&held, into, "{name}: the links out of cell {c}");
                links += held.len();
            }
            eprintln!("{name}: {links} links out of the tissue cells, each held once");
            assert!(links > 0, "{name}: no link flows into a node");
        }
    }
}

#[test]
fn compact_links_list_each_voxels_wells_in_order() {
    // Set 10 trees at 400 um: the compact table of the well links built on the device lists per
    // voxel the wells whose balls hold a sample of it, in the order of the wells, as the host's
    // `Wells::for_each_covering` finds them, each with the voxel's samples inside the ball (some,
    // at most all), in double and in single; its last start is the problem's count of links.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (problem, ..) = perfused("trees", 400.0);
    let voxels = problem.grid.len();
    for precision in [Precision::Double, Precision::Single] {
        let (start, entry) = voxel::testing::compact_links(&dev, &problem, precision)
            .unwrap()
            .expect("set 10 trees has wells");
        assert_eq!(
            start.len(),
            voxels + 1,
            "{precision:?}: a start per voxel and the end"
        );
        assert_eq!(
            start[voxels],
            problem.wells.sizes().links,
            "{precision:?}: the links"
        );
        assert!(!entry.is_empty(), "{precision:?}: no link");
        let samples = SAMPLES as u32;
        for v in 0..voxels {
            let mut host = Vec::new();
            (problem.wells)
                .for_each_covering(v, problem.fractions.tissue(v), |w, _| host.push(w as u32));
            let table = &entry[start[v] as usize..start[v + 1] as usize];
            let wells: Vec<u32> = table.iter().map(|e| e >> 8).collect();
            assert_eq!(wells, host, "{precision:?}: the wells of voxel {v}");
            assert!(
                table.iter().all(|e| (1..=samples).contains(&(e & 0xff))),
                "{precision:?}: the samples inside the balls of voxel {v}"
            );
        }
    }
}

#[test]
fn a_compact_table_start_passes_32_bits() {
    // The compact table of the well links holds its starts in 64 bits (the device's table
    // downloads as such) and takes 8 bytes per voxel and the end and 4 per link, so that set
    // 10000 trees at 100 um, 2e8 voxels and 6.7e9 links (past 32 bits), takes 2.84e10 bytes.
    let _starts_in_64_bits: fn(&voxel::testing::CompactTable) -> &Vec<u64> = |table| &table.0;
    let (voxels, links) = (200_000_000u64, 6_700_000_000u64);
    assert!(links > u64::from(u32::MAX));
    assert_eq!(
        compact_link_bytes(voxels, links),
        6_700_000_000 * 4 + (200_000_000 + 1) * 8
    );
}

#[test]
fn a_plan_of_2_pow_24_wells_or_more_walks_the_bins() {
    // The well links found from the balls are read from their compact table where it holds them
    // (fewer than 2^24 wells, a link's 24 bits) and else walked from the balls' bins, not refused:
    // set 10 trees at 1000 um, and its sizes with 2^24 wells.
    let (problem, ..) = perfused("trees", 1000.0);
    let sizes = PlanSizes::of(&problem);
    assert!(FlowCounts::room_with(&sizes, false).table_links);
    assert!(!FlowCounts::room_with(&sizes, true).table_links, "stored");
    let many = PlanSizes {
        wells: voxel::WellSizes {
            wells: 1 << 24,
            ..sizes.wells
        },
        ..sizes
    };
    assert!(!FlowCounts::room_with(&many, false).table_links);
    let less = PlanSizes {
        wells: voxel::WellSizes {
            wells: (1 << 24) - 1,
            ..sizes.wells
        },
        ..sizes
    };
    assert!(FlowCounts::room_with(&less, false).table_links);
}

#[test]
fn the_wide_scan_of_the_compact_tables_starts_passes_32_bits() {
    // The 64-bit scan that makes a compact table's starts from its rows' counts, on the device:
    // 5000 counts of 2^31 + k (more than two tiles of 2048, so the tiles' totals are scanned and
    // added too), every start and the total past `u32::MAX` but the first, each the host's sum.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let counts: Vec<u64> = (0..5000u64).map(|k| (1 << 31) + k).collect();
    let starts = voxel::testing::scan_wide(&dev, &counts).unwrap();
    let mut sum = 0u64;
    for (k, &count) in counts.iter().enumerate() {
        assert_eq!(starts[k], sum, "the start of row {k}");
        sum += count;
    }
    assert_eq!(starts[counts.len()], sum, "the total");
    assert!(starts[2] > u64::from(u32::MAX) && sum > 1 << 43);
}

#[test]
fn walked_well_links_step_as_the_stored_bit_for_bit() {
    // Set 10 trees at 400 um, its balls' rows split at the grid's multiples of 16: the flows
    // whose sweep finds the well links from the balls, in their compact table or walking the
    // balls' bins ([`voxel::testing::walk_the_bins`]), are those that store the well links, bit
    // for bit, in double and in single: every flow into each cell, each residual, the links into
    // the nodes per segment, the order, and a transport's diffusion bound, Courant number,
    // rates, states and sums over a minute. Each way the flows hold the bytes of the buffers
    // counted, and the build's estimate counts its peak.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (problem, flow, field, options) = perfused("trees", 400.0);
    let sizes = PlanSizes::of(&problem);
    for precision in [Precision::Double, Precision::Single] {
        let mut runs = Vec::new();
        for (links, bins) in [
            (VoxelWellLinks::Stored, false),
            (VoxelWellLinks::Walked, false),
            (VoxelWellLinks::Walked, true),
        ] {
            let _bins = bins.then(voxel::testing::walk_the_bins);
            let before = dev.live_bytes();
            let perfusion = DevicePerfusion::upload(&problem, &flow, &dev)
                .unwrap()
                .with_precision(precision);
            dev.reset_peak_bytes();
            let flows = on_threads(THREADS, || {
                DeviceFlows::build(&problem, perfusion, &dev, links)
            })
            .unwrap();
            let peak = dev.peak_bytes() - before;
            assert_eq!(
                flows.stores_well_links(),
                links == VoxelWellLinks::Stored,
                "{precision:?}, {links:?}"
            );
            // The build's estimate of either way counts its peak.
            let room = FlowCounts::room_with(&sizes, links == VoxelWellLinks::Stored);
            let estimate = plan_build_bytes(&sizes, &room, precision);
            eprintln!(
                "{precision:?}, {links:?}: the build's peak {peak} bytes, the estimate {estimate} \
                 ({:.4} of it)",
                estimate as f64 / peak as f64
            );
            assert!(
                estimate >= peak,
                "{precision:?}, {links:?}: the estimate {estimate} below the peak {peak}"
            );
            let exact: u64 = (flows_buffers(&sizes, &flows.counts(), precision).iter())
                .chain(&output_buffers(&sizes))
                .sum();
            assert_eq!(
                dev.live_bytes() - before,
                exact,
                "{precision:?}, {links:?}, bins {bins}: the bytes held and those of the buffers \
                 counted"
            );
            let way = match (links, bins) {
                (VoxelWellLinks::Stored, _) => "stored",
                (_, false) => "table",
                (_, true) => "bins",
            };
            assert_eq!(voxel::testing::well_links_way(&flows), way, "{precision:?}");
            let view = flows.view().unwrap();
            let in_flows: Vec<_> = (view.in_flows.iter()).map(|f| rounded(f, |q| q)).collect();
            let mut transport =
                Transport::on_device(&flows, &problem, &field, &options, DEFAULT_DT, precision)
                    .unwrap();
            let mut run = vec![
                bits(&[transport.bound_dt(), transport.courant()]),
                bits(&sweep_rates(&transport).unwrap()),
            ];
            for t in [5.0, 20.0, 60.0] {
                transport.advance(t).unwrap();
                run.push(bits(&transport.state().unwrap()));
                run.push(sums(&transport));
            }
            let out_flows: Vec<Vec<u64>> = (view.out_flows.iter())
                .map(|q| q.iter().map(|q| q.to_bits()).collect())
                .collect();
            runs.push((
                view.cells,
                view.offsets,
                in_flows,
                bits(&view.continuity),
                view.segment_links,
                run,
                out_flows,
            ));
        }
        let [stored, table, bins] = <[_; 3]>::try_from(runs).ok().unwrap();
        for (way, walked) in [("table", table), ("bins", bins)] {
            assert!(
                stored.0 == walked.0,
                "{precision:?}, {way}: the cells by wavefront"
            );
            assert!(stored.1 == walked.1, "{precision:?}, {way}: the wavefronts");
            assert!(
                stored.2 == walked.2,
                "{precision:?}, {way}: the flows into the cells"
            );
            assert!(stored.3 == walked.3, "{precision:?}, {way}: the residuals");
            assert!(
                stored.4 == walked.4,
                "{precision:?}, {way}: the links per segment"
            );
            assert!(
                stored.6 == walked.6,
                "{precision:?}, {way}: the links out of the cells"
            );
            for (k, (s, w)) in stored.5.iter().zip(&walked.5).enumerate() {
                let differing = s.iter().zip(w).filter(|(a, b)| a != b).count();
                assert_eq!(
                    differing, 0,
                    "{precision:?}, {way}: the run's values {k} (bound and Courant, rates, then \
                     states and sums at 5, 20 and 60 s)"
                );
            }
        }
    }
}

#[test]
fn the_flows_of_beads_hold_the_bytes_counted() {
    // Set 10 beads at 400 um, in double and in single: the flows hold the bytes of the buffers
    // counted (the bead links' records among them), and the build's estimate counts its peak.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (problem, flow, _, _) = perfused("beads", 400.0);
    let sizes = PlanSizes::of(&problem);
    assert!(
        sizes.beads && sizes.boundary_faces > 0,
        "the case has bead links"
    );
    for precision in [Precision::Double, Precision::Single] {
        let before = dev.live_bytes();
        let perfusion = DevicePerfusion::upload(&problem, &flow, &dev)
            .unwrap()
            .with_precision(precision);
        dev.reset_peak_bytes();
        let flows = on_threads(THREADS, || {
            DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Stored)
        })
        .unwrap();
        let peak = dev.peak_bytes() - before;
        let exact: u64 = (flows_buffers(&sizes, &flows.counts(), precision).iter())
            .chain(&output_buffers(&sizes))
            .sum();
        assert_eq!(
            dev.live_bytes() - before,
            exact,
            "{precision:?}: the bytes held and those of the buffers counted"
        );
        let estimate = plan_build_bytes(&sizes, &FlowCounts::room(&sizes), precision);
        eprintln!(
            "{precision:?}: {} bead links; the build's peak {peak} bytes, the estimate {estimate} \
             ({:.4} of it)",
            sizes.boundary_faces,
            estimate as f64 / peak as f64
        );
        assert!(
            estimate >= peak,
            "{precision:?}: the estimate {estimate} below the peak {peak}"
        );
        drop(flows);
        assert_eq!(
            dev.live_bytes(),
            before,
            "{precision:?}: the flows freed all"
        );
    }
}
