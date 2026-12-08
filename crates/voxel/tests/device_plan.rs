//! The transport's plan built on a CUDA device ([`DeviceFlows`]) against the host's
//! ([`TransportPlan`] and its order), on set 10: every flow, each cell's depth and every
//! wavefront the host's bits (in single the host's flows rounded once, and with balls whose
//! rows hold more than 32 links, more than a warp's), a flow against the
//! pressures refused as a cycle naming its voxels, a run on the device's plan and one of a field
//! not advected the CPU's bits, and the device memory from the build through a transport within
//! 100 bytes per voxel, its buffers' bytes those counted.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `SLIDESIM_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use contracts::{FieldSpec, Precision, VoxelOptions};
use voxel::cuda::memory::{
    early_depth, flows_buffers, flows_bytes, output_buffers, output_bytes, plan_build_bytes,
    sweep_bytes, transport_buffers, transport_bytes,
};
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
use common::sweep::on_cuda;
use common::transport::set_10;

/// The most device memory the implicit sweep may take per voxel in single precision, in bytes:
/// the speed plan's budget of its flows and a field's transport without the run's map of the
/// voxels' slots, which counts with the output ([`voxel::cuda::memory::sweep_budget_bytes`]); above
/// the run's [`voxel::cuda::memory::BYTES_PER_VOXEL_MAX`], which the perfusion keeps and the sweep
/// does not yet.
const SWEEP_BUDGET_PER_VOXEL: u64 = 100;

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
    on_threads(THREADS, || DeviceFlows::build(problem, perfusion, dev))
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
    // flow the host's rounded to `float` once, each residual (summed from the rounded flows)
    // within their rounding of the host's.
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
            let host = on_threads(THREADS, || plan.upwind_flows());
            let segment_links = on_threads(THREADS, || plan.ball_segment_links());
            for precision in [Precision::Double, Precision::Single] {
                let name = format!("{name} in {precision:?}");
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
                let round = |q: f64| match precision {
                    Precision::Double => q,
                    Precision::Single => q as f32 as f64,
                };
                for (c, (device, host)) in view.in_flows.iter().zip(&host).enumerate() {
                    assert_eq!(
                        rounded(device, |q| q),
                        rounded(host, round),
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
                let continuity = plan.continuity();
                match precision {
                    Precision::Double => assert_eq!(
                        bits(&view.continuity),
                        bits(continuity),
                        "{name}: the continuity residuals"
                    ),
                    Precision::Single => {
                        for (c, (&d, &h)) in view.continuity.iter().zip(continuity).enumerate() {
                            // Each flow in and out rounded once, the outflows about the inflows,
                            // and the sum rounded.
                            let inflow: f64 = host[c].iter().map(|&(_, q)| q.abs()).sum();
                            let bound = f64::from(f32::EPSILON) * (2.0 * inflow + h.abs());
                            assert!(
                                (d - h).abs() <= bound,
                                "{name}: the continuity residual of cell {c}: {d} on the \
                                 device, {h} on the host, {bound} apart at most"
                            );
                        }
                    }
                }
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
        let (voxels, _) = problem.wells.links(w, &problem.fractions.tissue);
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
    let free = |v: usize| problem.fractions.tissue[v] > 0.0;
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
fn the_device_plan_peaks_within_100_bytes_per_voxel() {
    // Set 10 trees at 200 um in single precision, the perfusion solved on the device: from the
    // build of the flows (the perfusion's pressures and conductances on the device) through a
    // transport's first steps (its output's buffers allocated with it), the device memory the
    // driver gave up at its peak is at most SWEEP_BUDGET_PER_VOXEL per voxel. The free memory
    // is the device's: the test runs alone (.config/nextest.toml, and `device_alone` among the
    // tests of a process) on a GPU no other process allocates on meanwhile.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (spec, perfusion_spec, field, raw) = set_10("trees", 200.0);
    let options = Case::named("set10_trees_400um_bolus").options();
    dev.ensure_fits("a test's first reading of the free memory", 0)
        .unwrap();
    let free = dev.free_memory().unwrap();
    let (problem, perfusion) = on_threads(THREADS, || {
        let problem = PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap();
        let (_, perfusion) =
            perfusion::solve_on_device(&problem, &dev, Precision::Single, 1e-10).unwrap();
        (problem, perfusion)
    });
    // The solve's own peak is the perfusion's: the build's starts here. The build takes the
    // perfusion's buffers, four of 8 bytes per voxel, and frees them.
    dev.reset_peak_bytes();
    let sizes = PlanSizes::of(&problem);
    let before = dev.live_bytes() - 32 * sizes.voxels;
    let flows = on_threads(THREADS, || DeviceFlows::build(&problem, perfusion, &dev)).unwrap();
    let mut transport = Transport::on_device(
        &flows,
        &problem,
        &field,
        &options,
        DEFAULT_DT,
        Precision::Single,
    )
    .unwrap();
    // The bytes the buffers of the flows with the run's output, and the transport hold are those
    // counted, with the counts of the build.
    let held = dev.live_bytes() - before;
    let counts = flows.counts();
    let exact: u64 = (flows_buffers(&sizes, &counts, Precision::Single).iter())
        .chain(&transport_buffers(&sizes, &counts, Precision::Single))
        .chain(&output_buffers(&sizes))
        .sum();
    assert_eq!(
        held, exact,
        "the bytes held and those of the buffers counted"
    );
    let mut lowest = dev.free_memory().unwrap();
    for k in 1..=2 {
        transport.advance(k as f64 * DEFAULT_DT).unwrap();
        lowest = lowest.min(dev.free_memory().unwrap());
    }
    let lowest = lowest.min(dev.lowest_free_memory().unwrap_or(u64::MAX));
    let peak = free - lowest;
    let per_voxel = peak as f64 / sizes.voxels as f64;
    let build = plan_build_bytes(&sizes, false, Precision::Single);
    let sweep = sweep_bytes(&sizes, flows.depth() as u64, Precision::Single) + output_bytes(&sizes);
    eprintln!(
        "set 10 trees at 200 um: {} voxels, {} cells, {} well links, D {}: the driver gave up \
         {peak} bytes at the peak ({per_voxel:.1} per voxel), the tracked buffers {} at theirs \
         ({:.1} per voxel); estimated: the build {build} ({:.1} per voxel), the sweep and its \
         output {sweep} ({:.1} per voxel)",
        sizes.voxels,
        sizes.cells,
        sizes.well_links,
        flows.depth(),
        dev.peak_bytes(),
        dev.peak_bytes() as f64 / sizes.voxels as f64,
        build as f64 / sizes.voxels as f64,
        sweep as f64 / sizes.voxels as f64,
    );
    assert!(
        per_voxel <= SWEEP_BUDGET_PER_VOXEL as f64,
        "{per_voxel} bytes per voxel"
    );
    assert!(
        dev.peak_bytes() <= build.max(sweep),
        "the tracked peak {} above the estimates {build} and {sweep}",
        dev.peak_bytes()
    );
    // The run's early check, before the depth is known, holds what the transport's own check
    // asks with the build's counts and depth.
    let depth = flows.depth() as u64;
    assert!(
        depth <= early_depth(&sizes),
        "the depth {depth} above the early one"
    );
    let early = sweep_bytes(&sizes, early_depth(&sizes), Precision::Single) + output_bytes(&sizes);
    let late = flows_bytes(&sizes, &counts, Precision::Single)
        + output_bytes(&sizes)
        + transport_bytes(&sizes, &counts, depth, Precision::Single);
    assert!(
        early >= late,
        "the early check's {early} below the transport's {late}"
    );
    drop((transport, flows));
    assert_eq!(
        dev.live_bytes(),
        before,
        "the flows and the transport freed all"
    );
}
