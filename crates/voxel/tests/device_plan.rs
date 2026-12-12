//! The transport's plan built on a CUDA device ([`DeviceFlows`]) against the host's
//! ([`TransportPlan`] and its order), on set 10: every flow, each cell's depth and every
//! wavefront the host's bits (in single the host's flows rounded once, and with balls whose
//! rows hold more than 32 links, more than a warp's), a flow against the
//! pressures refused as a cycle naming its voxels, a run on the device's plan and one of a field
//! not advected the CPU's bits, the compact table of the well links each voxel's wells in their
//! order, the well links read from it and walked from the balls' bins with the same bits, and
//! the build walking the bins within 64 bytes per voxel in single at its estimate, its buffers'
//! bytes those counted either way.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `VOXSTRATA_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use contracts::{
    FieldSpec, PERFUSION_RTOL, Precision, VoxelOptions, VoxelSweepOrder, VoxelWellLinks,
};
use voxel::cuda::memory::{
    BYTES_PER_VOXEL_MAX, FlowCounts, compact_link_bytes, flows_buffers, output_buffers,
    plan_build_bytes,
};
use voxel::fractions::SAMPLES;
use voxel::perfusion::{self, DevicePerfusion, PerfusionSolution};
use voxel::testing::{
    BoundaryKey, cuda_or_skip, device_boundary_order, keep_sweep_ball_chunks, plan_boundary_order,
    sweep_ball_chunks, sweep_rates,
};
use voxel::transport::{DeviceFlows, PlanSizes, SweepOrder, Transport, TransportPlan, Upwind};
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
        let flow = perfusion::solve(&problem, &cpu, Precision::Double, PERFUSION_RTOL).unwrap();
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
        DeviceFlows::build(problem, perfusion, dev, VoxelWellLinks::Table)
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

/// The order of `plan` the device's `flows` take: the trees apart where the plan takes them
/// apart, the device alike ([`DeviceFlows::apart`]), else the one chain.
fn order_of<'a>(plan: &'a TransportPlan, flows: &DeviceFlows, name: &str) -> &'a SweepOrder {
    let apart = plan.trees_apart();
    assert_eq!(
        flows.apart(),
        apart.map(|a| [a.tissue_fronts().start, a.draining_fronts().start]),
        "{name}: the trees apart on the device where on the host"
    );
    match apart {
        Some(apart) => apart.order(),
        None => plan.order(),
    }
}

#[test]
fn the_device_flows_equal_the_host_plan_bit_for_bit() {
    // Set 10 in its trees and its beads mode at 1000 and 400 um from a perfusion on the CPU
    // uploaded to the device. In double: the device's order (its cells by wavefront, so each
    // cell's depth and every wavefront's list) is the host's order's, every flow into each cell
    // (as the sweep holds it, with the cell or the boundary it comes from) and each cell's
    // continuity residual are the host plan's bits, and a transport's Courant number at the
    // default step is the plan's bits. In single: the same order, every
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
            for precision in [Precision::Double, Precision::Single] {
                let name = format!("{name} in {precision:?}");
                let host = on_threads(THREADS, || plan.upwind_flows_in(precision));
                let segment_links = on_threads(THREADS, || plan.ball_segment_links_in(precision));
                let flows = flows_in(&problem, &flow, &dev, precision).unwrap();
                let order = order_of(&plan, &flows, &name);
                let view = flows.view().unwrap();
                // The boundary faces in the order of their totals: the held links by the keys
                // the device wrote (their cells' voxels, then the directions), then the roots.
                let faces = device_boundary_order(&flows);
                assert_eq!(
                    faces,
                    plan_boundary_order(&plan),
                    "{name}: the faces' order"
                );
                let links = (faces.iter())
                    .filter(|f| matches!(f, BoundaryKey::HeldLink { .. }))
                    .count();
                assert_eq!(links > 0, mode == "beads", "{name}: {links} held links");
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
    let flows = flows_of(&problem, &flow, &dev).unwrap();
    let order = order_of(&plan, &flows, name);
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
    // steps and the sums of the balls' tasks of each step are the CPU's bits, the field's
    // implicit diffusion after each sweep included (the CPU keeps its sweep's sums before it,
    // `keep_sweep_ball_chunks`).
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
    keep_sweep_ball_chunks(&mut cpu);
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

/// The sizes of set 10000 trees at 100 um as a plan has them (1000 x 1000 x 200 voxels, about
/// 1.8e8 cells, 6.7e9 well links), with as many segments of the boxes' rows and wells listed in
/// the bins as 32 bits do not hold.
fn set_10000_sizes() -> PlanSizes {
    PlanSizes {
        voxels: 200_000_000,
        dims: [1000, 1000, 200],
        cells: 180_000_000,
        nodes: 300_000,
        faces: 540_000_000,
        edges: 300_000,
        well_links: 6_700_000_000,
        wells: voxel::WellSizes {
            wells: 130_000,
            rows: 1_000_000_000,
            segments: 5_000_000_000,
            samples: 2_000_000_000,
            bins: 25_000_000,
            binned: 5_000_000_000,
            links: 6_700_000_000,
        },
        boundary_faces: 3,
        boundaries: 3,
        source: true,
        held: 0,
        wall_faces: 0,
    }
}

#[test]
fn a_plan_of_set_10000_sizes_passes_the_checks() {
    // Every index that grows with the well links, the boxes' rows and their segments, the bins'
    // entries and the balls' tasks is 64-bit: a plan past 32 bits in each passes the checks.
    let sizes = set_10000_sizes();
    voxel::transport::check_sizes(&sizes).unwrap();
}

#[test]
fn a_slab_past_32_bits_is_still_refused_naming_the_card() {
    // The cells' slots stay 32-bit inside a card's slab: one past `u32::MAX` cells is refused,
    // naming card 0, as are the voxels and nodes past it.
    let past = u64::from(u32::MAX) + 1;
    for (sizes, what) in [
        (
            PlanSizes {
                cells: past,
                ..set_10000_sizes()
            },
            "cells",
        ),
        (
            PlanSizes {
                nodes: past - 200_000_000,
                ..set_10000_sizes()
            },
            "voxels and nodes",
        ),
    ] {
        match voxel::transport::check_sizes(&sizes) {
            Err(VoxelError::Capacity { what: named, .. }) => {
                assert!(named.contains("card 0"), "{named}");
                assert!(named.starts_with(what), "{named}");
            }
            other => panic!("{what}: {other:?}"),
        }
    }
}

#[test]
fn a_wavefront_launch_past_32_bits_of_threads_is_refused_naming_the_card() {
    // A wavefront's launch indexes its threads in 32 bits: its cells, a warp per task of its
    // nodes' balls (one per 32 rows of a box) and the next wavefront's staged cells. Boxes of
    // 2^32 rows in all (2^27 tasks, 2^32 threads with the cells) are refused naming card 0; a
    // 64th of them passes.
    let rows = |rows: u64| PlanSizes {
        wells: voxel::WellSizes {
            rows,
            ..set_10000_sizes().wells
        },
        ..set_10000_sizes()
    };
    voxel::transport::check_sizes(&rows(1 << 26)).unwrap();
    match voxel::transport::check_sizes(&rows(1 << 32)) {
        Err(VoxelError::Capacity {
            what, count, limit, ..
        }) => {
            assert!(
                what.starts_with("threads of a wavefront's launch"),
                "{what}"
            );
            assert!(what.contains("card 0"), "{what}");
            assert!(
                count > limit && limit == u64::from(u32::MAX) - 31,
                "{count} {limit}"
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_wavefront_launch_is_bounded_by_its_last_whole_block_of_threads() {
    // The launch runs whole blocks of 32 threads (`WAVEFRONT_THREADS`), each thread's index
    // `blockIdx.x * 32 + threadIdx.x` in 32 bits: the plan's threads may reach `u32::MAX - 31`,
    // whose last block ends at 2^32 - 1, and not one more, whose block would reach past 2^32.
    // Cells below the staged cells' bound stage as many as they are (`stage_stride`); the boxes'
    // rows a multiple of 32 give one task per 32 rows besides the wells' own.
    const WAVEFRONT_THREADS: u64 = 32;
    let most = u64::from(u32::MAX) - WAVEFRONT_THREADS + 1;
    let wells = set_10000_sizes().wells.wells;
    let plan = |cells: u64, threads: u64| {
        // Threads: the cells to a warp, 32 per task, the staged cells.
        let rows = threads - cells.next_multiple_of(32) - cells - 32 * wells;
        assert_eq!(rows % 32, 0);
        PlanSizes {
            cells,
            wells: voxel::WellSizes {
                rows,
                ..set_10000_sizes().wells
            },
            ..set_10000_sizes()
        }
    };
    voxel::transport::check_sizes(&plan(32, most)).unwrap();
    match voxel::transport::check_sizes(&plan(33, most + 1)) {
        Err(VoxelError::Capacity {
            what, count, limit, ..
        }) => {
            assert!(what.contains("in whole blocks"), "{what}");
            assert_eq!((count, limit), (most + 1, most));
        }
        other => panic!("one thread past the last whole block: {other:?}"),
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
fn a_well_link_against_the_pressures_is_refused_as_the_cpu_refuses_it() {
    // Set 10 trees at 1000 um with the trees apart: the links of one feeding ball made to run
    // against the pressures (its conductance negated, its node's pressure 1 Pa below its lowest
    // voxel's: the flows still run out of the node into the tissue) and those of one draining
    // ball (its conductance negated, its node's pressure 1 Pa above its highest voxel's: the
    // flows still run from the tissue into the node). Neither drains against the phases, so the
    // device orders the trees apart; its build refuses each in both precisions as a cycle, the
    // cells and the pressures the CPU's order names.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (problem, flow, field, options) = perfused("trees", 1000.0);
    // The lowest and the highest pressure of the voxels of each well's links.
    let range = |w: usize| {
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        problem.wells.for_each_link(w, &problem.fractions, |v, _| {
            low = low.min(flow.tissue_pa[v]);
            high = high.max(flow.tissue_pa[v]);
        });
        (low, high)
    };
    let node_pa = |w: usize| flow.node_pa[problem.wells.wells()[w].node as usize];
    let wells = 0..problem.wells.len();
    let feeding = (wells.clone())
        .find(|&w| node_pa(w) > range(w).1)
        .expect("a feeding ball");
    let draining = (wells.clone())
        .find(|&w| node_pa(w) < range(w).0)
        .expect("a draining ball");
    for (what, w, pa) in [
        ("feeding", feeding, range(feeding).0 - 1.0),
        ("draining", draining, range(draining).1 + 1.0),
    ] {
        let mut problem = problem.clone();
        let mut flow = flow.clone();
        voxel::testing::negate_well_conductance(&mut problem, w);
        flow.node_pa[problem.wells.wells()[w].node as usize] = pa;
        let cpu = on_threads(THREADS, || {
            TransportPlan::new(&problem, &flow, &field, &options)
        })
        .unwrap_err();
        assert!(matches!(cpu, VoxelError::Cycle { .. }), "{what}: {cpu:?}");
        for precision in [Precision::Double, Precision::Single] {
            let device = flows_in(&problem, &flow, &dev, precision).unwrap_err();
            assert_eq!(
                format!("{device:?}"),
                format!("{cpu:?}"),
                "{what} in {precision:?}"
            );
        }
    }
}

/// Set 10 trees at 400 um in `precision` on the device with the trees apart, its step graph
/// recorded without the tissue's sums of the links' in-flows ([`voxel::testing::
/// forget_the_link_sums`]): the first step fails (its tissue cells trap) instead of sweeping on
/// without their links.
fn a_tissue_cell_without_its_link_sums_fails_the_step(precision: Precision) {
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let (problem, flow, field, options) = perfused("trees", 400.0);
    let _forget = voxel::testing::forget_the_link_sums();
    let mut gpu = on_threads(THREADS, || {
        on_cuda(
            &problem, &flow, &field, &options, DEFAULT_DT, &dev, precision,
        )
    });
    assert_eq!(gpu.sweep_order(), VoxelSweepOrder::TreesApart);
    let stepped = gpu.advance(DEFAULT_DT).and_then(|()| gpu.state().map(drop));
    let error = stepped.expect_err("a step without the links' sums");
    // A trap ends the launch (the driver's CUDA_ERROR_LAUNCH_FAILED).
    assert!(
        error.to_string().contains("CUDA_ERROR_LAUNCH_FAILED"),
        "{precision:?}: {error}"
    );
}

#[test]
fn a_tissue_cell_without_its_link_sums_fails_the_step_in_single() {
    a_tissue_cell_without_its_link_sums_fails_the_step(Precision::Single);
}

#[test]
fn a_tissue_cell_without_its_link_sums_fails_the_step_in_double() {
    a_tissue_cell_without_its_link_sums_fails_the_step(Precision::Double);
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
fn a_2d_lobule_on_the_device_plan_steps_as_the_cpu_bit_for_bit() {
    // The 2D lobule at 5 um with the SPT study's S (700 um^2/s, 5 mM at the portal walls), 60 s
    // at its step of 10 s in double: the device's held links read the wall faces (the
    // diffusion from a cell's centre to a wall, none into a central vein, an outflow), so their
    // order, every flow into each cell, and the run's concentrations, amounts and boundaries'
    // totals are the CPU's bits.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dt = 10.0;
    let (problem, flow, field, options) = on_threads(THREADS, || {
        let (_, _, problem, study) = common::lobule::spt_lobule(5.0);
        let cpu = Device::Cpu { threads: THREADS };
        let flow = perfusion::solve(&problem, &cpu, Precision::Double, PERFUSION_RTOL).unwrap();
        let field = study.fields[0].clone();
        (problem, flow, field, VoxelOptions::default())
    });
    assert!(!problem.wall_faces.is_empty());
    let plan = on_threads(THREADS, || {
        TransportPlan::new(&problem, &flow, &field, &options)
            .unwrap()
            .with_step(dt)
            .unwrap()
    });
    let flows = flows_of(&problem, &flow, &dev).unwrap();
    assert_eq!(
        device_boundary_order(&flows),
        plan_boundary_order(&plan),
        "the held links' order"
    );
    let view = flows.view().unwrap();
    let host = on_threads(THREADS, || plan.upwind_flows_in(Precision::Double));
    for (c, (device, host)) in view.in_flows.iter().zip(&host).enumerate() {
        assert_eq!(
            rounded(device, |q| q),
            rounded(host, |q| q),
            "the flows into cell {c}"
        );
    }
    drop(flows);
    let mut cpu = Transport::new(plan, THREADS).unwrap();
    let mut gpu = on_threads(THREADS, || {
        on_cuda(
            &problem,
            &flow,
            &field,
            &options,
            dt,
            &dev,
            Precision::Double,
        )
    });
    assert_eq!(gpu.depth(), cpu.depth(), "the depth");
    for t in [10.0, 20.0, 60.0] {
        cpu.advance(t).unwrap();
        gpu.advance(t).unwrap();
        let (g, c) = (gpu.state().unwrap(), cpu.state().unwrap());
        let differing = (0..c.len()).filter(|&i| g[i].to_bits() != c[i].to_bits());
        assert_eq!(differing.count(), 0, "at {t} s: the concentrations");
        assert_eq!(sums(&gpu), sums(&cpu), "at {t} s: the sums");
    }
    let totals = cpu.boundary().unwrap();
    assert!(totals.inflow[0] > 0.0, "S enters at the portal walls");
}

#[test]
fn a_2d_lobule_in_single_on_the_device_balances_exactly_each_step() {
    // The 2D lobule at 5 um with the SPT study's S in single precision on the device, 60 s at
    // its step of 10 s: its balance in fixed point (the amounts, the held links' and the
    // continuity's) closes to 0 exactly at the start and after every step, the wall faces'
    // diffusion booked as every held link's.
    let Some(dev) = cuda_or_skip() else { return };
    let _shared = voxel::testing::device_shared();
    let dt = 10.0;
    let (problem, flow, field) = on_threads(THREADS, || {
        let (_, _, problem, study) = common::lobule::spt_lobule(5.0);
        let cpu = Device::Cpu { threads: THREADS };
        let flow = perfusion::solve(&problem, &cpu, Precision::Double, PERFUSION_RTOL).unwrap();
        (problem, flow, study.fields[0].clone())
    });
    let options = VoxelOptions::default();
    let mut gpu = on_threads(THREADS, || {
        on_cuda(
            &problem,
            &flow,
            &field,
            &options,
            dt,
            &dev,
            Precision::Single,
        )
    });
    assert_eq!(gpu.fixed_balance().unwrap(), Some(0), "at 0 s");
    for k in 1..=6 {
        let t = f64::from(k) * dt;
        gpu.advance(t).unwrap();
        assert_eq!(gpu.fixed_balance().unwrap(), Some(0), "after step {k}");
    }
    let totals = gpu.boundary().unwrap();
    assert!(totals.inflow[0] > 0.0, "S enters at the portal walls");
}

#[test]
fn a_still_field_on_the_device_equals_the_cpu_bit_for_bit() {
    // Set 10 beads at 1000 um with the bolus in double, its field not advected (diffusion alone,
    // the flows unread, every cell stepped in one launch), 60 s at the default step: the
    // concentrations, the amounts and the boundaries' totals are the CPU's bits, as are the
    // depth (one wavefront) and the Courant number (0).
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
    // pressures and conductances on the device, freed by the build) the estimate the build checks
    // against the free memory counts the engine's buffers at its peak, at most 2 % above, and the
    // flows hold the bytes of the buffers counted with the build's counts, each way to the well
    // links; walking the bins, the way BYTES_PER_VOXEL_MAX bounds, the buffers take at most
    // BYTES_PER_VOXEL_MAX bytes per voxel at the build's peak.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (spec, perfusion_spec, _, raw) = set_10("trees", 200.0);
    let problem = on_threads(THREADS, || {
        PerfusionProblem::assemble(&spec, &perfusion_spec, &raw).unwrap()
    });
    for (sourced, links) in [false, true]
        .into_iter()
        .flat_map(|q| [(q, VoxelWellLinks::Bins), (q, VoxelWellLinks::Table)])
    {
        let perfusion = on_threads(THREADS, || perfused_on_device(&problem, &dev, sourced));
        let sizes = PlanSizes {
            source: sourced,
            ..PlanSizes::of(&problem)
        };
        let voxels = sizes.voxels as f64;
        // The solve's own peak is the perfusion's: the build's starts here, with the perfusion's
        // buffers held, four of 8 bytes per voxel, which the build takes and frees.
        let before = dev.live_bytes() - 32 * sizes.voxels;
        dev.reset_peak_bytes();
        let flows = on_threads(THREADS, || {
            DeviceFlows::build(&problem, perfusion, &dev, links)
        })
        .unwrap();
        let peak = dev.peak_bytes() - before;
        assert_eq!(flows.well_links(), Some(links), "the way asked");
        let counts = flows.counts();
        let held = dev.live_bytes() - before;
        let exact: u64 = (flows_buffers(&sizes, &counts, Precision::Single).iter())
            .chain(&output_buffers(&sizes))
            .sum();
        assert_eq!(
            held, exact,
            "source {sourced}, {links:?}: the bytes held and those of the buffers counted"
        );
        let room = FlowCounts::room_with(&sizes, links == VoxelWellLinks::Table);
        let estimate = plan_build_bytes(&sizes, &room, Precision::Single);
        eprintln!(
            "set 10 trees at 200 um, source {sourced}, {links:?}: {} voxels, {} cells, {} well \
             links: the build's buffers {peak} bytes at the peak ({:.2} per voxel), the estimate \
             {estimate} ({:.2} per voxel, {:.4} of the peak); the flows hold {held} ({:.2} per \
             voxel), built in {:.3} s",
            sizes.voxels,
            sizes.cells,
            sizes.well_links,
            peak as f64 / voxels,
            estimate as f64 / voxels,
            estimate as f64 / peak as f64,
            held as f64 / voxels,
            flows.build_time(),
        );
        if links == VoxelWellLinks::Bins {
            assert!(
                peak as f64 / voxels <= BYTES_PER_VOXEL_MAX as f64,
                "source {sourced}: {:.2} bytes per voxel at the build's peak",
                peak as f64 / voxels
            );
        }
        assert!(
            estimate >= peak && estimate as f64 <= 1.02 * peak as f64,
            "source {sourced}, {links:?}: the estimate {estimate} against the peak {peak}"
        );
        drop(flows);
        assert_eq!(dev.live_bytes(), before, "the flows freed all");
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
    // The well links are read from their compact table where the run takes it and it holds them
    // (fewer than 2^24 wells, a link's 24 bits) and else walked from the balls' bins, not refused:
    // set 10 trees at 1000 um, and its sizes with 2^24 wells.
    let (problem, ..) = perfused("trees", 1000.0);
    let sizes = PlanSizes::of(&problem);
    assert!(FlowCounts::room_with(&sizes, true).table_links);
    assert!(FlowCounts::room(&sizes).table_links);
    assert!(
        !FlowCounts::room_with(&sizes, false).table_links,
        "the bins taken"
    );
    let many = PlanSizes {
        wells: voxel::WellSizes {
            wells: 1 << 24,
            ..sizes.wells
        },
        ..sizes
    };
    assert!(!FlowCounts::room_with(&many, true).table_links);
    let less = PlanSizes {
        wells: voxel::WellSizes {
            wells: (1 << 24) - 1,
            ..sizes.wells
        },
        ..sizes
    };
    assert!(FlowCounts::room_with(&less, true).table_links);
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
fn the_table_and_the_bins_step_alike_bit_for_bit() {
    // Set 10 trees at 400 um, its balls' rows split at the grid's multiples of 16: the flows
    // whose sweep reads the well links from their compact table and those that walk the balls'
    // bins for them are the same bit for bit, in double and in single. The views (every flow
    // into each cell, each residual, the links into the nodes per segment and out of the cells,
    // the order) read a table either way, the bins' flows one built for the readback alone: they
    // show the two builds' order, residuals and tables alike, not the walk of the bins, which
    // the transport's Courant number, rates, states and sums over a minute compare. Each way the
    // flows hold the bytes of the buffers counted, and the build's estimate counts its peak.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (problem, flow, field, options) = perfused("trees", 400.0);
    let sizes = PlanSizes::of(&problem);
    for precision in [Precision::Double, Precision::Single] {
        let mut runs = Vec::new();
        for links in [VoxelWellLinks::Table, VoxelWellLinks::Bins] {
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
            assert_eq!(flows.well_links(), Some(links), "{precision:?}, {links:?}");
            // The build's estimate of either way counts its peak.
            let room = FlowCounts::room_with(&sizes, links == VoxelWellLinks::Table);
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
                "{precision:?}, {links:?}: the bytes held and those of the buffers counted"
            );
            let view = flows.view().unwrap();
            let in_flows: Vec<_> = (view.in_flows.iter()).map(|f| rounded(f, |q| q)).collect();
            let mut transport =
                Transport::on_device(&flows, &problem, &field, &options, DEFAULT_DT, precision)
                    .unwrap();
            let mut run = vec![
                bits(&[transport.courant()]),
                bits(&sweep_rates(&transport).unwrap()),
            ];
            for t in [5.0, 20.0, 60.0] {
                transport.advance(t).unwrap();
                run.push(bits(&transport.state().unwrap()));
                run.push(sums(&transport));
            }
            if precision == Precision::Single {
                let balance = transport.fixed_balance().unwrap();
                assert_eq!(balance, Some(0), "{links:?}: the balance");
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
        let [table, bins] = <[_; 2]>::try_from(runs).ok().unwrap();
        assert!(table.0 == bins.0, "{precision:?}: the cells by wavefront");
        assert!(table.1 == bins.1, "{precision:?}: the wavefronts");
        assert!(table.2 == bins.2, "{precision:?}: the flows into the cells");
        assert!(table.3 == bins.3, "{precision:?}: the residuals");
        assert!(table.4 == bins.4, "{precision:?}: the links per segment");
        assert!(
            table.6 == bins.6,
            "{precision:?}: the links out of the cells"
        );
        for (k, (t, b)) in table.5.iter().zip(&bins.5).enumerate() {
            let differing = t.iter().zip(b).filter(|(x, y)| x != y).count();
            assert_eq!(
                differing, 0,
                "{precision:?}: the run's values {k} (bound and Courant, rates, then states and \
                 sums at 5, 20 and 60 s)"
            );
        }
    }
}

#[test]
fn the_flows_of_held_links_hold_the_bytes_counted() {
    // Set 10 beads at 400 um, in double and in single: the flows hold the bytes of the buffers
    // counted (the held links' records among them), and the build's estimate counts its peak.
    let Some(dev) = cuda_or_skip() else { return };
    let _alone = voxel::testing::device_alone();
    let (problem, flow, _, _) = perfused("beads", 400.0);
    let sizes = PlanSizes::of(&problem);
    assert!(
        sizes.held == 3 && sizes.boundary_faces > 0,
        "the case has held links"
    );
    for precision in [Precision::Double, Precision::Single] {
        let before = dev.live_bytes();
        let perfusion = DevicePerfusion::upload(&problem, &flow, &dev)
            .unwrap()
            .with_precision(precision);
        dev.reset_peak_bytes();
        let flows = on_threads(THREADS, || {
            DeviceFlows::build(&problem, perfusion, &dev, VoxelWellLinks::Table)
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
            "{precision:?}: {} held links; the build's peak {peak} bytes, the estimate {estimate} \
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
