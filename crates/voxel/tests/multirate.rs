//! The multirate transport on the CPU: each cell steps at the level of its own stability limit
//! (a level halves the base step), each face at the finer level of its two cells.

use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use contracts::{
    Coefficient, Condition, Inflow, Perfusion, Precision, PressureBoundary, VoxelOptions,
    VoxelSpec, VoxelTerminals,
};
use vessels::{RawSegment, RawTerminal, RawTree, TreeId, VesselTrees};
use voxel::cuda::memory::{
    LINK_BUFFERS, TransportCounts, ensure_transport_fits, transport_buffers, transport_bytes,
};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::transport::levels::Levels;
use voxel::transport::{PlanSizes, Transport, TransportPlan};
use voxel::{Device, PerfusionProblem, VoxelError};

mod common;

use common::MU;
use common::transport::{
    ONE, balance, field, mm, on_one_thread, plan_at_base_step, plan_at_stable_step, set_10,
    set_10_flow, set_10_flow_at, tube,
};

/// The options with the inflow `points` (time in s, concentration in mM) at each of `tags`.
fn inflow(tags: &[&str], points: &[[f64; 2]]) -> VoxelOptions {
    VoxelOptions {
        inflow: (tags.iter())
            .map(|tag| Inflow {
                tag: (*tag).into(),
                field: "ged".into(),
                points: points.to_vec(),
            })
            .collect(),
        ..VoxelOptions::default()
    }
}

/// The lowest and the highest concentration of `transport`'s cells.
fn range(transport: &Transport) -> (f64, f64) {
    let u = transport.state().unwrap();
    let min = u.iter().copied().fold(f64::INFINITY, f64::min);
    let max = u.iter().copied().fold(0.0, f64::max);
    (min, max)
}

/// The largest difference between `a` and `b` over the highest value of `b`, and the summed
/// difference over the sum of `b`.
fn differences(a: &[f64], b: &[f64]) -> (f64, f64) {
    let highest = b.iter().copied().fold(0.0, f64::max);
    let largest = (a.iter().zip(b))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let summed: f64 = a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum();
    (largest / highest, summed / b.iter().sum::<f64>())
}

/// The trees of set 10 with a bolus of 1 mM for 20 s at the arterial and portal roots, run on
/// `threads` threads through the `times` in s: the multirate run at its base step against the
/// single-rate run at the step of its finest level, `dt / 2^max`, for every cell. Asserts at
/// each time the largest difference below `largest` of the single-rate run's highest
/// concentration and the summed difference below `summed` of its sum, and at the end the
/// balance of both runs to 1e-12.
fn multirate_against_single_rate(times: &[f64], threads: usize, bounds: (f64, f64)) {
    // The two differ by the time error of the multirate run: each cell steps at up to its own
    // Courant number (the single-rate run at a small fraction of it but for its fastest cells),
    // second order in time across the levels too. At fronts this is about 2 % of the
    // concentration at the default Courant number; where the field varies slowly far less.
    let (problem, flow, mut field) = set_10_flow("trees");
    field.initial = 0.0;
    let options = inflow(
        &["A_root", "P_root"],
        &[[0.0, 1.0], [20.0, 1.0], [21.0, 0.0]],
    );
    let multi = plan_at_base_step(&problem, &flow, &field, &options);
    let max = multi.levels().max;
    assert!(max >= 2, "set 10 trees spans {max} levels");
    let (dt, histogram) = (multi.dt(), multi.levels().histogram());
    let fine = dt * 0.5f64.powi(i32::from(max));
    let single = multi.clone().with_dt(fine).unwrap();
    assert_eq!(single.levels().max, 0);
    let device = Device::Cpu { threads };
    let mut multi = Transport::new(multi, &device, Precision::Double).unwrap();
    let mut single = Transport::new(single, &device, Precision::Double).unwrap();
    let (mut time_multi, mut time_single) = (0.0, 0.0);
    for &t in times {
        let start = Instant::now();
        multi.advance(t).unwrap();
        time_multi += start.elapsed().as_secs_f64();
        let start = Instant::now();
        single.advance(t).unwrap();
        time_single += start.elapsed().as_secs_f64();
        let (u_multi, u_single) = (multi.state().unwrap(), single.state().unwrap());
        let highest = u_single.iter().copied().fold(0.0, f64::max);
        let (largest, summed) = differences(&u_multi, &u_single);
        eprintln!(
            "set 10 trees at {t} s: highest {highest:.4} mM, largest difference {largest:.3e} of \
             it, summed {summed:.3e} of the sum"
        );
        assert!(
            largest < bounds.0,
            "at {t} s: largest difference {largest:e}"
        );
        assert!(summed < bounds.1, "at {t} s: summed difference {summed:e}");
    }
    let (balance_multi, balance_single) = (balance(&multi, 0.0), balance(&single, 0.0));
    eprintln!(
        "set 10 trees on {threads} threads: multirate {} steps of {dt:.4e} s over the levels \
         {histogram:?} in {time_multi:.2} s, single rate {} steps of {fine:.4e} s in \
         {time_single:.2} s; balances {balance_multi:.2e} and {balance_single:.2e}",
        multi.steps(),
        single.steps()
    );
    assert!(
        balance_multi.abs() <= 1e-12,
        "multirate balance {balance_multi:e}"
    );
    assert!(
        balance_single.abs() <= 1e-12,
        "single-rate balance {balance_single:e}"
    );
}

#[test]
fn multirate_equals_single_rate_at_the_finest_step() {
    // The bolus front in the trees and the first tissue, measured: largest 8.9e-3, summed
    // 6.3e-4. With the coarser cells held at their value through their interval the largest
    // difference was 9.9e-2 and the summed 6.2e-3; with the faces between levels first order (no
    // MUSCL there) the summed one 1.3e-1; with each face updated alone at the start of its
    // interval the field overshot the inflow.
    multirate_against_single_rate(&[0.5], 4, (2e-2, 2e-3));
}

#[test]
#[ignore = "tens of minutes of single-rate steps, for the report"]
fn multirate_equals_single_rate_at_the_finest_step_over_60_s() {
    // Measured: largest 2.2e-2 at 1 s, 1.4e-2 at 5 s (fronts), 2.5e-3 at 20 s, 1.0e-2 at 30 s
    // (the washout front), 2.4e-4 at 60 s; summed at most 2.3e-3.
    multirate_against_single_rate(&[1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 60.0], 8, (5e-2, 5e-3));
}

/// The trees of set 10 with the bolus of [`multirate_against_single_rate`]: the single-rate
/// run at its stable step (Courant number 0.45) and a multirate run at its base step for each
/// Courant number of `cfls`, on `threads` threads through the `times` in s; the largest and the
/// summed differences of each multirate run against the single-rate one at each time, by time
/// then Courant number.
fn multirate_convergence(cfls: &[f64], times: &[f64], threads: usize) -> Vec<Vec<(f64, f64)>> {
    let (problem, flow, mut field) = set_10_flow("trees");
    field.initial = 0.0;
    let bolus = |cfl: f64| VoxelOptions {
        cfl,
        ..inflow(
            &["A_root", "P_root"],
            &[[0.0, 1.0], [20.0, 1.0], [21.0, 0.0]],
        )
    };
    let device = Device::Cpu { threads };
    let reference = plan_at_stable_step(&problem, &flow, &field, &bolus(0.45));
    let mut single = Transport::new(reference, &device, Precision::Double).unwrap();
    let mut multi: Vec<Transport> = (cfls.iter())
        .map(|&cfl| {
            let plan = plan_at_base_step(&problem, &flow, &field, &bolus(cfl));
            eprintln!(
                "cfl {cfl}: base step {:.4e} s, levels {:?}",
                plan.dt(),
                plan.levels().histogram()
            );
            Transport::new(plan, &device, Precision::Double).unwrap()
        })
        .collect();
    let mut table = Vec::new();
    for &t in times {
        single.advance(t).unwrap();
        let reference = single.state().unwrap();
        let row: Vec<(f64, f64)> = (multi.iter_mut())
            .map(|m| {
                m.advance(t).unwrap();
                differences(&m.state().unwrap(), &reference)
            })
            .collect();
        for (cfl, (largest, summed)) in cfls.iter().zip(&row) {
            eprintln!("{t} s, cfl {cfl}: largest {largest:.3e}, summed {summed:.3e}");
        }
        table.push(row);
    }
    table
}

/// The observed orders `log2(e(cfl) / e(cfl / 2))` of the errors of a row of
/// [`multirate_convergence`] whose Courant numbers halve.
fn orders(row: &[(f64, f64)]) -> Vec<(f64, f64)> {
    (row.windows(2))
        .map(|w| ((w[0].0 / w[1].0).log2(), (w[0].1 / w[1].1).log2()))
        .collect()
}

#[test]
fn multirate_converges_at_second_order_in_time() {
    // The coupling of the levels is second order in time: halving the Courant number divides the
    // difference to the single-rate run by about 4. Measured at 1 s: orders 2.32 (largest) and
    // 2.16 (summed); 1.0 with the coarser cells held at their value through their interval.
    let table = multirate_convergence(&[0.45, 0.225], &[1.0], 4);
    let [(largest, summed)] = orders(&table[0])[..] else {
        unreachable!()
    };
    eprintln!("1 s: orders {largest:.3} (largest), {summed:.3} (summed)");
    assert!(
        largest >= 1.8 && summed >= 1.8,
        "orders {largest}, {summed}"
    );
}

#[test]
#[ignore = "tens of minutes of single-rate steps, for the report"]
fn multirate_converges_toward_single_rate_as_the_courant_number_falls() {
    let times = [1.0, 2.0, 5.0, 30.0];
    let table = multirate_convergence(&[0.45, 0.225, 0.1125], &times, 8);
    for (t, row) in times.iter().zip(&table) {
        eprintln!("{t} s: orders (largest, summed) {:?}", orders(row));
    }
}

/// The pairs of cells of `plan` that share a face, from `problem` alone: neighbouring tissue
/// voxels that are both cells, the edges of the graph and each well's node with its voxels.
fn neighbours(problem: &PerfusionProblem, plan: &TransportPlan) -> Vec<(usize, usize)> {
    let grid = &problem.grid;
    let node = |n: u32| plan.tissue_cells() + n as usize;
    let mut pairs = Vec::new();
    for v in 0..grid.len() {
        let ijk = grid.ijk(v);
        for d in 0..3 {
            if ijk[d] + 1 == grid.dims[d] {
                continue;
            }
            let mut next = ijk;
            next[d] += 1;
            let w = grid.index(next);
            if let (Some(a), Some(b)) = (plan.cell_of_voxel(v), plan.cell_of_voxel(w)) {
                pairs.push((a, b));
            }
        }
    }
    for edge in &problem.graph.edges {
        pairs.push((node(edge.a), node(edge.b)));
    }
    for well in &problem.wells {
        for &voxel in &well.voxels {
            pairs.push((node(well.node), plan.cell_of_voxel(voxel as usize).unwrap()));
        }
    }
    pairs
}

#[test]
fn levels_of_neighbours_differ_by_at_most_one() {
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow(mode);
        let plan = plan_at_base_step(&problem, &flow, &field, &VoxelOptions::default());
        let levels = plan.levels();
        let pairs = neighbours(&problem, &plan);
        for &(a, b) in &pairs {
            let (la, lb) = (levels.cell[a], levels.cell[b]);
            assert!(
                la.abs_diff(lb) <= 1,
                "{mode}: cells {a} and {b} at the levels {la} and {lb}"
            );
        }
        let histogram = levels.histogram();
        assert_eq!(histogram.len(), usize::from(levels.max) + 1);
        assert_eq!(histogram.iter().sum::<u64>(), plan.cells() as u64);
        let tissue = plan.tissue_cells();
        let calm = (levels.cell[..tissue].iter()).filter(|&&l| l == 0).count();
        eprintln!(
            "set 10 {mode}: base step {:.4e} s, stable step {:.4e} s, {} neighbour pairs, levels \
             {histogram:?}, {calm} of {tissue} tissue cells at level 0",
            plan.dt(),
            plan.stable_dt(),
            pairs.len()
        );
        // The fastest cell needs the finest level: its step is stable, the one above is not.
        let finest = plan.dt() * 0.5f64.powi(i32::from(levels.max));
        assert!(finest <= plan.stable_dt(), "{mode}: finest step {finest}");
        if levels.max > 0 {
            assert!(
                2.0 * finest > plan.stable_dt(),
                "{mode}: finest step {finest}"
            );
        }
        assert!(calm > 0, "{mode}: no tissue cell at level 0");
    }
}

#[test]
fn a_cell_beyond_the_cap_is_an_error_naming_the_count() {
    // A tube of 40 pieces at 32 times its stable step needs 5 levels; the cap is 2.
    let problem = tube(30.0, 1000.0);
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let field = field(0.0, true, &["A_root"], 1.0);
    let capped = VoxelOptions {
        levels_max: 2,
        ..VoxelOptions::default()
    };
    let probe = plan_at_stable_step(&problem, &flow, &field, &capped);
    let dt = 32.0 * probe.stable_dt();
    let free = Levels::new(&probe, dt, capped.cfl, 24).unwrap();
    assert_eq!(free.max, 5);
    let beyond: u64 = free.histogram()[3..].iter().sum();
    assert!(beyond > 0);
    for error in [
        TransportPlan::new(&problem, &flow, &field, &capped)
            .and_then(|plan| plan.with_dt(dt))
            .unwrap_err(),
        probe.clone().with_dt(dt).unwrap_err(),
        Levels::new(&probe, dt, capped.cfl, 2).unwrap_err(),
    ] {
        let VoxelError::Levels {
            cells,
            needed,
            cap,
            limit,
            dt_max,
        } = error
        else {
            panic!("not a levels error: {error}");
        };
        assert_eq!((cells as u64, needed, cap), (beyond, 5, 2));
        assert_eq!(limit, "voxel.levels_max");
        // The advice works: the longest base step within the cap is 4 stable steps.
        assert_eq!(dt_max, 4.0 * probe.stable_dt());
        let message = error.to_string();
        assert!(message.contains(&format!("{beyond} cells")), "{message}");
        assert!(message.contains("a base step of at most"), "{message}");
    }
    // Within the cap the plan builds, at the longest step it names too.
    assert_eq!(
        probe.clone().with_dt(4.0 * dt / 32.0).unwrap().levels().max,
        2
    );
    let longest = probe.longest_dt(2);
    assert_eq!(probe.with_dt(longest).unwrap().levels().max, 2);
}

#[test]
fn multirate_stays_positive_and_conservative() {
    // A pulse of 1 mM over 2 base steps that drops to 0 within a hundredth of a base step,
    // through the trees, wells and tissue of set 10 and through its tissue between the beads, at
    // the default Courant number and at its bound 0.5.
    for (mode, tags) in [
        ("trees", ["A_root", "P_root"]),
        ("beads", ["A_terminal", "P_terminal"]),
    ] {
        let (problem, flow, mut field) = set_10_flow(mode);
        field.initial = 0.0;
        for cfl in [0.45, 0.5] {
            let at_cfl = VoxelOptions {
                cfl,
                ..VoxelOptions::default()
            };
            let dt = plan_at_base_step(&problem, &flow, &field, &at_cfl).dt();
            let options = VoxelOptions {
                cfl,
                ..inflow(&tags, &[[0.0, 1.0], [2.0 * dt, 1.0], [2.01 * dt, 0.0]])
            };
            let plan = (TransportPlan::new(&problem, &flow, &field, &options))
                .and_then(|plan| plan.with_dt(dt))
                .unwrap();
            let max = plan.levels().max;
            assert!(max >= 2, "{mode}, cfl {cfl}: {max} levels");
            let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
            let (mut lowest, mut highest) = (f64::INFINITY, 0.0f64);
            for step in 0..40 {
                transport.advance(transport.time() + dt).unwrap();
                let (min, max) = range(&transport);
                assert!(
                    min >= 0.0,
                    "{mode}, cfl {cfl}: a concentration of {min:e} after base step {step}"
                );
                (lowest, highest) = (lowest.min(min), highest.max(max));
            }
            let residual = balance(&transport, 0.0);
            eprintln!(
                "set 10 {mode}, cfl {cfl}: 40 base steps of {dt:.4e} s over {} levels, lowest \
                 {lowest:e}, highest {highest:.4} mM, balance {residual:.3e}",
                max + 1
            );
            assert!(highest > 0.0, "{mode}: the pulse entered nowhere");
            assert!(highest <= 1.0 + 1e-12, "{mode}: {highest} above the inflow");
            assert!(
                residual.abs() <= 1e-12,
                "{mode}, cfl {cfl}: balance {residual:e}"
            );
        }
    }
}

#[test]
fn a_rough_field_stays_within_its_range_over_the_levels() {
    // Every cell of set 10 trees at an independent value in [0, 1] (a fixed hash of its index)
    // and no inflow: every cell's neighbours differ, so the reads of coarser cells within their
    // intervals and the registers act everywhere at once. 20 base steps over at least 3 levels
    // keep every concentration within [0, 1], as the single-rate step's maximum principle would.
    let (problem, flow, mut field) = set_10_flow("trees");
    field.initial = 0.0;
    let plan = plan_at_base_step(&problem, &flow, &field, &VoxelOptions::default());
    let (dt, max) = (plan.dt(), plan.levels().max);
    assert!(max >= 2, "{max} levels");
    let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
    let rough: Vec<f64> = (0..transport.state().unwrap().len() as u64)
        .map(|c| {
            // splitmix64 of the cell's index, its top 53 bits as a fraction in [0, 1).
            let mut z = c.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) as f64 / 2f64.powi(64)
        })
        .collect();
    transport.set_state(&rough).unwrap();
    let (mut lowest, mut highest) = range(&transport);
    assert!(
        lowest < 1e-4 && highest > 1.0 - 1e-4,
        "{lowest} to {highest}"
    );
    for step in 0..20 {
        transport.advance(transport.time() + dt).unwrap();
        let (min, max) = range(&transport);
        assert!(
            (0.0..=1.0).contains(&min) && (0.0..=1.0).contains(&max),
            "{min:e} to {max} after base step {step}"
        );
        (lowest, highest) = (lowest.min(min), highest.max(max));
    }
    eprintln!(
        "set 10 trees, a rough field over {} levels: 20 base steps of {dt:.4e} s within \
         [{lowest:e}, {highest}]",
        max + 1
    );
}

#[test]
fn a_constant_field_stays_constant_over_the_levels() {
    // A cell's faces of its own level and of the level above, its register and its compensation
    // cancel for a constant field, whatever the levels: set 10 at 0.3 mM, the inflow at 0.3 mM,
    // 10 base steps.
    for mode in ["trees", "beads"] {
        let (problem, flow, mut field) = set_10_flow(mode);
        field.initial = 0.3;
        for b in &mut field.boundaries {
            b.condition = Condition::Dirichlet { value: 0.3 };
        }
        let plan = plan_at_base_step(&problem, &flow, &field, &VoxelOptions::default());
        let (dt, max) = (plan.dt(), plan.levels().max);
        assert!(max >= 2, "{mode}: {max} levels");
        let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
        transport.advance(10.0 * dt).unwrap();
        let deviation = (transport.state().unwrap().iter())
            .map(|u| (u - 0.3).abs())
            .fold(0.0, f64::max);
        eprintln!(
            "set 10 {mode}: 10 base steps of {dt:.4e} s over {} levels, largest deviation \
             {deviation:.3e} mM",
            max + 1
        );
        assert!(deviation < 1e-9, "{mode}: deviation {deviation:e}");
    }
}

/// A segment between two points given in um, of the radius `r_um`.
fn segment(a_um: [f64; 3], b_um: [f64; 3], r_um: f64) -> RawSegment {
    RawSegment {
        a: mm(a_um),
        b: mm(b_um),
        volume_l: 0.0,
        radius_mm: Some(r_um / 1000.0),
    }
}

/// An arterial tree whose two terminals lie one voxel apart, with balls of 300 um that share
/// most of their voxels, and a venous tree 700 um away, in a box of 2 mm of 100 um voxels; the
/// arterial root at 1000 Pa, the venous at 500 Pa.
fn overlapping_wells() -> PerfusionProblem {
    let fork = [1000.0, 1000.0, 800.0];
    let (left, right) = ([950.0, 1000.0, 1000.0], [1050.0, 1000.0, 1000.0]);
    let (v_root, v_end) = ([1000.0, 1950.0, 1000.0], [1000.0, 1700.0, 1000.0]);
    let tree = |id: TreeId, root: [f64; 3], segments: Vec<RawSegment>| RawTree {
        id,
        is_inflow: id != TreeId::V,
        root: Some(mm(root)),
        segments,
    };
    let terminal = |tree: TreeId, row: usize, at: [f64; 3]| RawTerminal {
        tree,
        row,
        at: mm(at),
        pressure_pa: None,
        flow_um3_per_s: None,
        pressure_flow_um3_per_s: None,
    };
    let raw = VesselTrees {
        trees: vec![
            tree(
                TreeId::A,
                [1000.0, 1000.0, 200.0],
                vec![
                    segment([1000.0, 1000.0, 200.0], fork, 30.0),
                    segment(fork, left, 20.0),
                    segment(fork, right, 20.0),
                ],
            ),
            tree(TreeId::V, v_root, vec![segment(v_root, v_end, 30.0)]),
        ],
        terminals: vec![
            terminal(TreeId::A, 0, left),
            terminal(TreeId::A, 1, right),
            terminal(TreeId::V, 0, v_end),
        ],
        node_pressures_pa: HashMap::new(),
    };
    let spec = VoxelSpec {
        path: Default::default(),
        bounds_um: [[0.0; 3], [2000.0; 3]],
        voxel_um: 100.0,
        terminals: VoxelTerminals::Trees,
        bead_um: None,
        terminal_ball_um: Some(300.0),
        carve_lumen: true,
    };
    let perfusion = Perfusion {
        viscosity: MU,
        k_along: None,
        k_across: Coefficient::Constant(107.4),
        direction: None,
        terminal_conductance_um3_per_s_pa: Default::default(),
        boundaries: [("A_root", 1000.0), ("V_root", 500.0)]
            .map(|(tag, pressure)| PressureBoundary {
                tag: tag.into(),
                pressure,
            })
            .into(),
    };
    on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap()
}

#[test]
fn overlapping_wells_conserve_mass() {
    // Both arterial terminals feed the voxels their balls share (a voxel's inflow is the sum of
    // its two well links); the field enters at the arterial root and leaves at the venous one.
    let problem = overlapping_wells();
    assert_eq!(problem.wells.len(), 3);
    let shared: BTreeSet<u32> = (problem.wells[0].voxels.iter())
        .filter(|v| problem.wells[1].voxels.contains(v))
        .copied()
        .collect();
    assert!(
        shared.len() > problem.wells[0].voxels.len() / 2,
        "{} shared voxels of {}",
        shared.len(),
        problem.wells[0].voxels.len()
    );
    let flow: PerfusionSolution =
        perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let into_shared = |w: usize| -> f64 {
        (problem.wells[w].voxels.iter().zip(&flow.well_flow[w]))
            .filter(|(v, _)| shared.contains(v))
            .map(|(_, q)| q)
            .sum()
    };
    let (left, right) = (into_shared(0), into_shared(1));
    assert!(
        left > 0.0 && right > 0.0,
        "into the shared voxels {left}, {right}"
    );
    assert!(flow.terminal_flow[2] < 0.0, "the venous terminal drains");

    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = plan_at_base_step(&problem, &flow, &field, &VoxelOptions::default());
    let (dt, max) = (plan.dt(), plan.levels().max);
    assert!(max >= 1, "{max} levels");
    let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
    let mut lowest = f64::INFINITY;
    for _ in 0..200 {
        transport.advance(transport.time() + dt).unwrap();
        lowest = lowest.min(range(&transport).0);
    }
    let totals = transport.boundary().unwrap();
    let residual = balance(&transport, 0.0);
    eprintln!(
        "overlapping wells: flows into the {} shared voxels {left:.4e} and {right:.4e} um^3/s, \
         200 base steps of {dt:.4e} s over the levels {:?}, inflow {:.4e}, outflow {:.4e} mM \
         um^3, lowest {lowest:e}, balance {residual:.3e}",
        shared.len(),
        transport.plan().levels().histogram(),
        totals.inflow[0],
        totals.outflow[1],
    );
    assert!(lowest >= 0.0, "a concentration of {lowest:e}");
    assert!(totals.outflow[1] > 0.0, "nothing left at the venous root");
    assert!(residual.abs() <= 1e-12, "balance {residual:e}");
}

#[test]
fn multirate_is_bitwise_alike_on_one_and_four_threads() {
    let (problem, flow, mut field) = set_10_flow("trees");
    field.initial = 0.0;
    let plan = plan_at_base_step(&problem, &flow, &field, &VoxelOptions::default());
    assert!(plan.levels().max >= 2);
    let dt = plan.dt();
    let run = |threads: usize| {
        let device = Device::Cpu { threads };
        let mut transport = Transport::new(plan.clone(), &device, Precision::Double).unwrap();
        transport.advance(5.0 * dt).unwrap();
        let totals = transport.boundary().unwrap();
        let amounts = transport.amounts().unwrap();
        let mut bits: Vec<u64> = transport
            .state()
            .unwrap()
            .iter()
            .map(|u| u.to_bits())
            .collect();
        bits.extend((totals.inflow.iter().chain(&totals.outflow)).map(|x| x.to_bits()));
        bits.extend([amounts.blood, amounts.lumen, totals.continuity].map(f64::to_bits));
        bits
    };
    assert!(
        run(1) == run(4),
        "the states differ on one and four threads"
    );
}

#[test]
#[ignore = "a benchmark of minutes, for the report"]
fn multirate_speed_up_on_set_10() {
    // Set 10 in both modes, a constant inflow on one thread: the single-rate run at its largest
    // stable step against the multirate run at its base step, over 2 s at 1000 um and 0.5 s at
    // 500 um (the single-rate runs dominate).
    for (voxel_um, t_end) in [(1000.0, 2.0), (500.0, 0.5)] {
        for (mode, tags) in [
            ("trees", ["A_root", "P_root"]),
            ("beads", ["A_terminal", "P_terminal"]),
        ] {
            let (problem, flow, mut field) = set_10_flow_at(mode, voxel_um);
            field.initial = 0.0;
            let options = inflow(&tags, &[[0.0, 1.0]]);
            let single = plan_at_stable_step(&problem, &flow, &field, &options);
            let multi = plan_at_base_step(&problem, &flow, &field, &options);
            let histogram = multi.levels().histogram();
            let (cells, base, stable) = (multi.cells(), multi.dt(), single.dt());
            let time = |plan: TransportPlan| {
                let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
                let start = Instant::now();
                transport.advance(t_end).unwrap();
                (start.elapsed().as_secs_f64(), transport.steps())
            };
            let (t_single, n_single) = time(single);
            let (t_multi, n_multi) = time(multi);
            eprintln!(
                "set 10 {mode} at {voxel_um} um, {cells} cells, {t_end} s: single rate \
                 {n_single} steps of {stable:.4e} s in {t_single:.2} s; multirate {n_multi} base \
                 steps of {base:.4e} s over the levels {histogram:?} in {t_multi:.2} s; speed-up \
                 {:.1}",
                t_single / t_multi
            );
        }
    }
}

/// The transport's device memory is known from the assembled problem, before its perfusion is
/// solved and without a GPU: the sizes of every field's plan, and an upper bound of its need over
/// any levels, which refuses a stated free memory short of it naming the field, in GB too.
#[test]
fn the_transport_memory_is_bounded_before_the_perfusion_is_solved() {
    for mode in ["trees", "beads"] {
        let (spec, perfusion, field, raw) = set_10(mode, 1000.0);
        let problem =
            on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap();
        let sizes = on_one_thread(|| PlanSizes::of(&problem));
        let options = VoxelOptions::default();
        let bound = TransportCounts::bound(&sizes, options.levels_max);
        let needed = transport_bytes(&bound, Precision::Single);
        let short = needed - 1;
        match ensure_transport_fits(&sizes, "ged", options.levels_max, Precision::Single, short) {
            Err(VoxelError::Memory {
                part,
                needed: n,
                free,
            }) => {
                assert_eq!((n, free), (needed, short), "{mode}");
                assert!(part.starts_with("the transport of field 'ged'"), "{part}");
                let error = VoxelError::Memory {
                    part,
                    needed: n,
                    free,
                }
                .to_string();
                assert!(error.contains(" GB) of device memory"), "{error}");
            }
            other => panic!("{mode}: {other:?}"),
        }
        ensure_transport_fits(&sizes, "ged", options.levels_max, Precision::Single, needed)
            .unwrap();

        // After the solve, the plan has those sizes, and each of its buffers at its levels is
        // within the bound's (the two rows' together), so its need is too.
        let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-10).unwrap();
        let plan = on_one_thread(|| plan_at_base_step(&problem, &flow, &field, &options));
        assert_eq!(plan.sizes(), sizes, "{mode}");
        let exact = TransportCounts::of(&plan).unwrap();
        assert!(exact.graph_nodes <= bound.graph_nodes, "{mode}");
        for precision in [Precision::Single, Precision::Double] {
            let (of_plan, of_bound) = (
                transport_buffers(&exact, precision),
                transport_buffers(&bound, precision),
            );
            assert_eq!(of_plan.len(), of_bound.len());
            // The links of the own level and of the level above, together.
            let [own, fine] = LINK_BUFFERS;
            let rows = |b: &[u64]| b[own] + b[fine];
            assert!(rows(&of_plan) <= rows(&of_bound), "{mode} {precision:?}");
            for (n, (p, b)) in of_plan.iter().zip(&of_bound).enumerate() {
                if !LINK_BUFFERS.contains(&n) {
                    assert!(p <= b, "{mode} {precision:?}: buffer {n}, {p} > {b}");
                }
            }
            let (p, b) = (
                transport_bytes(&exact, precision),
                transport_bytes(&bound, precision),
            );
            eprintln!(
                "set 10 {mode} at 1000 um, {precision:?}: {} levels, {} cells, need {p} bytes, \
                 bound {b} bytes ({} and {} bytes before the granules)",
                exact.levels,
                sizes.cells,
                of_plan.iter().sum::<u64>(),
                of_bound.iter().sum::<u64>()
            );
            assert!(p <= b, "{mode} {precision:?}: {p} > {b}");
        }
    }
}

/// The device memory of the GPU transport of set 10 at 200 um (2.5e7 voxels) in both modes, from
/// the plan's counts and without a GPU: at most 100 bytes per cell in single precision, and the
/// bound known before the perfusion is solved at most 2 % above it in either precision, the
/// levels the solve decides counted at their most.
#[test]
fn the_gpu_transport_takes_at_most_100_bytes_per_cell_and_its_early_bound_is_tight() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let cpu = Device::Cpu { threads: 8 };
    for mode in ["trees", "beads"] {
        let (spec, perfusion, field, raw) = set_10(mode, 200.0);
        let options = VoxelOptions::default();
        let (sizes, exact) = pool.install(|| {
            let problem = PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap();
            let sizes = PlanSizes::of(&problem);
            let flow = perfusion::solve(&problem, &cpu, Precision::Double, 1e-10).unwrap();
            let plan = plan_at_base_step(&problem, &flow, &field, &options);
            assert_eq!(plan.sizes(), sizes, "{mode}");
            (sizes, TransportCounts::of(&plan).unwrap())
        });
        let bound = TransportCounts::bound(&sizes, options.levels_max);
        for precision in [Precision::Single, Precision::Double] {
            let need = transport_bytes(&exact, precision);
            let most = transport_bytes(&bound, precision);
            let per_cell = need as f64 / sizes.cells as f64;
            let above = most as f64 / need as f64 - 1.0;
            eprintln!(
                "set 10 {mode} at 200 um, {precision:?}: {} cells of {} voxels, {} levels, need \
                 {need} bytes ({per_cell:.1} per cell), bound {most} bytes ({:.2} % above)",
                sizes.cells,
                sizes.voxels,
                exact.levels,
                100.0 * above
            );
            if precision == Precision::Single {
                assert!(per_cell <= 100.0, "{mode}: {per_cell} bytes per cell");
            }
            assert!(
                need <= most && above <= 0.02,
                "{mode} {precision:?}: need {need}, bound {most}"
            );
        }
    }
}
