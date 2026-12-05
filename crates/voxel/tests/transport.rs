//! The transport on the CPU at a single level: conservative explicit finite volumes through the
//! tissue's blood and the trees, Heun's method with MUSCL faces and the van Leer limiter.

use contracts::{Condition, Inflow, Precision, VoxelOptions};
use vessels::TreeId;
use voxel::perfusion::{self, PerfusionSolution};
use voxel::transport::{InflowTable, Transport, TransportPlan};
use voxel::{Device, Fractions, Grid, PerfusionProblem, VoxelError};

mod common;

use common::entries::{
    FACE_TERMINAL, three_entries, three_entries_inflow, three_entries_problem,
    with_a_terminal_at_the_face,
};
use common::transport::{
    ONE, balance, field, on_one_thread, plan_at_base_step, plan_at_stable_step, set_10_flow, tube,
};
use common::{box_with_bead_faces, empty_graph};

/// The bound on the 10-90 % rise of `a_front_stays_sharp_along_a_chain`, over `V / Q`.
const RISE_BOUND: f64 = 0.25;

/// The concentration at the outlet of the tube (its last node) after each step from a step of
/// the inflow from 0 to 1 mM, until twice its transit time `V / Q`; and that transit time.
fn outlet_after_a_step_of_the_inflow() -> (f64, Vec<(f64, f64)>) {
    let problem = tube(30.0, 1000.0);
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let volume: f64 = problem.graph.nodes.iter().map(|n| n.volume_um3).sum();
    let transit = volume / flow.root_flow[0];
    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = plan_at_stable_step(&problem, &flow, &field, &VoxelOptions::default());
    let dt = plan.dt();
    let outlet = problem.graph.terminals[0].node as usize;
    let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
    let mut curve = vec![(0.0, 0.0)];
    while transport.time() < 2.0 * transit {
        transport.advance(transport.time() + dt).unwrap();
        curve.push((
            transport.time(),
            f64::from(transport.nodes().unwrap()[outlet]),
        ));
    }
    (transit, curve)
}

/// The time at which `curve` first reaches `level`, linear between its points.
fn crossing(curve: &[(f64, f64)], level: f64) -> f64 {
    let n = (curve.iter().position(|&(_, c)| c >= level))
        .unwrap_or_else(|| panic!("the outlet never reaches {level}"));
    let ((t0, c0), (t1, c1)) = (curve[n - 1], curve[n]);
    t0 + (level - c0) / (c1 - c0) * (t1 - t0)
}

#[test]
fn a_front_arrives_at_volume_over_flow() {
    let (transit, curve) = outlet_after_a_step_of_the_inflow();
    let arrival = crossing(&curve, 0.5);
    let relative = (arrival - transit) / transit;
    eprintln!(
        "tube of 40 pieces: V/Q {transit:.6e} s, arrival {arrival:.6e} s ({:+.3} %)",
        100.0 * relative
    );
    assert!(
        relative.abs() < 0.02,
        "arrival {arrival} against V/Q {transit}"
    );
}

#[test]
fn a_front_stays_sharp_along_a_chain() {
    // The outlet's rise from 10 % to 90 % of a step of the inflow, over the transit time `V /
    // Q`, through 40 pieces: first-order upwind smears the front as a cascade of 40 mixed
    // cells, a rise of about 2.56 / sqrt(40) = 0.40 (measured 0.404 with every face first
    // order); MUSCL with the van Leer limiter keeps it to 0.149. The bound 0.25 lies between the
    // two: a chain whose edges lose their far cells (first order) fails it.
    let (transit, curve) = outlet_after_a_step_of_the_inflow();
    let rise = (crossing(&curve, 0.9) - crossing(&curve, 0.1)) / transit;
    eprintln!("tube of 40 pieces: 10-90 % rise {rise:.4} of V/Q");
    assert!(rise < RISE_BOUND, "rise {rise} of V/Q");
}

#[test]
fn mass_balance_closes_to_1e_12() {
    // The trees of set 10, where the field enters at the arterial and portal roots, and a box
    // between bead faces, where it also leaves through the venous bead within the 100 steps.
    let (problem, flow, mut field) = set_10_flow("trees");
    let beads = box_with_bead_faces([20, 6, 6], 100.0, 1.0, 0.0);
    let beads_flow = perfusion::solve(&beads, &ONE, Precision::Double, 1e-12).unwrap();
    field.initial = 0.0;
    let cases = [
        (
            "set 10 trees at 1000 um",
            &problem,
            &flow,
            ["A_root", "P_root"],
        ),
        (
            "a box between bead faces",
            &beads,
            &beads_flow,
            ["A_terminal", "P_terminal"],
        ),
    ];
    for (what, problem, flow, tags) in cases {
        let options = VoxelOptions {
            inflow: tags
                .map(|tag| Inflow {
                    tag: tag.into(),
                    field: field.id.clone(),
                    points: vec![[0.0, 1.0]],
                })
                .into(),
            ..VoxelOptions::default()
        };
        let plan = plan_at_stable_step(problem, flow, &field, &options);
        let dt = plan.dt();
        let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
        let start = transport.amounts().unwrap();
        assert_eq!(start.blood + start.lumen, 0.0);
        transport.advance(100.0 * dt).unwrap();
        let totals = transport.boundary().unwrap();
        let inflow: f64 = totals.inflow.iter().sum();
        let outflow: f64 = totals.outflow.iter().sum();
        assert!(inflow > 0.0, "{what}: nothing flowed in");
        let residual = balance(&transport, 0.0);
        eprintln!(
            "{what}, 100 steps of {dt:.3e} s: inflow {inflow:.6e}, outflow {outflow:.6e}, \
             continuity {:.6e} mM um^3, balance {residual:.3e}",
            totals.continuity
        );
        assert!(residual.abs() <= 1e-12, "{what}: balance {residual:e}");
    }
}

#[test]
fn a_tree_entering_the_box_three_times_carries_its_inflow_through_the_vessels_outside() {
    // The arterial tree reaches the box through vessels outside it, nodes without a voxel: the
    // field held at the arterial and portal roots runs through them into the box, every cell at
    // its own level, and the balance closes to 1e-12.
    let problem = three_entries_problem();
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let (_, _, mut field, _) = three_entries();
    field.initial = 0.0;
    let options = three_entries_inflow(&field.id);
    let plan = plan_at_base_step(&problem, &flow, &field, &options);
    let (dt, histogram) = (plan.dt(), plan.levels().histogram());
    let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
    transport.advance(2.0).unwrap();
    let residual = balance(&transport, 0.0);
    let totals = transport.boundary().unwrap();
    let inflow: f64 = totals.inflow.iter().sum();
    eprintln!(
        "three entries, 2 s at a base step of {dt:.3e} s over the levels {histogram:?}: inflow \
         {inflow:.6e} mM um^3, balance {residual:.3e}"
    );
    assert!(inflow > 0.0, "nothing flowed in");
    assert!(residual.abs() <= 1e-12, "balance {residual:e}");
    // Every arterial node has the field by then, those outside the box and those inside.
    let nodes = transport.nodes().unwrap();
    for (node, &c) in problem.graph.nodes.iter().zip(&nodes) {
        if node.tree == TreeId::A {
            assert!(c > 0.0, "{node:?}: {c}");
        }
    }
    let tissue = transport.tissue().unwrap();
    assert!(
        tissue.iter().any(|&c| c > 0.0),
        "the field reached no tissue"
    );
}

#[test]
fn splitting_the_vessels_outside_the_box_adds_no_level() {
    // Splitting a part outside the box into pieces of at most a voxel shortens its cells, and a
    // cell's stable step is its storage over its throughput. On set 10 at 1000 um and on the
    // three-entry set every piece outside stays below the finest level, which the cells inside
    // set, so the levels are as many as with one node per part outside (whose longer cell has
    // a longer step). A vessel outside that is short and fast of itself may still set it, as
    // one node too: the arterial root's first segment of set 1000, shorter than a voxel.
    let entries = three_entries_problem();
    let entries_flow = perfusion::solve(&entries, &ONE, Precision::Double, 1e-12).unwrap();
    let (set_10, set_10_flow, field) = set_10_flow("trees");
    for (what, problem, flow) in [
        ("set 10 trees at 1000 um", &set_10, &set_10_flow),
        ("three entries", &entries, &entries_flow),
    ] {
        let plan = plan_at_base_step(problem, flow, &field, &VoxelOptions::default());
        let levels = plan.levels();
        let tissue = plan.tissue_cells();
        let outside: Vec<u8> = (problem.graph.nodes.iter().enumerate())
            .filter(|(_, node)| node.voxel.is_none())
            .map(|(n, _)| levels.cell[tissue + n])
            .collect();
        let highest = outside.iter().copied().max().unwrap();
        eprintln!(
            "{what}: {} pieces outside the box on levels up to {highest}, the finest {}",
            outside.len(),
            levels.max
        );
        assert!(!outside.is_empty(), "{what}: no piece outside the box");
        assert!(
            highest < levels.max,
            "{what}: a piece outside on the finest level"
        );
    }
}

#[test]
fn a_terminal_on_a_piece_without_a_voxel_passes_the_field_to_the_tissue_and_balances() {
    // The terminal at the face sits on a piece without a voxel; its well's links carry the field
    // into the tissue of its ball like any other, and the balance closes to 1e-12.
    let (spec, perfusion, mut field, mut raw) = three_entries();
    with_a_terminal_at_the_face(&mut raw);
    let problem = on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap();
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    field.initial = 0.0;
    let plan = plan_at_stable_step(&problem, &flow, &field, &three_entries_inflow(&field.id));
    let dt = plan.dt();
    let t = (problem.graph.terminals.iter())
        .position(|t| (0..3).all(|i| (t.at_um[i] - FACE_TERMINAL[i]).abs() < 1e-9))
        .unwrap();
    let well = problem.wells.wells()[t].clone();
    assert_eq!(well.terminal as usize, t);
    assert_eq!(well.node, problem.graph.terminals[t].node);
    assert_eq!(problem.graph.nodes[well.node as usize].voxel, None);
    let (voxels, _) = problem.wells.links(t, &problem.fractions.tissue);
    let cells: Vec<usize> = (voxels.iter())
        .map(|&v| plan.cell_of_voxel(v as usize).unwrap())
        .collect();
    let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
    transport.advance(200.0 * dt).unwrap();
    let residual = balance(&transport, 0.0);
    eprintln!("a terminal at the face, 200 steps of {dt:.3e} s: balance {residual:.3e}");
    assert!(residual.abs() <= 1e-12, "balance {residual:e}");
    let state = transport.state().unwrap();
    assert!(state.iter().all(|c| *c >= 0.0), "a negative concentration");
    assert!(
        cells.iter().any(|&c| state[c] > 0.0),
        "the well passed nothing on"
    );
}

#[test]
fn concentrations_never_go_negative() {
    // A pulse of 1 mM over 5 steps that drops to 0 within a hundredth of a step: through the
    // trees, wells and tissue of set 10, and through the tissue between two bead faces (with
    // diffusion against the flow at the arterial bead).
    let (problem, flow, mut field) = set_10_flow("trees");
    let beads = box_with_bead_faces([20, 6, 6], 100.0, 1.0, 0.0);
    let beads_flow = perfusion::solve(&beads, &ONE, Precision::Double, 1e-12).unwrap();
    field.initial = 0.0;
    let cases = [
        ("set 10 trees", &problem, &flow, ["A_root", "P_root"]),
        (
            "a box between bead faces",
            &beads,
            &beads_flow,
            ["A_terminal", "P_terminal"],
        ),
    ];
    // At the default Courant number and at its bound 0.5, where a MUSCL face may take up to
    // twice its upwind cell's value.
    for cfl in [0.45, 0.5] {
        for (what, problem, flow, tags) in cases {
            let at_cfl = VoxelOptions {
                cfl,
                ..VoxelOptions::default()
            };
            let probe = plan_at_stable_step(problem, flow, &field, &at_cfl);
            let dt = probe.dt();
            let options = VoxelOptions {
                inflow: tags
                    .map(|tag| Inflow {
                        tag: tag.into(),
                        field: field.id.clone(),
                        points: vec![[0.0, 1.0], [5.0 * dt, 1.0], [5.01 * dt, 0.0]],
                    })
                    .into(),
                ..at_cfl
            };
            let plan = (TransportPlan::new(problem, flow, &field, &options))
                .and_then(|plan| plan.with_dt(dt))
                .unwrap();
            let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
            let (mut lowest, mut highest) = (f64::INFINITY, 0.0f64);
            for step in 0..200 {
                transport.advance(transport.time() + dt).unwrap();
                let cells = transport.state().unwrap();
                let min = cells.iter().copied().fold(f64::INFINITY, f64::min);
                let max = cells.iter().copied().fold(0.0, f64::max);
                assert!(
                    min >= 0.0,
                    "{what}, cfl {cfl}: a concentration of {min:e} after step {step}"
                );
                (lowest, highest) = (lowest.min(min), highest.max(max));
            }
            eprintln!(
                "{what}, cfl {cfl}: 200 steps of {dt:.3e} s, lowest {lowest:e}, highest \
                 {highest:.4} mM"
            );
            assert!(highest > 0.0, "{what}: the pulse entered nowhere");
            assert!(highest <= 1.0 + 1e-12, "{what}: {highest} above the inflow");
        }
    }
}

/// The largest deviation from `c` mM of the cells of `transport`.
fn deviation_from(transport: &Transport, c: f64) -> f64 {
    (transport.state().unwrap().iter())
        .map(|u| (u - c).abs())
        .fold(0.0, f64::max)
}

#[test]
fn a_constant_field_stays_constant() {
    // Without its compensation a constant field would drift by the continuity residual of the
    // flows, `dt u d_c / S_c` per step: the perfusion's continuity holds per cell only to its
    // residual, which its convergence measures over the whole system (`|b - A x| / |b|`, the
    // roots' terms dominating `b`), 1.1e-5 of a tissue voxel's blood volume per s in the trees
    // mode of set 10 at rtol 1e-10 (a drift of 1.4e-7 mM at 0.3 mM over these 100 steps).
    // Between two bead faces the flow is uniform and the residual that of the rounding alone.
    let beads = box_with_bead_faces([20, 6, 6], 100.0, 1.0, 0.0);
    let beads_flow = perfusion::solve(&beads, &ONE, Precision::Double, 1e-12).unwrap();
    let box_field = field(0.5, true, &["A_terminal", "P_terminal"], 0.5);
    let (trees, trees_flow, trees_field) = set_10_flow("trees");
    let (set_beads, set_beads_flow, set_beads_field) = set_10_flow("beads");
    let cases = [
        ("a box between bead faces", &beads, &beads_flow, &box_field),
        ("set 10 trees at 1000 um", &trees, &trees_flow, &trees_field),
        (
            "set 10 beads at 1000 um",
            &set_beads,
            &set_beads_flow,
            &set_beads_field,
        ),
    ];
    // At 0.5 the fluxes and the compensation cancel bit for bit (a halving is exact); at 0.3
    // to rounding.
    for c in [0.5, 0.3] {
        for (what, problem, flow, field) in cases {
            let mut field = field.clone();
            field.initial = c;
            for b in &mut field.boundaries {
                b.condition = Condition::Dirichlet { value: c };
            }
            let plan = plan_at_stable_step(problem, flow, &field, &VoxelOptions::default());
            let dt = plan.dt();
            let rate = plan.continuity_rate();
            let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
            let start = transport.amounts().unwrap();
            transport.advance(100.0 * dt).unwrap();
            let deviation = deviation_from(&transport, c);
            let continuity = transport.boundary().unwrap().continuity;
            eprintln!(
                "{what} at {c} mM, 100 steps of {dt:.3e} s: perfusion residual {:.3e}, \
                 imbalance {:.3e}, largest continuity residual / S {rate:.3e} / s, compensated \
                 amount {:.3e} of the amount, largest deviation {deviation:.3e} mM",
                flow.residual,
                flow.imbalance,
                continuity / (start.blood + start.lumen)
            );
            if c == 0.5 {
                assert_eq!(deviation, 0.0, "{what} at {c} mM");
            } else {
                assert!(
                    deviation < 1e-9,
                    "{what} at {c} mM: deviation {deviation:e}"
                );
            }
        }
    }
}

#[test]
fn diffusion_alone_spreads_a_spike_symmetrically() {
    // A box of 41^3 voxels of 100 um without flow, every voxel tissue; a spike in the middle
    // voxel. The second moment of the semi-discrete heat equation grows by exactly 2 D t per axis
    // (and Heun's step keeps it), until the spike reaches the walls.
    let n = 41;
    let h = 100.0;
    let grid = Grid::new([[0.0; 3], [n as f64 * h; 3]], h).unwrap();
    let problem = PerfusionProblem {
        grid,
        face_g: std::array::from_fn(|_| vec![0.0; grid.len()]),
        bead_pa: [f64::NAN; 4],
        bead_tag: Vec::new(),
        wells: Default::default(),
        graph: empty_graph(),
        root_pa: Vec::new(),
        fractions: Fractions::new(&grid, &[], false),
    };
    let flow = no_flow(&problem);
    let field = field(0.0, false, &[], 0.0);
    let plan = plan_at_stable_step(&problem, &flow, &field, &VoxelOptions::default());
    let dt = plan.dt();
    // Every voxel is a cell, the cells in the order of the voxels.
    assert_eq!(plan.cells(), grid.len());
    let centre = grid.index([n / 2; 3]);
    let mut spike = vec![0.0; plan.cells()];
    spike[plan.cell_of_voxel(centre).unwrap()] = 1.0;
    let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
    transport.set_state(&spike).unwrap();
    let t = 150.0;
    transport.advance(t).unwrap();
    let u = transport.state().unwrap();
    let mass: f64 = u.iter().sum();
    let mid = grid.centre_um([n / 2; 3]);
    let moments: [f64; 3] = std::array::from_fn(|axis| {
        let first: f64 = (0..grid.len())
            .map(|v| u[v] * (grid.centre_um(grid.ijk(v))[axis] - mid[axis]))
            .sum();
        assert!(first.abs() < 1e-9 * h, "axis {axis}: first moment {first}");
        (0..grid.len())
            .map(|v| u[v] * (grid.centre_um(grid.ijk(v))[axis] - mid[axis]).powi(2))
            .sum::<f64>()
            / mass
    });
    let expected = 2.0 * 300.0 * t;
    eprintln!(
        "spike after {t} s in steps of {dt:.3e} s: second moments {moments:?} um^2, 2 D t \
         {expected} um^2"
    );
    for (axis, m) in moments.iter().enumerate() {
        assert!(
            ((m - expected) / expected).abs() < 0.02,
            "axis {axis}: {m} against {expected}"
        );
        assert!(
            ((m - moments[0]) / expected).abs() < 1e-12,
            "axis {axis}: {m} against axis 0's {}",
            moments[0]
        );
    }
}

/// A perfusion solution without any flow for `problem`, which has neither nodes nor wells.
fn no_flow(problem: &PerfusionProblem) -> PerfusionSolution {
    let n = problem.grid.len();
    PerfusionSolution {
        tissue_pa: vec![0.0; n].into(),
        node_pa: Vec::new(),
        face_flux: std::array::from_fn(|_| vec![0.0; n]),
        edge_flow: Vec::new(),
        bead_flow: Vec::new(),
        root_flow: Vec::new(),
        terminal_flow: Vec::new(),
        iterations: 0,
        residual: 0.0,
        imbalance: 0.0,
        imbalance_tolerance: 0.0,
    }
}

#[test]
fn uneven_tissue_fractions_exchange_through_their_harmonic_mean() {
    // Two voxels of 100 um with the tissue fractions 0.25 and 1: their face's diffusive
    // conductance is `d phi h hmean = 300 * 0.15 * 100 * 0.4 = 1800` um^3/s, and the storages
    // `phi theta h^3` are 37500 and 150000 um^3.
    let grid = Grid::new([[0.0; 3], [200.0, 100.0, 100.0]], 100.0).unwrap();
    let mut fractions = Fractions::new(&grid, &[], false);
    fractions.tissue = vec![0.25, 1.0];
    let problem = PerfusionProblem {
        grid,
        face_g: std::array::from_fn(|_| vec![0.0; 2]),
        bead_pa: [f64::NAN; 4],
        bead_tag: Vec::new(),
        wells: Default::default(),
        graph: empty_graph(),
        root_pa: Vec::new(),
        fractions,
    };
    let (g, s) = (1800.0, [37500.0, 150000.0]);
    let field = field(0.0, false, &[], 0.0);
    let plan = plan_at_stable_step(
        &problem,
        &no_flow(&problem),
        &field,
        &VoxelOptions::default(),
    );
    assert_eq!(plan.storage(), s);
    let expected = 0.45 * s[0] / g;
    assert!(
        ((plan.stable_dt() - expected) / expected).abs() < 1e-14,
        "stable step {} against {expected}",
        plan.stable_dt()
    );
    // One step of Heun's method from (1, 0): the difference `w = u_0 - u_1` decays by `1 - k h
    // + (k h)^2 / 2` with `k = g (1 / S_0 + 1 / S_1)`, the amount stays.
    let h = plan.dt();
    let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
    transport.set_state(&[1.0, 0.0]).unwrap();
    transport.advance(h).unwrap();
    let kh = g * (1.0 / s[0] + 1.0 / s[1]) * h;
    let w = 1.0 - kh + 0.5 * kh * kh;
    let total = s[0] + s[1];
    let expected = [(s[0] + s[1] * w) / total, (s[0] - s[0] * w) / total];
    let u = transport.state().unwrap();
    for (c, (u, e)) in u.iter().zip(expected).enumerate() {
        assert!((u - e).abs() < 1e-14, "cell {c}: {u} against {e}");
    }
}

#[test]
fn venous_bead_links_do_not_diffuse() {
    // A line of voxels between an arterial bead (x = 0) and a venous one (the last x), no flow,
    // the field at 0.5 and the beads' inflow concentration 0: the field diffuses out into the
    // arterial bead, which holds 0, and not into the venous one, an outflow.
    let beads = box_with_bead_faces([8, 1, 1], 100.0, 0.0, 0.0);
    let field = field(0.5, false, &[], 0.0);
    let plan = plan_at_stable_step(&beads, &no_flow(&beads), &field, &VoxelOptions::default());
    let tags: Vec<&str> = plan.boundaries().iter().map(|b| b.tag.as_str()).collect();
    assert_eq!(tags, ["A_terminal", "P_terminal", "V_terminal"]);
    let dt = plan.dt();
    let mut transport = Transport::new(plan, &ONE, Precision::Double).unwrap();
    transport.advance(50.0 * dt).unwrap();
    let totals = transport.boundary().unwrap();
    assert!(
        totals.outflow[0] > 0.0,
        "nothing left into the arterial bead"
    );
    assert_eq!((totals.inflow[2], totals.outflow[2]), (0.0, 0.0));
    // The field falls towards the arterial bead and stays highest beside the venous one.
    let u = transport.state().unwrap();
    assert!(u.windows(2).all(|w| w[0] < w[1]), "{u:?}");
}

#[test]
fn inflow_table_is_piecewise_linear_and_constant_after_the_end() {
    let table = InflowTable::new(vec![[1.0, 0.0], [3.0, 2.0], [5.0, 1.0]]).unwrap();
    for (t, c) in [
        (0.0, 0.0),
        (1.0, 0.0),
        (2.0, 1.0),
        (3.0, 2.0),
        (4.0, 1.5),
        (4.5, 1.25),
        (5.0, 1.0),
        (6.0, 1.0),
        (1e6, 1.0),
    ] {
        assert_eq!(table.at(t), c, "at {t} s");
    }
    assert_eq!(InflowTable::constant(0.5).at(123.0), 0.5);
    for points in [vec![], vec![[1.0, 0.0], [1.0, 1.0]], vec![[0.0, -1.0]]] {
        let error = InflowTable::new(points.clone()).unwrap_err();
        assert!(
            matches!(error, VoxelError::Contract(_)),
            "{points:?}: {error}"
        );
    }
}

#[test]
fn a_plan_takes_its_step_before_a_transport_runs_it() {
    // A plan knows its stable and base steps without a step of its own; a transport refuses it
    // until with_dt gives it one.
    let problem = tube(30.0, 1000.0);
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()).unwrap();
    assert!(plan.stable_dt().is_finite() && plan.base_dt().is_finite());
    assert!(plan.dt().is_nan() && plan.levels().cell.is_empty());
    let error = Transport::new(plan.clone(), &ONE, Precision::Double).unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    assert!(error.to_string().contains("with_dt"), "{error}");
    let dt = plan.stable_dt();
    let stepped = plan.with_dt(dt).unwrap();
    assert_eq!((stepped.dt(), stepped.levels().max), (dt, 0));
    assert!(Transport::new(stepped, &ONE, Precision::Double).is_ok());
}

#[test]
fn a_rest_of_one_to_two_steps_takes_two_equal_halves() {
    // The tube at its stable step: a rest of 1.2 or 1.5 steps is two steps of half the rest,
    // none above the plan's step, the same bits as two calls of half the rest each.
    let problem = tube(30.0, 1000.0);
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = plan_at_stable_step(&problem, &flow, &field, &VoxelOptions::default());
    let dt = plan.dt();
    for rest in [1.2 * dt, 1.5 * dt] {
        let mut split = Transport::new(plan.clone(), &ONE, Precision::Double).unwrap();
        split.advance(rest).unwrap();
        assert_eq!(split.steps(), 2, "a rest of {} steps", rest / dt);
        assert_eq!(split.longest_step(), 0.5 * rest);
        assert!(split.longest_step() <= dt);
        let mut halves = Transport::new(plan.clone(), &ONE, Precision::Double).unwrap();
        halves.advance(0.5 * rest).unwrap();
        halves.advance(rest).unwrap();
        assert_eq!(halves.steps(), 2);
        let bits = |t: &Transport| {
            t.state()
                .unwrap()
                .iter()
                .map(|u| u.to_bits())
                .collect::<Vec<_>>()
        };
        assert!(
            bits(&split) == bits(&halves),
            "a rest of {} steps",
            rest / dt
        );
        assert!(
            split.state().unwrap().iter().any(|&u| u > 0.0),
            "nothing entered"
        );
    }
}

#[test]
fn transport_is_bitwise_alike_on_one_and_four_threads() {
    let (problem, flow, mut field) = set_10_flow("trees");
    field.initial = 0.0;
    let probe = plan_at_stable_step(&problem, &flow, &field, &VoxelOptions::default());
    let dt = probe.dt();
    let run = |threads: usize| {
        let plan = probe.clone();
        let device = Device::Cpu { threads };
        let mut transport = Transport::new(plan, &device, Precision::Double).unwrap();
        transport.advance(50.0 * dt).unwrap();
        let totals = transport.boundary().unwrap();
        let amounts = transport.amounts().unwrap();
        let mut bits: Vec<u64> = transport
            .state()
            .unwrap()
            .iter()
            .map(|u| u.to_bits())
            .collect();
        bits.extend(
            totals
                .inflow
                .iter()
                .chain(&totals.outflow)
                .map(|x| x.to_bits()),
        );
        bits.extend([amounts.blood, amounts.lumen, totals.continuity].map(f64::to_bits));
        bits
    };
    assert!(
        run(1) == run(4),
        "the states differ on one and four threads"
    );
}
