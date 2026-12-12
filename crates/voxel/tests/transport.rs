//! The transport on the CPU and in a run: the implicit sweep through the tissue's blood and the
//! trees and the implicit diffusion after it at chosen steps, its inflow tables and the rest
//! before a stop, and a run's step, the study's `time.dt`, which hits every output and curve time
//! at any length.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use contracts::{Phase, Precision, Study, VoxelOptions, VoxelPreconditioner};
use serde_json::Value;
use vessels::TreeId;
use voxel::perfusion::{self, PerfusionSolution};
use voxel::run::{DeviceChoice, RunOptions, run};
use voxel::store::RESULT_STORE;
use voxel::transport::{InflowTable, Preconditioner, Transport, TransportPlan};
use voxel::{Fractions, Grid, PerfusionProblem, VoxelError};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

mod common;

use common::entries::{
    FACE_TERMINAL, three_entries, three_entries_inflow, three_entries_problem,
    with_a_terminal_at_the_face,
};
use common::reference::DEFAULT_DT;
use common::studies;
use common::transport::{ONE, balance, field, on_one_thread, plan_at, tube};
use common::{box_with_bead_faces, empty_graph};

/// A perfusion solution without any flow for `problem`, which has neither nodes nor wells.
fn no_flow(problem: &PerfusionProblem) -> PerfusionSolution {
    let n = problem.grid.len();
    PerfusionSolution {
        tissue_pa: vec![0.0; n].into(),
        node_pa: Vec::new(),
        face_flux: std::array::from_fn(|_| vec![0.0; n]),
        edge_flow: Vec::new(),
        held_flow: Vec::new(),
        root_flow: Vec::new(),
        terminal_flow: Vec::new(),
        iterations: 0,
        residual: 0.0,
        imbalance: 0.0,
        imbalance_tolerance: 0.0,
        volume_source: None,
        well_links: None,
    }
}

/// The tube with the field held at 1 mM at its root, its flow, and the time `V / Q` the blood
/// takes through it.
fn tube_flow() -> (PerfusionProblem, PerfusionSolution, f64) {
    let problem = tube(30.0, 1000.0);
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let volume: f64 = problem.graph.nodes.iter().map(|n| n.volume_um3).sum();
    let transit = volume / flow.root_flow[0];
    (problem, flow, transit)
}

#[test]
fn a_tree_entering_the_box_three_times_carries_its_inflow_through_the_vessels_outside() {
    // The arterial tree reaches the box through vessels outside it, nodes without a voxel: the
    // field held at the arterial and portal roots runs through them into the box at the default
    // step, and the balance closes to 1e-12.
    let problem = three_entries_problem();
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let (_, _, mut field, _) = three_entries();
    field.initial = 0.0;
    let options = three_entries_inflow(&field.id);
    let plan = plan_at(&problem, &flow, &field, &options, DEFAULT_DT);
    let (depth, courant) = (plan.order().depth(), plan.courant(DEFAULT_DT));
    let mut transport = Transport::new(plan, 1).unwrap();
    transport.advance(2.0).unwrap();
    let residual = balance(&transport, 0.0);
    let totals = transport.boundary().unwrap();
    let inflow: f64 = totals.inflow.iter().sum();
    eprintln!(
        "three entries, 2 s in steps of {DEFAULT_DT} s over {depth} wavefronts (Courant number \
         {courant:.3e}): inflow {inflow:.6e} mM um^3, balance {residual:.3e}"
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
fn a_terminal_on_a_piece_without_a_voxel_passes_the_field_to_the_tissue_and_balances() {
    // The terminal at the face sits on a piece without a voxel; its well's links carry the field
    // into the tissue of its ball like any other, and the balance closes to 1e-12.
    let (spec, perfusion, mut field, mut raw) = three_entries();
    with_a_terminal_at_the_face(&mut raw);
    let problem = on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap();
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    field.initial = 0.0;
    let options = three_entries_inflow(&field.id);
    let dt = DEFAULT_DT;
    let plan = plan_at(&problem, &flow, &field, &options, dt);
    let t = (problem.graph.terminals.iter())
        .position(|t| (0..3).all(|i| (t.at_um[i] - FACE_TERMINAL[i]).abs() < 1e-9))
        .unwrap();
    let well = problem.wells.wells()[t].clone();
    assert_eq!(well.terminal as usize, t);
    assert_eq!(well.node, problem.graph.terminals[t].node);
    assert_eq!(problem.graph.nodes[well.node as usize].voxel, None);
    let (voxels, _) = problem.wells.links(t, &problem.fractions);
    let cells: Vec<usize> = (voxels.iter())
        .map(|&v| plan.cell_of_voxel(v as usize).unwrap())
        .collect();
    let mut transport = Transport::new(plan, 1).unwrap();
    transport.advance(40.0 * dt).unwrap();
    let residual = balance(&transport, 0.0);
    eprintln!("a terminal at the face, 40 steps of {dt} s: balance {residual:.3e}");
    assert!(residual.abs() <= 1e-12, "balance {residual:e}");
    let state = transport.state().unwrap();
    assert!(state.iter().all(|c| *c >= 0.0), "a negative concentration");
    assert!(
        cells.iter().any(|&c| state[c] > 0.0),
        "the well passed nothing on"
    );
}

#[test]
fn diffusion_alone_spreads_a_spike_symmetrically() {
    // A box of 41^3 voxels of 100 um without flow, every voxel tissue; a spike in the middle
    // voxel. The second moment of the semi-discrete heat equation grows by exactly 2 D t per axis
    // (and so do backward Euler's steps, `sum x^2 L u = 2 sum u` on the lattice), until the
    // spike reaches the walls; here in steps of 15 s, six times the explicit diffusion's bound,
    // preconditioned by the V-cycle (kappa 2.7).
    let n = 41;
    let h = 100.0;
    let grid = Grid::new([[0.0; 3], [n as f64 * h; 3]], h).unwrap();
    let problem = PerfusionProblem {
        grid,
        face_g: std::array::from_fn(|_| vec![0.0; grid.len()]),
        held_tag: Vec::new(),
        held: Vec::new(),
        wall_faces: Vec::new(),
        wells: Default::default(),
        graph: empty_graph(),
        root_pa: Vec::new(),
        fractions: Fractions::new(&grid, &[], &[], false),
        phase: Phase::Blood,
        volume_source: None,
        bile: None,
    };
    let flow = no_flow(&problem);
    let field = field(0.0, false, &[], 0.0);
    let options = VoxelOptions::default();
    let dt = 15.0;
    let plan = plan_at(&problem, &flow, &field, &options, dt);
    // Every voxel is a cell, the cells in the order of the voxels.
    assert_eq!(plan.cells(), grid.len());
    let centre = grid.index([n / 2; 3]);
    let mut spike = vec![0.0; plan.cells()];
    spike[plan.cell_of_voxel(centre).unwrap()] = 1.0;
    let mut transport = Transport::new(plan, 1).unwrap();
    transport.set_state(&spike).unwrap();
    let t = 150.0;
    transport.advance(t).unwrap();
    let diffusion = transport.diffusion().unwrap().expect("the field diffuses");
    assert_eq!(
        diffusion.preconditioner,
        Preconditioner::VCycle,
        "{diffusion:?}"
    );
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
        "spike after {t} s in steps of {dt} s ({diffusion:?}): second moments {moments:?} \
         um^2, 2 D t {expected} um^2"
    );
    for (axis, m) in moments.iter().enumerate() {
        assert!(
            ((m - expected) / expected).abs() < 0.02,
            "axis {axis}: {m} against {expected}"
        );
        assert!(
            ((m - moments[0]) / expected).abs() < 1e-10,
            "axis {axis}: {m} against axis 0's {}",
            moments[0]
        );
    }
}

#[test]
fn uneven_tissue_fractions_exchange_through_their_harmonic_mean() {
    // Two voxels of 100 um with the tissue fractions 0.25 and 1: their face's diffusive
    // conductance is `d phi h hmean = 300 * 0.15 * 100 * 0.4 = 1800` um^3/s, and the storages
    // `phi theta h^3` are 37500 and 150000 um^3.
    let grid = Grid::new([[0.0; 3], [200.0, 100.0, 100.0]], 100.0).unwrap();
    let fractions = Fractions::from_lumen_samples(vec![48, 0]).unwrap();
    let problem = PerfusionProblem {
        grid,
        face_g: std::array::from_fn(|_| vec![0.0; 2]),
        held_tag: Vec::new(),
        held: Vec::new(),
        wall_faces: Vec::new(),
        wells: Default::default(),
        graph: empty_graph(),
        root_pa: Vec::new(),
        fractions,
        phase: Phase::Blood,
        volume_source: None,
        bile: None,
    };
    let (g, s) = (1800.0, [37500.0, 150000.0]);
    let field = field(0.0, false, &[], 0.0);
    let flow = no_flow(&problem);
    let options = VoxelOptions::default();
    // Twice the step the thin voxel allowed the explicit diffusion, `0.45 S_0 / g`.
    let dt = 0.9 * s[0] / g;
    let plan = plan_at(&problem, &flow, &field, &options, dt);
    assert_eq!(plan.storage(), s);
    // One backward Euler step of the diffusion from (1, 0): the voxels exchange `dt g (u_0' -
    // u_1')`, whose difference falls to `1 / (1 + dt g (1 / S_0 + 1 / S_1))`; the amount stays.
    let mut transport = Transport::new(plan, 1).unwrap();
    transport.set_state(&[1.0, 0.0]).unwrap();
    transport.advance(dt).unwrap();
    let exchanged = dt * g / (1.0 + dt * g * (1.0 / s[0] + 1.0 / s[1]));
    let expected = [1.0 - exchanged / s[0], exchanged / s[1]];
    let u = transport.state().unwrap();
    for (c, (u, e)) in u.iter().zip(expected).enumerate() {
        assert!((u - e).abs() < 1e-14, "cell {c}: {u} against {e}");
    }
    let amount = s[0] * u[0] + s[1] * u[1];
    assert!((amount - s[0]).abs() <= 1e-12 * s[0], "the amount {amount}");
}

#[test]
fn venous_bead_links_do_not_diffuse() {
    // A line of voxels between an arterial bead (x = 0) and a venous one (the last x), no flow,
    // the field at 0.5 and the beads' inflow concentration 0: the field diffuses out into the
    // arterial bead, which holds 0, and not into the venous one, an outflow.
    let beads = box_with_bead_faces([8, 1, 1], 100.0, 0.0, 0.0);
    let field = field(0.5, false, &[], 0.0);
    let flow = no_flow(&beads);
    let options = VoxelOptions::default();
    let dt = 10.0;
    let plan = plan_at(&beads, &flow, &field, &options, dt);
    let tags: Vec<&str> = plan.boundaries().iter().map(|b| b.tag.as_str()).collect();
    assert_eq!(tags, ["A_terminal", "P_terminal", "V_terminal"]);
    let mut transport = Transport::new(plan, 1).unwrap();
    let start = transport.amounts().unwrap().tissue;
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
    assert!(balance(&transport, start).abs() <= 1e-12);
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
    // A plan has no step of its own; a transport refuses it until with_step gives it one, which
    // must be finite and above 0.
    let (problem, flow, transit) = tube_flow();
    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()).unwrap();
    assert!(plan.dt().is_nan());
    let error = Transport::new(plan.clone(), 1).unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    assert!(error.to_string().contains("with_step"), "{error}");
    for dt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let error = plan.clone().with_step(dt).unwrap_err();
        assert!(matches!(error, VoxelError::Contract(_)), "{dt}: {error}");
    }
    let dt = transit / 20.0;
    let stepped = plan.with_step(dt).unwrap();
    assert_eq!(stepped.dt(), dt);
    assert!(Transport::new(stepped, 1).is_ok());
}

#[test]
fn a_rest_of_one_to_two_steps_takes_two_equal_halves() {
    // The tube at a 20th of its transit time: a rest of 1.2 or 1.5 steps is two steps of half
    // the rest, none above the plan's step, the same bits as two calls of half the rest each.
    let (problem, flow, transit) = tube_flow();
    let field = field(0.0, true, &["A_root"], 1.0);
    let dt = transit / 20.0;
    let plan = plan_at(&problem, &flow, &field, &VoxelOptions::default(), dt);
    for rest in [1.2 * dt, 1.5 * dt] {
        let mut split = Transport::new(plan.clone(), 1).unwrap();
        split.advance(rest).unwrap();
        assert_eq!(split.steps(), 2, "a rest of {} steps", rest / dt);
        assert_eq!(split.longest_step(), 0.5 * rest);
        assert!(split.longest_step() <= dt);
        let mut halves = Transport::new(plan.clone(), 1).unwrap();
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

/// The shipped voxel studies, `testdata/studies/voxels/*.study.json`.
fn shipped_studies() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let mut studies: Vec<PathBuf> = (std::fs::read_dir(&dir).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().ends_with(".study.json"))
        .collect();
    studies.sort();
    studies
}

#[test]
fn the_shipped_voxel_studies_step_at_the_measured_default() {
    let studies = shipped_studies();
    assert!(studies.len() >= 3, "{studies:?}");
    for path in studies {
        let study = Study::load(&path).unwrap();
        assert_eq!(study.time.dt, DEFAULT_DT, "{}", path.display());
    }
}

/// An empty directory for the run test `name`.
fn scratch(name: &str) -> PathBuf {
    studies::scratch("run", name)
}

/// The shipped beads study of set 10 at 1000 um, changed by `change`, written into `dir`.
fn beads_study(dir: &Path, change: impl FnOnce(&mut Value)) -> PathBuf {
    studies::shipped_study(dir, "beads", 1000.0, change)
}

/// The total `name` of the store in `out`.
fn total(out: &Path, name: &str) -> Vec<f64> {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let array = Array::open(storage, &format!("/totals/{name}")).unwrap();
    array.retrieve_array_subset(&array.subset_all()).unwrap()
}

#[test]
fn outputs_and_curve_times_the_step_does_not_divide_are_hit_exactly() {
    // A step of 0.4 s to curve times every second: each second whole steps and the rest of one
    // to two steps in two halves, three steps a second, the output times hit exactly.
    let dir = scratch("steps-to-stops");
    let study = beads_study(&dir, |study| {
        study["time"]["dt"] = Value::from(0.4);
        study["time"]["end"] = Value::from(3.0);
        study["time"]["outputs"] = serde_json::json!([0.0, 1.0, 3.0]);
        study["voxel"] = serde_json::json!({"curve_dt": 1.0});
    });
    let out = dir.join("out");
    let summary = run(&study, &out, &RunOptions::new(DeviceChoice::Cpu, Some(1))).unwrap();
    let [transport] = summary.transport.as_slice() else {
        panic!("one field: {:?}", summary.transport);
    };
    assert_eq!(total(&out, "time"), [0.0, 1.0, 2.0, 3.0]);
    assert_eq!((transport.dt, transport.steps), (0.4, 9));
    assert!(transport.residual <= 1e-12, "{}", transport.residual);
    assert!(transport.depth >= 1 && transport.courant > 0.0);
    assert!(transport.diffusion.is_some(), "ged diffuses");

    // A step of 1 s to curve times every half second: each a step of half a second.
    let study = beads_study(&dir, |study| {
        study["time"]["dt"] = Value::from(1.0);
        study["time"]["end"] = Value::from(3.0);
        study["time"]["outputs"] = serde_json::json!([0.0, 3.0]);
        study["voxel"] = serde_json::json!({"curve_dt": 0.5});
    });
    let summary = run(&study, &out, &RunOptions::new(DeviceChoice::Cpu, Some(1))).unwrap();
    let transport = &summary.transport[0];
    assert_eq!(total(&out, "time"), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]);
    assert_eq!((transport.dt, transport.steps), (1.0, 6));
    assert!(transport.residual <= 1e-12, "{}", transport.residual);
}

#[test]
fn a_step_past_the_old_diffusion_bound_runs() {
    // Two fields, diffusing at 300 and 3e5 um^2/s, at a step of 1 s, four times the step the
    // explicit diffusion of the second allowed (0.45 h^2 / (6 d) in a full voxel of 1000 um,
    // 0.25 s, down to half that in a partial one): both run, the second preconditioned by the
    // V-cycle, the first by Jacobi, both balances closed.
    let dir = scratch("past-the-old-bound");
    let study = beads_study(&dir, |study| {
        let mut fast = study["fields"][0].clone();
        fast["id"] = Value::from("fast");
        fast["diffusion"] = Value::from(3e5);
        study["fields"].as_array_mut().unwrap().push(fast);
        study["time"]["dt"] = Value::from(1.0);
        study["time"]["end"] = Value::from(3.0);
        study["time"]["outputs"] = serde_json::json!([0.0, 3.0]);
    });
    let out = dir.join("out");
    let summary = run(&study, &out, &RunOptions::new(DeviceChoice::Cpu, Some(1))).unwrap();
    let [slow, fast] = summary.transport.as_slice() else {
        panic!("two fields: {:?}", summary.transport);
    };
    for (transport, preconditioner) in [
        (slow, VoxelPreconditioner::Jacobi),
        (fast, VoxelPreconditioner::VCycle),
    ] {
        let diffusion = transport.diffusion.expect("the field diffuses");
        eprintln!(
            "{}: {diffusion:?}, residual {:e}",
            transport.field, transport.residual
        );
        assert_eq!(
            diffusion.preconditioner, preconditioner,
            "{}",
            transport.field
        );
        assert_eq!(transport.steps, 3, "{}", transport.field);
        assert!(
            transport.residual <= 1e-12,
            "{}: {}",
            transport.field,
            transport.residual
        );
    }
    assert!(fast.diffusion.unwrap().kappa > 1.0, "{:?}", fast.diffusion);
}

#[test]
fn the_balance_closes_with_implicit_diffusion() {
    // Set 10 in both modes at 1000 um, the shipped step, 60 s of the bolus: every curve time's
    // balance residual of the field within 1e-13 of its amount and inflow.
    for mode in ["beads", "trees"] {
        let dir = scratch(&format!("balance-{mode}"));
        let study = studies::shipped_study(&dir, mode, 1000.0, |study| {
            study["time"]["end"] = Value::from(60.0);
            study["time"]["outputs"] = serde_json::json!([0.0, 60.0]);
        });
        let out = dir.join("out");
        let summary = run(&study, &out, &RunOptions::new(DeviceChoice::Cpu, Some(1))).unwrap();
        let transport = &summary.transport[0];
        let residuals = total(&out, &format!("{}.residual", transport.field));
        let worst = residuals.iter().fold(0.0, |m: f64, r| m.max(r.abs()));
        eprintln!(
            "set 10 {mode}: {} steps, {:?}, worst residual {worst:e}",
            transport.steps, transport.diffusion
        );
        assert!(transport.diffusion.is_some(), "{mode}: ged diffuses");
        assert!(worst <= 1e-13, "{mode}: residual {worst:e}");
        assert_eq!(transport.residual, worst, "{mode}");
    }
}

#[test]
#[ignore = "a measurement: run with --run-ignored only, alone, VOXSTRATA_STUDY and VOXSTRATA_OUT set"]
fn measure_the_host_peak_of_a_study() {
    // The peak resident memory of the run of the study VOXSTRATA_STUDY on the CPU (its threads
    // VOXSTRATA_THREADS, else 32) into VOXSTRATA_OUT, in bytes per voxel: what the figures of
    // `voxel::host` are measured against.
    let study = PathBuf::from(std::env::var("VOXSTRATA_STUDY").expect("VOXSTRATA_STUDY"));
    let out = PathBuf::from(std::env::var("VOXSTRATA_OUT").expect("VOXSTRATA_OUT"));
    let threads = std::env::var("VOXSTRATA_THREADS").map_or(32, |t| t.parse().unwrap());
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(threads)),
    )
    .unwrap();
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    let hwm: f64 = line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<f64>()
        .unwrap()
        * 1024.0;
    let voxels = summary.grid.dims.iter().product::<usize>() as f64;
    eprintln!(
        "{}: {voxels:e} voxels, peak {:.1} bytes per voxel",
        study.display(),
        hwm / voxels
    );
}
