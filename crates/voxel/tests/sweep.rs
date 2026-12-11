//! The implicit transport on the CPU: first-order upwind backward Euler solved exactly by one
//! sweep over the wavefronts of the upwind graph, the diffusion explicit, at steps up to 100
//! times the explicit scheme's stable step within the diffusion bound.

use contracts::{
    Coefficient, Condition, FieldSpec, Inflow, Phase, Precision, VoxelOptions, VoxelSweepOrder,
};
use vessels::TreeId;
use voxel::partition::Partition;
use voxel::partition::emulate::PartedSweep;
use voxel::perfusion::{self, PerfusionSolution, VolumeSource};
use voxel::reduce::{
    Accumulator, Neumaier, brick_count, brick_sum, chunk_sum, chunks, tree_combine,
};
use voxel::testing::sweep_parts;
use voxel::transport::{DIFFUSION_SAFETY, Transport, TransportPlan};
use voxel::{Fractions, Grid, PerfusionProblem, VoxelError};

mod common;

use common::reference::{Case, DEFAULT_DT};
use common::sweep::{
    CHANNEL_UM, MULTIPLES, Other, at_multiple, channel_field, couplings, cpu, explicit_limit,
    random_state, residual, source_channel,
};
use common::transport::{
    ONE, balance, field, on_one_thread, plan_at, set_10_flow, set_10_flow_at,
    set_10_recorded_flow_at, tube,
};
use common::{box_with_bead_faces, fnv1a};

/// The plan of `field` through `problem` with its perfusion `flow` and `options`, built on one
/// thread.
fn plan_of(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    field: &FieldSpec,
    options: &VoxelOptions,
) -> TransportPlan {
    on_one_thread(|| TransportPlan::new(problem, flow, field, options)).unwrap()
}

/// The options holding the concentration `c` mM at the inflow tags of set 10 in `mode`.
fn constant_inflow(mode: &str, field: &FieldSpec, c: f64) -> VoxelOptions {
    let tags = match mode {
        "trees" => ["A_root", "P_root"],
        _ => ["A_terminal", "P_terminal"],
    };
    VoxelOptions {
        inflow: (tags.iter())
            .map(|tag| Inflow {
                tag: (*tag).into(),
                field: field.id.clone(),
                points: vec![[0.0, c]],
            })
            .collect(),
        ..VoxelOptions::default()
    }
}

/// The bolus case of set 10 in `mode` at 1000 um ([`Case`]).
fn bolus(mode: &str) -> Case {
    *(Case::ALL.iter())
        .find(|c| c.mode == mode && c.voxel_um == 1000.0 && c.bolus)
        .unwrap()
}

#[test]
fn the_sweep_solves_the_backward_euler_upwind_system() {
    // One step from a random state, the inflow rising over the step (a ramp from 0.2 mM at 0 to
    // 1 mM at 1000 s), so that the blood entering takes its value at the step's end and a bead
    // link diffuses towards its value at the start.
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow(mode);
        let mut options = constant_inflow(mode, &field, 0.0);
        for inflow in &mut options.inflow {
            inflow.points = vec![[0.0, 0.2], [1000.0, 1.0]];
        }
        let plan = plan_of(&problem, &flow, &field, &options);
        let couplings = couplings(&problem, &flow, &field, &plan);
        for k in MULTIPLES {
            let plan = at_multiple(plan.clone(), k);
            let dt = plan.dt();
            let mut transport = cpu(plan.clone());
            let u = random_state(plan.cells(), 7);
            transport.set_state(&u).unwrap();
            transport.advance(dt).unwrap();
            assert_eq!(transport.steps(), 1);
            let next = transport.state().unwrap();
            let r = residual(&plan, &couplings, (&u, &next), 0.0, dt);
            eprintln!("set 10 {mode} at 1000 um, {k} x the explicit limit ({dt:.4e} s): {r:.3e}");
            assert!(r <= 1e-12, "{mode}, {k} x: residual {r:e} of the storage");
        }
    }
}

/// The tolerance of a constant field of 0.3 mM after 20 steps, relative: 8 ulp of 1 (measured
/// at most 2.5 on set 10 at 1000 um). 0.3 is no binary fraction, so the products `q 0.3` and
/// their sums round, and the update's increment `adv - q_in u` is a few ulp of the in-flow, not 0.
const CONSTANT_TOLERANCE: f64 = 8.0 * f64::EPSILON;

#[test]
fn a_constant_field_stays_constant_at_any_step() {
    // At 0.5 every product and sum of the update is exact (a halving) and the field keeps every
    // bit; at 0.3 they round, and the field stays constant to rounding.
    for mode in ["trees", "beads"] {
        let (problem, flow, mut field) = set_10_flow(mode);
        for c in [0.5, 0.3] {
            field.initial = c;
            let options = constant_inflow(mode, &field, c);
            let plan = plan_of(&problem, &flow, &field, &options);
            for k in MULTIPLES {
                let mut transport = cpu(at_multiple(plan.clone(), k));
                let dt = transport.dt();
                transport.advance(20.0 * dt).unwrap();
                let deviation = (transport.state().unwrap().iter())
                    .map(|u| (u - c).abs() / c)
                    .fold(0.0, f64::max);
                eprintln!(
                    "set 10 {mode} at {c} mM, {k} x the explicit limit: largest deviation \
                     {deviation:e} relative ({:.2} ulp of 1)",
                    deviation / f64::EPSILON
                );
                if c == 0.5 {
                    assert_eq!(deviation, 0.0, "{mode}, {k} x");
                } else {
                    assert!(
                        deviation <= CONSTANT_TOLERANCE,
                        "{mode} at {c} mM, {k} x: deviation {deviation:e} relative"
                    );
                }
            }
        }
    }
}

/// Steps `transport` 20 times by its plan's step from the concentrations `initial` with the
/// inflow `inflow` mM, asserting after each step that every value lies within the least and the
/// greatest of `initial` and `inflow`, exactly.
fn assert_within_the_data(transport: &mut Transport, initial: &[f64], inflow: f64, what: &str) {
    let (low, high) = (initial.iter()).fold((inflow, inflow), |(l, h), &u| (l.min(u), h.max(u)));
    transport.set_state(initial).unwrap();
    let dt = transport.dt();
    for n in 1..=20 {
        transport.advance(f64::from(n) * dt).unwrap();
        let state = transport.state().unwrap();
        let (least, greatest) = (state.iter())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &u| {
                (l.min(u), h.max(u))
            });
        assert!(
            least >= low && greatest <= high,
            "{what}, step {n}: values in [{least:e}, {greatest}], the data in [{low:e}, {high}]"
        );
    }
}

#[test]
fn values_stay_within_the_initial_and_inflow_range_at_any_step() {
    // A random state with the inflow inside its range, and every cell and the inflow at 1 mM,
    // the greatest value the data hold: no value passes them, not by an ulp.
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow(mode);
        for inflow in [0.3, 1.0] {
            let options = constant_inflow(mode, &field, inflow);
            let plan = plan_of(&problem, &flow, &field, &options);
            let initial = if inflow == 1.0 {
                vec![1.0; plan.cells()]
            } else {
                random_state(plan.cells(), 11)
            };
            for k in MULTIPLES {
                let mut transport = cpu(at_multiple(plan.clone(), k));
                let what = format!("{mode}, inflow {inflow} mM, {k} x");
                assert_within_the_data(&mut transport, &initial, inflow, &what);
            }
        }
    }
}

#[test]
fn mass_balance_closes_to_1e_12_at_any_step() {
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow(mode);
        let plan = plan_of(&problem, &flow, &field, &bolus(mode).options());
        for k in MULTIPLES {
            let mut transport = cpu(at_multiple(plan.clone(), k));
            let dt = transport.dt();
            let start = transport.amounts().unwrap();
            let start = start.tissue + start.lumen;
            transport.advance(50.0 * dt).unwrap();
            let residual = balance(&transport, start);
            let totals = transport.boundary().unwrap();
            eprintln!(
                "set 10 {mode}, {k} x the explicit limit, 50 steps of {dt:.4e} s: inflow \
                 {:.6e}, outflow {:.6e}, continuity {:.3e} mM um^3, balance {residual:.3e}",
                totals.inflow.iter().sum::<f64>(),
                totals.outflow.iter().sum::<f64>(),
                totals.continuity
            );
            assert!(
                residual.abs() <= 1e-12,
                "{mode}, {k} x: balance {residual:e}"
            );
        }
    }
}

/// The steps of the balance's tests at 400 um, of [`DEFAULT_DT`] each.
const BALANCE_STEPS: usize = 20;

#[test]
fn the_links_first_sweep_keeps_the_balance_exact_in_single() {
    // Set 10 trees and beads at 400 um in single precision, the trees apart and the well links
    // summed in the passes before and after the tissue (the emulation of a device's sweep), the
    // beads' links booked as the tissue's boundary faces: after every step the amounts in fixed
    // point are the first's and the units booked, to the unit.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow_at(mode, 400.0);
        let plan = plan_at(&problem, &flow, &field, &bolus(mode).options(), DEFAULT_DT);
        let apart = Partition::whole(problem.grid.dims).trees_apart();
        let sweep = PartedSweep::new(&plan, &apart, Precision::Single).unwrap();
        let first = sweep.initial();
        let mut state = first.clone();
        pool.install(|| {
            for k in 0..BALANCE_STEPS {
                let t = k as f64 * DEFAULT_DT;
                state = sweep.step(&state, t, DEFAULT_DT).unwrap().0;
                assert_eq!(state.fixed_balance(&first), 0, "{mode}: step {k}");
            }
        });
        assert!(
            state.moved > 0,
            "{mode}: the bolus entered: {} units",
            state.moved
        );
    }
}

#[test]
fn the_links_first_sweep_closes_to_rounding_in_double() {
    // Set 10 trees at 400 um on the CPU in double, the trees apart and the well links summed in
    // the passes before and after the tissue: the balance closes to the rounding of the sums.
    let (problem, flow, field) = set_10_flow_at("trees", 400.0);
    let plan = plan_at(
        &problem,
        &flow,
        &field,
        &bolus("trees").options(),
        DEFAULT_DT,
    );
    let mut transport = Transport::new(plan, 4).unwrap();
    assert_eq!(transport.sweep_order(), VoxelSweepOrder::TreesApart);
    let start = transport.amounts().unwrap();
    let start = start.tissue + start.lumen;
    for k in 1..=BALANCE_STEPS {
        transport.advance(k as f64 * DEFAULT_DT).unwrap();
        let residual = balance(&transport, start);
        assert!(residual.abs() <= 1e-12, "step {k}: balance {residual:e}");
    }
    let inflow: f64 = transport.boundary().unwrap().inflow.iter().sum();
    assert!(inflow > 0.0, "the bolus entered");
}

#[test]
fn the_front_through_a_tube_arrives_at_volume_over_flow_within_one_step() {
    let problem = tube(30.0, 1000.0);
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let volume: f64 = problem.graph.nodes.iter().map(|n| n.volume_um3).sum();
    let transit = volume / flow.root_flow[0];
    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = plan_of(&problem, &flow, &field, &VoxelOptions::default());
    let dt = transit / 20.0;
    let mut transport = cpu(on_one_thread(|| plan.with_step(dt)).unwrap());
    let outlet = problem.graph.terminals[0].node as usize;
    let mut curve = vec![(0.0, 0.0)];
    for n in 1..=40 {
        transport.advance(f64::from(n) * dt).unwrap();
        curve.push((transport.time(), transport.state().unwrap()[outlet]));
    }
    let n = (curve.iter().position(|&(_, c)| c >= 0.5)).expect("the outlet reaches 0.5");
    let ((t0, c0), (t1, c1)) = (curve[n - 1], curve[n]);
    let arrival = t0 + (0.5 - c0) / (c1 - c0) * (t1 - t0);
    eprintln!(
        "tube of 40 pieces in steps of V / Q / 20: V / Q {transit:.6e} s, arrival {arrival:.6e} s"
    );
    assert!(
        (arrival - transit).abs() <= dt,
        "arrival {arrival} s against V / Q {transit} s, the step {dt} s"
    );
}

#[test]
fn without_advection_the_sweep_is_forward_euler_diffusion() {
    let (problem, flow, mut field) = set_10_flow("trees");
    field.advection = false;
    let plan = plan_of(&problem, &flow, &field, &VoxelOptions::default());
    assert_eq!(plan.order().depth(), 1, "one wavefront");
    let couplings = couplings(&problem, &flow, &field, &plan);
    let plan = at_multiple(plan, 1.0);
    let dt = plan.dt();
    let u = random_state(plan.cells(), 13);
    let mut transport = cpu(plan.clone());
    transport.set_state(&u).unwrap();
    transport.advance(dt).unwrap();
    let next = transport.state().unwrap();
    let mut worst: f64 = 0.0;
    for (c, &s) in plan.storage().iter().enumerate() {
        let mut sum = 0.0;
        let mut scale = u[c];
        for k in couplings[c].iter().filter(|k| k.d > 0.0) {
            let Other::Cell(o) = k.other else {
                panic!("a boundary in the trees mode diffuses");
            };
            sum += k.d * (u[o] - u[c]);
            scale = scale.max(u[o]);
        }
        let expected = u[c] + dt / s * sum;
        worst = worst.max((next[c] - expected).abs() / scale);
    }
    eprintln!("set 10 trees without advection, one step of {dt:.4e} s: {worst:e} relative");
    assert!(worst <= 1e-15, "{worst:e}");

    // Without diffusion either, nothing changes a value: no step bound, every bit kept.
    field.diffusion = Coefficient::Constant(0.0);
    let plan = plan_of(&problem, &flow, &field, &VoxelOptions::default());
    assert_eq!(on_one_thread(|| plan.bound_dt()), f64::INFINITY);
    let mut transport = cpu(on_one_thread(|| plan.with_step(1.0)).unwrap());
    transport.set_state(&u).unwrap();
    transport.advance(10.0).unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert!(
        bits(&transport.state().unwrap()) == bits(&u),
        "a value changed"
    );
}

#[test]
fn a_voxel_without_open_faces_keeps_its_value() {
    // A box between bead faces whose centre voxel's six neighbours hold no tissue: the centre is
    // a cell without a face, of depth 0, and keeps its value while the field flows around it.
    let mut problem = box_with_bead_faces([7, 5, 5], 100.0, 1.0, 0.0);
    let grid = problem.grid;
    let centre = grid.index([3, 2, 2]);
    let [nx, ny, _] = grid.dims;
    let stride = [1, nx, nx * ny];
    for d in 0..3 {
        for w in [centre - stride[d], centre + stride[d]] {
            voxel::testing::set_lumen_samples(&mut problem.fractions, w, 64);
            for e in 0..3 {
                problem.face_g[e][w] = 0.0;
                if grid.ijk(w)[e] > 0 {
                    problem.face_g[e][w - stride[e]] = 0.0;
                }
            }
        }
    }
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let field = field(0.2, true, &["A_terminal", "P_terminal"], 1.0);
    let plan = plan_of(&problem, &flow, &field, &VoxelOptions::default());
    let cell = plan.cell_of_voxel(centre).expect("the centre is a cell");
    assert_eq!(plan.order().depth_of(cell), 0);
    for k in [1.0, 10.0] {
        let mut transport = cpu(at_multiple(plan.clone(), k));
        let dt = transport.dt();
        let mut u = vec![0.2; plan.cells()];
        u[cell] = 0.7;
        transport.set_state(&u).unwrap();
        transport.advance(10.0 * dt).unwrap();
        let state = transport.state().unwrap();
        assert_eq!(state[cell].to_bits(), 0.7f64.to_bits(), "{k} x");
        assert!(
            state.iter().any(|&x| x > 0.2),
            "{k} x: nothing flowed in around it"
        );
    }
}

#[test]
fn boundaries_take_their_value_by_the_sign_of_their_flow() {
    // The venous face (the last x) above the other, which is retagged portal: blood enters at
    // the venous bead, bringing 0 (a venous tag takes no inflow), and leaves into the portal
    // bead, its amount all outflow of `P_terminal` (advected and diffused away alike).
    let mut problem = box_with_bead_faces([12, 4, 4], 100.0, 0.0, 1.0);
    for tag in &mut problem.bead_tag {
        if *tag == 1 {
            *tag = 2;
        }
    }
    problem.bead_pa = [f64::NAN, f64::NAN, 0.0, 1.0];
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let field = field(0.5, true, &[], 0.0);
    let plan = plan_of(&problem, &flow, &field, &VoxelOptions::default());
    let tags: Vec<&str> = plan.boundaries().iter().map(|b| b.tag.as_str()).collect();
    assert_eq!(tags, ["A_terminal", "P_terminal", "V_terminal"]);
    let grid = problem.grid;
    let beside: Vec<usize> = (0..grid.len())
        .filter(|&v| grid.ijk(v)[0] == 10)
        .map(|v| plan.cell_of_voxel(v).unwrap())
        .collect();
    let bound = on_one_thread(|| plan.bound_dt());
    // The flow of 1 Pa over 12 voxels bounds 100 times the explicit limit out.
    let steps: Vec<f64> = (MULTIPLES.iter())
        .map(|k| k * explicit_limit(&plan))
        .filter(|&dt| dt <= bound)
        .chain([bound])
        .collect();
    eprintln!("steps {steps:?} s, the diffusion bound {bound} s");
    assert!(steps.len() >= 3, "{steps:?}");
    for dt in steps {
        let mut transport = cpu(on_one_thread(|| plan.clone().with_step(dt)).unwrap());
        let start = transport.amounts().unwrap().tissue;
        let mut last = 0.5;
        for n in 1..=20 {
            transport.advance(f64::from(n) * dt).unwrap();
            let state = transport.state().unwrap();
            let highest = beside.iter().map(|&c| state[c]).fold(0.0, f64::max);
            assert!(highest < last, "step {n} of {dt} s: {highest} after {last}");
            last = highest;
        }
        let totals = transport.boundary().unwrap();
        eprintln!(
            "{dt:.4e} s: beside the venous face at most {last:.4e} mM after 20 steps; inflow \
             {:?}, outflow {:?}",
            totals.inflow, totals.outflow
        );
        assert_eq!(totals.inflow, [0.0; 3], "{dt} s: nothing brought any in");
        assert!(
            totals.outflow[1] > 0.0,
            "{dt} s: nothing left into the portal bead"
        );
        assert_eq!((totals.outflow[0], totals.outflow[2]), (0.0, 0.0), "{dt} s");
        let residual = balance(&transport, start);
        assert!(residual.abs() <= 1e-12, "{dt} s: balance {residual:e}");
    }
}

#[test]
fn an_arterial_ball_voxel_above_its_node_feeds_the_node() {
    // R17's draining terminals: a ball voxel of an arterial or portal well at a pressure above
    // its node's flows into the node. The field 1 mM in that voxel alone, 0 elsewhere and at the
    // inflow: after one step the node holds what the voxel's blood (and whatever reached the
    // node's other upwind cells within the step) brought it. The calibrated study drains no
    // inflow terminal, so the test takes the perfusion before the calibration, which does.
    let (problem, flow, mut field) = set_10_recorded_flow_at("trees", 1000.0);
    field.initial = 0.0;
    for b in &mut field.boundaries {
        b.condition = Condition::Dirichlet { value: 0.0 };
    }
    let options = VoxelOptions::default();
    let plan = plan_of(&problem, &flow, &field, &options);
    let (well, voxel, q) = (problem.wells.wells().iter().enumerate())
        .filter(|(_, well)| {
            let tree = problem.graph.nodes[well.node as usize].tree;
            tree == TreeId::A || tree == TreeId::P
        })
        .find_map(|(w, well)| {
            let (voxels, flows) = flow.well_flows(&problem, w);
            (voxels.iter().zip(&flows))
                .find(|&(_, &q)| q < 0.0)
                .map(|(&v, &q)| (well, v as usize, q))
        })
        .expect("an arterial or portal ball voxel above its node");
    let node = plan.tissue_cells() + well.node as usize;
    let cell = plan.cell_of_voxel(voxel).unwrap();
    let couplings = couplings(&problem, &flow, &field, &plan);
    for k in MULTIPLES {
        let plan = at_multiple(plan.clone(), k);
        let dt = plan.dt();
        let mut u = vec![0.0; plan.cells()];
        u[cell] = 1.0;
        let mut transport = cpu(plan.clone());
        transport.set_state(&u).unwrap();
        transport.advance(dt).unwrap();
        let next = transport.state().unwrap();
        let (mut q_in, mut brought) = (0.0, 0.0);
        for c in couplings[node].iter().filter(|c| c.q > 0.0) {
            q_in += c.q;
            let Other::Cell(up) = c.other else {
                panic!("the node of a well takes no root's inflow");
            };
            brought += c.q * next[up];
        }
        let own = -q * next[cell];
        assert!(own > 0.0, "{k} x: the voxel brought nothing");
        let expected = dt * brought / (plan.storage()[node] + dt * q_in);
        let relative = (next[node] - expected).abs() / expected;
        eprintln!(
            "{k} x: the node {} of tree {:?} at {:.6e} mM, the voxel's share {:.4} of what came \
             in, {relative:e} relative",
            well.node,
            problem.graph.nodes[well.node as usize].tree,
            next[node],
            own / brought
        );
        assert!(
            relative <= 1e-15,
            "{k} x: {} against {expected}",
            next[node]
        );
    }
}

#[test]
fn the_well_links_of_set_10_trees_run_both_ways() {
    // Both signs of a well link's flow, which the order and the sweep take each their own way.
    let (problem, flow, _) = set_10_flow("trees");
    let (mut into, mut out) = (0, 0);
    for w in 0..problem.wells.wells().len() {
        let (_, flows) = flow.well_flows(&problem, w);
        into += flows.iter().filter(|&&q| q > 0.0).count();
        out += flows.iter().filter(|&&q| q < 0.0).count();
    }
    eprintln!("well links into the tissue {into}, into the nodes {out}");
    assert!(into > 0 && out > 0, "{into} and {out}");
}

#[test]
fn a_step_above_the_diffusion_bound_is_refused_naming_the_bound() {
    let (problem, flow, field) = set_10_flow("beads");
    let plan = plan_of(&problem, &flow, &field, &VoxelOptions::default());
    let bound = on_one_thread(|| plan.bound_dt());
    assert!(bound.is_finite() && bound > 0.0, "{bound}");
    let error = on_one_thread(|| plan.clone().with_step(1.01 * bound)).unwrap_err();
    let message = error.to_string();
    eprintln!("{message}");
    let VoxelError::Step {
        field: id,
        dt,
        bound: named,
        voxel,
    } = &error
    else {
        panic!("not a step error: {error}");
    };
    assert_eq!((id.as_str(), *dt, *named), ("ged", 1.01 * bound, bound));
    // The voxel named is a cell whose own bound is the plan's.
    let cell = plan
        .cell_of_voxel(problem.grid.index(*voxel))
        .expect("the voxel is a cell");
    let diffusive = on_one_thread(|| plan.diffusive_conductances());
    let own = DIFFUSION_SAFETY * plan.storage()[cell] / diffusive[cell];
    assert_eq!(own, bound);
    assert!(message.contains(&bound.to_string()), "{message}");
    assert!(message.contains(&format!("{voxel:?}")), "{message}");
    assert!(on_one_thread(|| plan.with_step(bound)).is_ok());
}

#[test]
fn a_thin_tissue_voxel_between_full_ones_bounds_the_step() {
    // Its six faces' harmonic means are `2 t / (1 + t)` of its tissue `t`: `sum D / S = 12 d /
    // (h^2 (1 + t))`, near twice a full voxel's, the worst a partial voxel gets: the least tissue
    // of a voxel, 1/64, a sample of its 64.
    let h = 100.0;
    let grid = Grid::new([[0.0; 3], [3.0 * h; 3]], h).unwrap();
    let mut fractions = Fractions::new(&grid, &[], &[], false);
    voxel::testing::set_lumen_samples(&mut fractions, grid.index([1, 1, 1]), 63);
    let problem = PerfusionProblem {
        grid,
        face_g: std::array::from_fn(|_| vec![0.0; grid.len()]),
        bead_pa: [f64::NAN; 4],
        bead_tag: Vec::new(),
        wells: Default::default(),
        graph: common::empty_graph(),
        root_pa: Vec::new(),
        fractions,
        phase: Phase::Blood,
        volume_source: None,
        bile: None,
    };
    let n = grid.len();
    let flow = PerfusionSolution {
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
        volume_source: None,
        well_links: None,
    };
    let field = field(0.0, false, &[], 0.0);
    let plan = plan_of(&problem, &flow, &field, &VoxelOptions::default());
    let expected = 0.45 * h * h * (1.0 + 1.0 / 64.0) / (12.0 * 300.0);
    let bound = on_one_thread(|| plan.bound_dt());
    eprintln!("the bound {bound} s, expected {expected} s");
    assert!(((bound - expected) / expected).abs() <= 1e-9, "{bound}");
}

#[test]
fn the_sweep_is_bitwise_alike_on_one_and_four_threads() {
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow(mode);
        let plan = plan_of(&problem, &flow, &field, &bolus(mode).options());
        let plan = at_multiple(plan, 10.0);
        let dt = plan.dt();
        // Wavefronts of hundreds of cells: their blocks of 64 run on all four threads.
        let largest = plan.order().largest_wavefront();
        eprintln!("set 10 {mode}: the largest wavefront {largest} cells");
        assert!(
            largest > 500,
            "{mode}: the largest wavefront {largest} cells"
        );
        let run = |threads: usize| {
            let mut transport = Transport::new(plan.clone(), threads).unwrap();
            transport.advance(50.0 * dt).unwrap();
            let totals = transport.boundary().unwrap();
            let amounts = transport.amounts().unwrap();
            let mut bits: Vec<u64> = (transport.state().unwrap().iter())
                .map(|u| u.to_bits())
                .collect();
            bits.extend((totals.inflow.iter().chain(&totals.outflow)).map(|x| x.to_bits()));
            bits.extend([amounts.tissue, amounts.lumen, totals.continuity].map(f64::to_bits));
            bits
        };
        assert!(
            run(1) == run(4),
            "{mode}: the states differ on one and four threads"
        );
    }
}

/// The plan of set 10 trees at 1000 um with the bolus at 10 times the explicit limit, and its
/// transport on one thread.
fn set_10_trees_bolus() -> (TransportPlan, Transport) {
    let (problem, flow, field) = set_10_flow("trees");
    let plan = at_multiple(
        plan_of(&problem, &flow, &field, &bolus("trees").options()),
        10.0,
    );
    let transport = Transport::new(plan.clone(), 1).unwrap();
    (plan, transport)
}

/// The bits of each part's running sum and compensation.
fn part_bits(parts: &[Neumaier]) -> Vec<(u64, u64)> {
    (parts.iter())
        .map(|p| {
            let (sum, compensation) = p.parts();
            (sum.to_bits(), compensation.to_bits())
        })
        .collect()
}

#[test]
fn the_amounts_are_brick_sums_of_the_state() {
    // The tissue's `S_c u_c` per fixed brick of the grid and the nodes' per chunk of 4096 nodes,
    // each part's running sum and compensation the bits of `brick_sum` and `chunk_sum`, and the
    // amounts the parts combined in the fixed tree: the shape that does not depend on a
    // partition.
    let (plan, mut transport) = set_10_trees_bolus();
    transport.advance(20.0 * plan.dt()).unwrap();
    let u = transport.state().unwrap();
    let (storage, tissue) = (plan.storage(), plan.tissue_cells());
    let nodes = plan.cells() - tissue;
    assert!(nodes > 0, "set 10 trees has nodes");
    let dims = plan.sizes().dims;
    let amount = |c: usize| storage[c] * u[c];
    let mut want: Vec<Neumaier> = (0..brick_count(dims) as u64)
        .map(|b| brick_sum(dims, b, |v| plan.cell_of_voxel(v as usize).map(amount)))
        .collect();
    let bricks = want.len();
    want.extend(
        (0..chunks(nodes)).map(|k| chunk_sum::<Neumaier>(nodes, k, |n| amount(tissue + n))),
    );
    let parts = sweep_parts(&transport).unwrap();
    assert_eq!(part_bits(&parts.amounts), part_bits(&want));
    let (blood, lumen) = want.split_at(bricks);
    let amounts = transport.amounts().unwrap();
    let (blood, lumen) = (tree_combine(blood).value(), tree_combine(lumen).value());
    assert_eq!(
        amounts.tissue.to_bits(),
        blood.to_bits(),
        "{} {blood}",
        amounts.tissue
    );
    assert_eq!(
        amounts.lumen.to_bits(),
        lumen.to_bits(),
        "{} {lumen}",
        amounts.lumen
    );
}

#[test]
fn the_continuity_is_brick_sums_over_the_steps() {
    // Per fixed brick of the grid and per chunk of 4096 nodes a compensated sum over the steps of
    // the step's `h d_c u_c'` summed in the brick's shape, the bricks then the chunks combined
    // in the fixed tree.
    let (plan, mut transport) = set_10_trees_bolus();
    let (d, tissue, dt) = (plan.continuity(), plan.tissue_cells(), plan.dt());
    let nodes = plan.cells() - tissue;
    let dims = plan.sizes().dims;
    let grid_bricks = brick_count(dims);
    let mut sums = vec![Neumaier::default(); grid_bricks + chunks(nodes)];
    for _ in 0..20 {
        // One step to `end`, of the length the transport takes (`steps_to`).
        let t = transport.time();
        let end = t + dt;
        let h = (end - t).min(dt);
        transport.advance(end).unwrap();
        let u = transport.state().unwrap();
        let (bricks, chunks) = sums.split_at_mut(grid_bricks);
        for (b, sum) in bricks.iter_mut().enumerate() {
            sum.merge(brick_sum(dims, b as u64, |v| {
                (plan.cell_of_voxel(v as usize)).map(|c| h * d[c] * u[c])
            }));
        }
        for (k, sum) in chunks.iter_mut().enumerate() {
            let c = |n: usize| tissue + n;
            sum.merge(chunk_sum(nodes, k, |n| h * d[c(n)] * u[c(n)]));
        }
    }
    let parts = sweep_parts(&transport).unwrap();
    assert_eq!(part_bits(&parts.continuity), part_bits(&sums));
    let want = tree_combine(&sums).value();
    let got = transport.boundary().unwrap().continuity;
    assert_ne!(want, 0.0, "set 10 trees has a continuity residual");
    assert_eq!(got.to_bits(), want.to_bits(), "{got} {want}");
}

/// The hashes ([`fnv1a`]) of the states of set 10 trees and beads at 1000 um after 40 steps of
/// the bolus at [`DEFAULT_DT`] on one thread in double
/// (`without_sources_the_sweep_keeps_its_bits`): recorded before the sweep took volume sources,
/// which a perfusion without them must not change by a bit. The trees' re-pinned on main with
/// #58 (`0x48b6_56b9_508d_7472` before), whose partition-independent sums move the trees' bits and
/// keep the beads', and again on the calibrated perfusion of #57 (`0x7f24_4321_0af0_7f6e`
/// before): the sweep without the sources, on #58 and that perfusion, gives the same hashes.
/// The trees' re-pinned when the biliary tree's lumen was carved from the tissue
/// (`0x2f70_e48d_2a88_0ea0` before); the beads carve no lumen and keep theirs. The trees'
/// re-pinned when a tissue cell's sums took its well links first, for the trees apart
/// (`0xae7b_ebf9_c3ee_7728` before, the state moved by at most 3.3e-16 mM); the beads have no
/// well links and keep theirs.
const SWEEP_TREES_1000_BITS: u64 = 0x4f62_ce1e_6833_f15b;
/// See [`SWEEP_TREES_1000_BITS`].
const SWEEP_BEADS_1000_BITS: u64 = 0x9ce3_bcaf_651c_f8fa;

#[test]
fn without_sources_the_sweep_keeps_its_bits() {
    for (mode, pin) in [
        ("trees", SWEEP_TREES_1000_BITS),
        ("beads", SWEEP_BEADS_1000_BITS),
    ] {
        let (problem, flow, field) = set_10_flow(mode);
        assert_eq!(
            flow.volume_source, None,
            "{mode}: a perfusion without sources"
        );
        let plan = plan_of(&problem, &flow, &field, &bolus(mode).options());
        let plan = on_one_thread(|| plan.with_step(DEFAULT_DT)).unwrap();
        let mut transport = cpu(plan);
        transport.advance(40.0 * DEFAULT_DT).unwrap();
        assert_eq!(transport.steps(), 40);
        let hash = fnv1a(0xcbf2_9ce4_8422_2325, &transport.state().unwrap());
        eprintln!("set 10 {mode} at 1000 um, 40 steps of the bolus: state hash {hash:#018x}");
        assert_eq!(hash, pin, "{mode}: state hash {hash:#018x}");
    }
}

/// The steady state of a channel of 20 voxels with the volume source `rate` per s on each voxel
/// and the inflow at 1 mM, without diffusion: after 200 times the channel's transit `n S / q0`,
/// in steps of a voxel's own `S / q0`, the voxel `i` holds `q0 / (q0 + (i + 1) rate h^3)` mM to
/// 1e-12 relative, the in-flow's concentration over the out-flow's volume.
fn assert_the_steady_channel(rate: f64) {
    let (n, q0) = (20, 1e4);
    let (problem, flow) = source_channel(n, q0, rate);
    let plan = plan_of(
        &problem,
        &flow,
        &channel_field(0.0),
        &VoxelOptions::default(),
    );
    let dt = plan.storage()[0] / q0;
    let mut transport = cpu(on_one_thread(|| plan.with_step(dt)).unwrap());
    transport.advance((200 * n) as f64 * dt).unwrap();
    assert_eq!(transport.steps(), 200 * n as u64);
    let state = transport.state().unwrap();
    let volume = CHANNEL_UM.powi(3);
    let worst = (state.iter().enumerate())
        .map(|(i, &u)| {
            let expected = q0 / (q0 + (i + 1) as f64 * rate * volume);
            ((u - expected) / expected).abs()
        })
        .fold(0.0, f64::max);
    eprintln!(
        "a channel of {n} voxels, the source {rate} per s: the last voxel {:.12} mM, the worst \
         error {worst:.3e} relative",
        state[n - 1]
    );
    assert!(worst <= 1e-12, "the source {rate} per s: error {worst:e}");
}

#[test]
fn agent_free_water_dilutes_a_steady_channel_by_its_flow() {
    assert_the_steady_channel(4.8e-6);
}

#[test]
fn a_sink_concentrates_a_steady_channel_by_its_flow() {
    assert_the_steady_channel(-4.8e-6);
}

#[test]
fn mass_balance_closes_with_sources_to_1e_12_at_any_step() {
    // A diffusing channel of 20 voxels whose flows carry a secretion or a sink of 2 % of a
    // voxel's volume per s (the flow out of the last 1.4 or 0.6 times that into the first), from
    // a random state: the balance closes, and the flows carry the sources, so the continuity
    // residual and its amount are rounding.
    for rate in [0.02, -0.02] {
        let (problem, flow) = source_channel(20, 1e6, rate);
        let plan = plan_of(
            &problem,
            &flow,
            &channel_field(300.0),
            &VoxelOptions::default(),
        );
        let drift = plan.continuity_rate();
        assert!(
            drift <= 1e-12,
            "the source {rate} per s: continuity {drift:e} per s"
        );
        for k in MULTIPLES {
            let mut transport = cpu(at_multiple(plan.clone(), k));
            transport
                .set_state(&random_state(plan.cells(), 13))
                .unwrap();
            let dt = transport.dt();
            let start = transport.amounts().unwrap();
            let start = start.tissue + start.lumen;
            transport.advance(50.0 * dt).unwrap();
            let residual = balance(&transport, start);
            let totals = transport.boundary().unwrap();
            let inflow: f64 = totals.inflow.iter().sum();
            let continuity = totals.continuity / (start + inflow);
            eprintln!(
                "a channel with the source {rate} per s, {k} x the explicit limit, 50 steps of \
                 {dt:.4e} s: inflow {inflow:.6e}, outflow {:.6e} mM um^3, continuity \
                 {continuity:.3e}, balance {residual:.3e}",
                totals.outflow.iter().sum::<f64>()
            );
            assert!(
                residual.abs() <= 1e-12,
                "the source {rate} per s, {k} x: balance {residual:e}"
            );
            assert!(
                continuity.abs() <= 1e-12,
                "the source {rate} per s, {k} x: continuity {continuity:e}"
            );
        }
    }
}

#[test]
fn a_zero_source_keeps_the_bits_of_none() {
    let (problem, zero) = source_channel(20, 1e4, 0.0);
    let none = PerfusionSolution {
        volume_source: None,
        ..zero.clone()
    };
    let run = |flow: &PerfusionSolution| {
        let plan = plan_of(
            &problem,
            flow,
            &channel_field(300.0),
            &VoxelOptions::default(),
        );
        let plan = on_one_thread(|| plan.with_step(5.0)).unwrap();
        let mut transport = cpu(plan);
        transport
            .set_state(&random_state(transport.cells(), 17))
            .unwrap();
        transport.advance(100.0).unwrap();
        let totals = transport.boundary().unwrap();
        let mut bits: Vec<u64> = (transport.state().unwrap().iter())
            .map(|u| u.to_bits())
            .collect();
        bits.extend((totals.inflow.iter().chain(&totals.outflow)).map(|x| x.to_bits()));
        bits.push(totals.continuity.to_bits());
        bits
    };
    assert!(
        run(&zero) == run(&none),
        "a source of 0 changes the bits of the sweep"
    );
}

#[test]
fn a_cell_whose_sink_exceeds_its_inflow_is_refused_naming_the_voxel() {
    // No flow carries a sink of 0.2 of a voxel's volume per s, 2e5 um^3/s: at 1 s each cell's
    // `S + dt q_out` is 1.5e5 - 2e5 um^3, below 0.
    let (problem, mut flow) = source_channel(3, 0.0, 0.0);
    flow.volume_source = Some(VolumeSource {
        rate_per_s: -0.2,
        voxels: None,
    });
    let plan = plan_of(
        &problem,
        &flow,
        &channel_field(300.0),
        &VoxelOptions::default(),
    );
    assert_eq!(plan.storage()[0], 1.5e5);
    let error = on_one_thread(|| plan.clone().with_step(1.0)).unwrap_err();
    let message = error.to_string();
    eprintln!("{message}");
    assert!(matches!(error, VoxelError::Contract(_)), "{message}");
    assert!(
        message.contains(
            "the cell of voxel [1, 0, 0]: its in-flow 0 um^3/s cannot carry its sink -200000 \
             um^3/s at the step 1 s"
        ),
        "{message}"
    );
    // At 0.5 s `S + dt q_out` is 5e4 um^3: the step is taken, the cells concentrate their agent
    // and stay positive, and the balance closes with the sink the flows do not carry in the
    // continuity's amount.
    let mut transport = cpu(on_one_thread(|| plan.with_step(0.5)).unwrap());
    transport.set_state(&[0.5; 3]).unwrap();
    let start = transport.amounts().unwrap().tissue;
    transport.advance(2.0).unwrap();
    let state = transport.state().unwrap();
    assert!(state.iter().all(|&u| u > 0.5), "{state:?}");
    let residual = balance(&transport, start);
    assert!(residual.abs() <= 1e-12, "balance {residual:e}");
}

#[test]
fn a_volume_source_whose_bits_do_not_cover_the_voxels_is_refused() {
    // A channel of 70 voxels and 2 beads needs 2 words of bits; one would turn the source off
    // past the 64th voxel without a word.
    let (problem, mut flow) = source_channel(70, 1e4, 4.8e-6);
    flow.volume_source = Some(VolumeSource {
        rate_per_s: 4.8e-6,
        voxels: Some(vec![u64::MAX].into()),
    });
    let field = channel_field(0.0);
    let options = VoxelOptions::default();
    let error = on_one_thread(|| TransportPlan::new(&problem, &flow, &field, &options))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "has bits for 64 voxels in its words of 64, the problem's 72 voxels need 2 words"
        ),
        "{error}"
    );
    flow.volume_source = Some(VolumeSource {
        rate_per_s: 4.8e-6,
        voxels: Some(vec![u64::MAX; 2].into()),
    });
    let plan = plan_of(&problem, &flow, &field, &options);
    assert!(
        plan.source().iter().all(|&q| q == 4.8e-6 * 1e6),
        "{:?}",
        plan.source()
    );
}
