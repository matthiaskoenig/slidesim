//! The bile's pressure solve on the CPU: the secretion of the tissue drained through the biliary
//! tree B to its root, the blood losing the water the bile gains, and the tissue that does not
//! reach both a ball of a terminal of B and one of A, P or V left out of both.

use std::collections::BTreeMap;
use std::sync::Arc;

use contracts::{Bile, FieldSpec, Phase, Precision, VoxelOptions, VoxelSweepOrder};
use vessels::{TreeId, VesselTrees};
use voxel::PerfusionProblem;
use voxel::bile::{self, Phases, secreting};
use voxel::partition::Axis;
use voxel::perfusion::{PerfusionSolution, VolumeSource};
use voxel::run::{DeviceChoice, RunOptions, run};
use voxel::store::RESULT_STORE;
use voxel::transport::{Transport, TransportPlan, check_step};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

mod common;

use common::bile::{
    ONE, bile_field, bile_study, on_threads, root_flow, set_10_bile, set_10_phases, solve,
};
use common::sweep::{cut, results};
use common::transport::balance;

/// Whether the bit of voxel `v` is set in `bits` (a bit per voxel, `v % 64` of word `v / 64`).
fn bit(bits: &[u64], v: usize) -> bool {
    (bits[v / 64] >> (v % 64)) & 1 == 1
}

/// The tissue volume in um^3 of the voxels of `problem` for which `of` holds, summed in the
/// order of the voxels.
fn tissue_um3(problem: &PerfusionProblem, of: impl Fn(usize) -> bool) -> f64 {
    let volume = problem.grid.voxel_um.powi(3);
    (problem.fractions.tissue_values().iter().enumerate())
        .filter(|&(v, &t)| t > 0.0 && of(v))
        .map(|(_, &t)| f64::from(t) * volume)
        .sum()
}

/// `|a - b| <= rel |b|`, else a failure naming `what`.
fn assert_close(a: f64, b: f64, rel: f64, what: &str) {
    assert!(
        (a - b).abs() <= rel * b.abs(),
        "{what}: {a:e} against {b:e}, relative {:e}",
        (a - b).abs() / b.abs()
    );
}

#[test]
fn the_bile_root_drains_what_the_tissue_secretes() {
    let (_, _, bile, _) = set_10_bile(1000.0);
    let s = bile.secretion_per_s;
    let phases = set_10_phases(1000.0, s);
    let problem = &phases.bile;
    assert_eq!(problem.phase, Phase::Bile);
    assert!(
        problem
            .fractions
            .shares_samples_with(&phases.blood.fractions)
    );
    assert!(problem.graph.nodes.iter().all(|n| n.tree == TreeId::B));
    assert_eq!(problem.root_pa, vec![bile.root_pressure_pa]);
    let source = VolumeSource {
        rate_per_s: s,
        voxels: Some(Arc::clone(&phases.secreting.voxels)),
    };
    assert_eq!(problem.volume_source, Some(source.clone()));

    let solution = solve("bile, set 10 at 1000 um", problem, &ONE, Precision::Double);
    assert_eq!(solution.volume_source, Some(source));
    let secreting = &phases.secreting.voxels;
    let secreted = s * tissue_um3(problem, |v| bit(secreting, v));
    assert!(secreted > 0.0);
    let drained = -root_flow(problem, &solution, "B");
    eprintln!("secreted {secreted:e} um^3/s, drained at B's root {drained:e} um^3/s");
    assert_close(drained, secreted, 1e-9, "the outflow at B's root");
}

#[test]
fn bile_pressures_above_the_root_scale_with_the_secretion() {
    let (_, _, bile, _) = set_10_bile(1000.0);
    let s = bile.secretion_per_s;
    let root = bile.root_pressure_pa;
    let once = set_10_phases(1000.0, s);
    let twice = set_10_phases(1000.0, 2.0 * s);
    let p1 = solve("bile at s", &once.bile, &ONE, Precision::Double);
    let p2 = solve("bile at 2 s", &twice.bile, &ONE, Precision::Double);
    let mut highest = 0.0f64;
    for (v, (&a, &b)) in p1.tissue_pa.iter().zip(p2.tissue_pa.iter()).enumerate() {
        assert_eq!(a.is_nan(), b.is_nan(), "voxel {v}: {a} {b}");
        if a.is_nan() {
            continue;
        }
        let (above, doubled) = (a - root, b - root);
        assert!(above > 0.0, "voxel {v}: {a} Pa, the root {root} Pa");
        assert_close(doubled, 2.0 * above, 1e-9, &format!("voxel {v}"));
        highest = highest.max(a);
    }
    for (n, (&a, &b)) in p1.node_pa.iter().zip(&p2.node_pa).enumerate() {
        assert_close(b - root, 2.0 * (a - root), 1e-9, &format!("node {n}"));
    }
    eprintln!("the highest bile pressure at s: {highest} Pa");
}

#[test]
fn the_calibrated_k_gives_a_highest_bile_pressure_near_2_kpa() {
    // Set 10 at 400 um with the bile's defaults, the permeability the calibrated default
    // (contracts::BILE_K_UM2, the value of set 10 at 100 um): the highest bile pressure of a
    // tissue voxel, as the run's summary reports it, near the target of 2 kPa (2001.2 Pa at 400
    // um, docs/methods/voxel/perfusion.md).
    let (spec, perfusion, _, raw) = set_10_bile(400.0);
    let bile: Bile = serde_json::from_value(serde_json::json!({})).unwrap();
    assert_eq!(bile.k, contracts::BILE_K_UM2);
    let phases = on_threads(1, || bile::assemble(&spec, &perfusion, &bile, &raw)).unwrap();
    let solution = solve(
        "bile at the calibrated k, set 10 at 400 um",
        &phases.bile,
        &ONE,
        Precision::Double,
    );
    let highest = (solution.tissue_pa.iter())
        .filter(|p| !p.is_nan())
        .fold(f64::NEG_INFINITY, |m, &p| m.max(p));
    eprintln!(
        "the highest bile pressure at k {} um^2: {highest} Pa",
        bile.k
    );
    assert_close(highest, 2000.0, 0.1, "the highest bile pressure");
}

#[test]
fn arterial_and_portal_inflow_equal_venous_and_biliary_outflow() {
    let (_, _, bile, _) = set_10_bile(1000.0);
    let phases = set_10_phases(1000.0, bile.secretion_per_s);
    assert_eq!(phases.blood.phase, Phase::Blood);
    let sink = VolumeSource {
        rate_per_s: -bile.secretion_per_s,
        voxels: Some(Arc::clone(&phases.secreting.voxels)),
    };
    assert_eq!(phases.blood.volume_source, Some(sink.clone()));
    let blood = solve(
        "blood with its sink",
        &phases.blood,
        &ONE,
        Precision::Double,
    );
    assert_eq!(blood.volume_source, Some(sink));
    let bile_flow = solve("bile", &phases.bile, &ONE, Precision::Double);
    let v = -root_flow(&phases.blood, &blood, "V");
    let b = -root_flow(&phases.bile, &bile_flow, "B");
    assert!(b > 0.0 && v > 0.0);
    assert_fluid_balance(&phases.blood, &blood, &phases.bile, &bile_flow);
}

/// Asserts `A + P = V + B` of the blood's problem `blood` solved to `blood_flow` and the bile's
/// `bile` solved to `bile_flow`: `|A + P - V - B| / (A + P)` within the sum of the two solves'
/// imbalance tolerances relative to A + P: the blood's, and the bile's, relative to its inflow
/// (the secretion, `B` within its tolerance), times `B / (A + P)`.
fn assert_fluid_balance(
    blood: &PerfusionProblem,
    blood_flow: &PerfusionSolution,
    bile: &PerfusionProblem,
    bile_flow: &PerfusionSolution,
) {
    let a = root_flow(blood, blood_flow, "A");
    let p = root_flow(blood, blood_flow, "P");
    let v = -root_flow(blood, blood_flow, "V");
    let b = -root_flow(bile, bile_flow, "B");
    let residual = (a + p - v - b) / (a + p);
    let bound = blood_flow.imbalance_tolerance + bile_flow.imbalance_tolerance * b / (a + p);
    eprintln!("A {a:e}, P {p:e}, V {v:e}, B {b:e} um^3/s: residual {residual:e}, bound {bound:e}");
    assert!(residual.abs() <= bound, "{residual:e} against {bound:e}");
}

/// The axis and the side of a plane of faces of `problem` beyond which lies tissue but no voxel
/// of a ball of a terminal (a link of a well): `(axis, layer, above)` for the faces between the
/// layers `layer - 1` and `layer` along `axis`, the side beyond them that of the layers from
/// `layer` up where `above`, else of those below `layer`.
fn plane_without_balls(problem: &PerfusionProblem) -> (usize, usize, bool) {
    let grid = &problem.grid;
    let tissue = &problem.fractions;
    let mut lowest = grid.dims;
    let mut highest = [0; 3];
    for w in 0..problem.wells.len() {
        problem.wells.for_each_link(w, tissue, |v, _| {
            let ijk = grid.ijk(v);
            for d in 0..3 {
                lowest[d] = lowest[d].min(ijk[d]);
                highest[d] = highest[d].max(ijk[d]);
            }
        });
    }
    (0..3)
        .flat_map(|d| [(d, highest[d] + 1, true), (d, lowest[d], false)])
        .find(|&(d, layer, above)| {
            let beyond = if above {
                layer < grid.dims[d]
            } else {
                layer > 0
            };
            beyond
                && (0..grid.len())
                    .any(|v| tissue.tissue(v) > 0.0 && (grid.ijk(v)[d] >= layer) == above)
        })
        .expect("a side of a plane without a voxel of a ball")
}

/// Closes the faces of `problem` between the layers `layer - 1` and `layer` along `axis`.
fn close_plane(problem: &mut PerfusionProblem, axis: usize, layer: usize) {
    let grid = problem.grid;
    for (v, g) in problem.face_g[axis].iter_mut().enumerate() {
        if grid.ijk(v)[axis] + 1 == layer {
            *g = 0.0;
        }
    }
}

#[test]
fn a_tissue_component_without_a_biliary_ball_secretes_nothing() {
    let (spec, perfusion, bile, raw) = set_10_bile(1000.0);
    let s = bile.secretion_per_s;
    let blood = PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap();
    let mut problem = PerfusionProblem::assemble_bile(&spec, &bile, &raw, &blood).unwrap();
    let grid = problem.grid;
    let whole = secreting(&blood, &problem);
    assert_eq!(
        whole.dry_tissue_um3, 0.0,
        "set 10 at 1000 um is one component"
    );

    // The faces across the plane closed: the side beyond it holds tissue but no ball.
    let (axis, layer, above) = plane_without_balls(&problem);
    close_plane(&mut problem, axis, layer);
    let beyond = |v: usize| (grid.ijk(v)[axis] >= layer) == above;
    let cut = secreting(&blood, &problem);
    for v in 0..grid.len() {
        let wet = problem.fractions.tissue(v) > 0.0 && !beyond(v);
        assert_eq!(bit(&cut.voxels, v), wet, "voxel {v}");
    }
    let dry = tissue_um3(&problem, beyond);
    eprintln!("cut along axis {axis} at layer {layer}: {dry:e} um^3 of tissue dry");
    assert!(dry > 0.0);
    assert_close(cut.dry_tissue_um3, dry, 1e-12, "the dry tissue");

    let bile_problem = problem.with_secretion(&cut, s);
    let blood_problem = blood.with_secretion(&cut, s);
    let volume = grid.voxel_um.powi(3);
    for v in (0..grid.len()).filter(|&v| beyond(v)) {
        for (d, faces) in bile_problem.face_g.iter().enumerate() {
            assert_eq!(faces[v], 0.0, "voxel {v}, axis {d}");
        }
        let sink = blood_problem.volume_source.as_ref().unwrap();
        assert_eq!(
            sink.at(v, bile_problem.fractions.tissue(v), volume),
            0.0,
            "voxel {v}"
        );
    }
    let bile_flow = solve("bile, cut", &bile_problem, &ONE, Precision::Double);
    for (v, p) in bile_flow.tissue_pa.iter().enumerate() {
        assert_eq!(
            p.is_nan(),
            bile_problem.fractions.tissue(v) == 0.0 || beyond(v),
            "voxel {v}: {p}"
        );
    }
    let blood_flow = solve("blood, cut", &blood_problem, &ONE, Precision::Double);
    let secreted = s * tissue_um3(&blood_problem, |v| !beyond(v));
    let drained = -root_flow(&bile_problem, &bile_flow, "B");
    assert_close(drained, secreted, 1e-9, "the outflow at B's root");
    let a = root_flow(&blood_problem, &blood_flow, "A");
    let p = root_flow(&blood_problem, &blood_flow, "P");
    let v = -root_flow(&blood_problem, &blood_flow, "V");
    assert_close(
        a + p - v,
        secreted,
        1e-9 * (a + p) / secreted,
        "the blood's loss",
    );
}

/// Whether each voxel of `problem`'s grid is a link of a well of `problem` (a voxel of the ball
/// of one of its terminals).
fn links(problem: &PerfusionProblem) -> Vec<bool> {
    let mut linked = vec![false; problem.grid.len()];
    for w in 0..problem.wells.len() {
        (problem.wells).for_each_link(w, &problem.fractions, |v, _| linked[v] = true);
    }
    linked
}

/// A box of voxels `(lowest, highest)` (inclusive) around a voxel of a ball of `bile`'s (a
/// terminal of B) which is of no ball of `blood`'s (a terminal of A, P or V), grown a layer at a
/// time while no voxel of a ball of `blood`'s enters it: it holds balls of B alone.
fn box_with_biliary_balls_alone(
    blood: &PerfusionProblem,
    bile: &PerfusionProblem,
) -> ([usize; 3], [usize; 3]) {
    let grid = &blood.grid;
    let (of_blood, of_bile) = (links(blood), links(bile));
    let seed = (0..grid.len())
        .find(|&v| of_bile[v] && !of_blood[v])
        .expect("a voxel of a ball of B alone");
    let (mut lowest, mut highest) = (grid.ijk(seed), grid.ijk(seed));
    let clear = |lowest: [usize; 3], highest: [usize; 3]| {
        (0..grid.len()).all(|v| {
            let ijk = grid.ijk(v);
            !(0..3).all(|d| lowest[d] <= ijk[d] && ijk[d] <= highest[d]) || !of_blood[v]
        })
    };
    let mut grown = true;
    while grown {
        grown = false;
        for d in 0..3 {
            if lowest[d] > 0 {
                let mut lower = lowest;
                lower[d] -= 1;
                if clear(lower, highest) {
                    lowest = lower;
                    grown = true;
                }
            }
            if highest[d] + 1 < grid.dims[d] {
                let mut higher = highest;
                higher[d] += 1;
                if clear(lowest, higher) {
                    highest = higher;
                    grown = true;
                }
            }
        }
    }
    (lowest, highest)
}

/// Closes the faces of `problem` across the surface of the box `(lowest, highest)` of voxels.
fn close_box(problem: &mut PerfusionProblem, (lowest, highest): ([usize; 3], [usize; 3])) {
    let grid = problem.grid;
    let inside = |ijk: [usize; 3]| (0..3).all(|d| lowest[d] <= ijk[d] && ijk[d] <= highest[d]);
    for (d, faces) in problem.face_g.iter_mut().enumerate() {
        for (v, g) in faces.iter_mut().enumerate() {
            let ijk = grid.ijk(v);
            if ijk[d] + 1 < grid.dims[d] {
                let mut next = ijk;
                next[d] += 1;
                if inside(ijk) != inside(next) {
                    *g = 0.0;
                }
            }
        }
    }
}

#[test]
fn tissue_the_blood_does_not_reach_secretes_nothing() {
    // Water is secreted where the blood brings it: tissue that reaches a ball of B but no ball
    // of A, P or V through the blood's open faces is dry in both phases.
    let (spec, perfusion, bile, raw) = set_10_bile(1000.0);
    let s = bile.secretion_per_s;
    let mut blood = PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap();
    let problem = PerfusionProblem::assemble_bile(&spec, &bile, &raw, &blood).unwrap();
    let grid = problem.grid;
    let (lowest, highest) = box_with_biliary_balls_alone(&blood, &problem);
    close_box(&mut blood, (lowest, highest));
    let beyond = |v: usize| {
        let ijk = grid.ijk(v);
        (0..3).all(|d| lowest[d] <= ijk[d] && ijk[d] <= highest[d])
    };
    let cut = secreting(&blood, &problem);
    for v in 0..grid.len() {
        let wet = problem.fractions.tissue(v) > 0.0 && !beyond(v);
        assert_eq!(bit(&cut.voxels, v), wet, "voxel {v}");
    }
    let dry = tissue_um3(&problem, beyond);
    eprintln!("the blood cut around {lowest:?}..={highest:?}: {dry:e} um^3 of tissue dry");
    assert!(dry > 0.0);
    assert_close(cut.dry_tissue_um3, dry, 1e-12, "the dry tissue");

    let bile_problem = problem.with_secretion(&cut, s);
    let blood_problem = blood.with_secretion(&cut, s);
    let blood_flow = solve("blood, cut", &blood_problem, &ONE, Precision::Double);
    let bile_flow = solve("bile, blood cut", &bile_problem, &ONE, Precision::Double);
    // Inside the box the bile's pressure is an unknown at B's balls alone, with no source.
    let of_bile = links(&bile_problem);
    for (v, p) in bile_flow.tissue_pa.iter().enumerate() {
        let unknown = bile_problem.fractions.tissue(v) > 0.0 && (!beyond(v) || of_bile[v]);
        assert_eq!(!p.is_nan(), unknown, "voxel {v}: {p}");
    }
    let secreted = s * tissue_um3(&bile_problem, |v| !beyond(v));
    let drained = -root_flow(&bile_problem, &bile_flow, "B");
    assert_close(drained, secreted, 1e-9, "the outflow at B's root");
    assert_fluid_balance(&blood_problem, &blood_flow, &bile_problem, &bile_flow);
}

/// Closes the six faces of voxel `v` of `problem`.
fn close_voxel(problem: &mut PerfusionProblem, v: usize) {
    let grid = problem.grid;
    let ijk = grid.ijk(v);
    let stride = [1, grid.dims[0], grid.dims[0] * grid.dims[1]];
    for (d, faces) in problem.face_g.iter_mut().enumerate() {
        faces[v] = 0.0;
        if ijk[d] > 0 {
            faces[v - stride[d]] = 0.0;
        }
    }
}

#[test]
fn a_ball_voxel_without_open_faces_secretes_where_both_wells_reach_it() {
    // A voxel of tissue with every face closed reaches the trees through its wells alone: it
    // secretes where it is a voxel of a ball of B and of a ball of A, P or V, and not where it
    // is one of B's alone, which the blood would not reach.
    let (spec, perfusion, bile, raw) = set_10_bile(1000.0);
    let s = bile.secretion_per_s;
    let mut blood = PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap();
    let mut problem = PerfusionProblem::assemble_bile(&spec, &bile, &raw, &blood).unwrap();
    let (of_blood, of_bile) = (links(&blood), links(&problem));
    let both = (0..of_bile.len()).find(|&v| of_bile[v] && of_blood[v]);
    let alone = (0..of_bile.len()).find(|&v| of_bile[v] && !of_blood[v]);
    let (both, alone) = (
        both.expect("a voxel of both"),
        alone.expect("a voxel of B's alone"),
    );
    for v in [both, alone] {
        close_voxel(&mut blood, v);
        close_voxel(&mut problem, v);
    }
    let cut = secreting(&blood, &problem);
    assert!(bit(&cut.voxels, both));
    assert!(!bit(&cut.voxels, alone));
    let tissue = problem.fractions.tissue_values();
    let volume = problem.grid.voxel_um.powi(3);
    assert_close(
        cut.dry_tissue_um3,
        f64::from(tissue[alone]) * volume,
        1e-12,
        "the dry tissue",
    );

    let bile_problem = problem.with_secretion(&cut, s);
    let blood_problem = blood.with_secretion(&cut, s);
    let blood_flow = solve(
        "blood, two voxels closed",
        &blood_problem,
        &ONE,
        Precision::Double,
    );
    let bile_flow = solve(
        "bile, two voxels closed",
        &bile_problem,
        &ONE,
        Precision::Double,
    );
    assert!(blood_flow.tissue_pa[both].is_finite() && bile_flow.tissue_pa[both].is_finite());
    assert!(blood_flow.tissue_pa[alone].is_nan());
    assert!(bile_flow.tissue_pa[alone].is_finite());
    let secreted = s * tissue_um3(&bile_problem, |v| bit(&cut.voxels, v));
    let drained = -root_flow(&bile_problem, &bile_flow, "B");
    assert_close(drained, secreted, 1e-9, "the outflow at B's root");
    assert_fluid_balance(&blood_problem, &blood_flow, &bile_problem, &bile_flow);
}

#[test]
fn a_vessel_set_without_a_biliary_tree_is_refused_naming_it() {
    let (mut spec, perfusion, bile, _) = set_10_bile(1000.0);
    let dir = common::studies::scratch("bile", "without_b");
    std::fs::create_dir_all(dir.join("graphs")).unwrap();
    for file in ["A", "P", "V", "T"] {
        let name = format!("graphs/{file}.arrow");
        std::fs::copy(spec.path.join(&name), dir.join(&name)).unwrap();
    }
    spec.path = dir.clone();
    let raw = VesselTrees::load(&dir).unwrap();
    assert!(raw.trees.iter().all(|t| t.id != TreeId::B));
    let blood = PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap();
    let message = format!(
        "bile: the vessel set {} has no biliary tree B (graphs/B.arrow), which drains the bile",
        dir.display()
    );
    let error = PerfusionProblem::assemble_bile(&spec, &bile, &raw, &blood).unwrap_err();
    assert_eq!(error.to_string(), message);
    let error = bile::assemble(&spec, &perfusion, &bile, &raw).unwrap_err();
    assert_eq!(error.to_string(), message);
}

#[test]
fn a_biliary_tree_without_terminals_is_refused() {
    let (spec, perfusion, bile, mut raw) = set_10_bile(1000.0);
    raw.terminals.retain(|t| t.tree != TreeId::B);
    let error = bile::assemble(&spec, &perfusion, &bile, &raw).unwrap_err();
    assert_eq!(
        error.to_string(),
        "bile: no tissue voxel reaches a ball of a terminal of B: nothing can secrete"
    );
}

#[test]
fn secreting_is_the_same_on_one_and_four_threads() {
    let (spec, perfusion, bile, raw) = set_10_bile(400.0);
    let (one, four) = on_threads(1, || {
        let mut blood = PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap();
        let mut problem = PerfusionProblem::assemble_bile(&spec, &bile, &raw, &blood).unwrap();
        // A plane of the bile's closed faces and a box of the blood's, so that the dry tissue is
        // not 0 and each problem's search drops voxels.
        let (axis, layer, _) = plane_without_balls(&problem);
        let cut = box_with_biliary_balls_alone(&blood, &problem);
        close_plane(&mut problem, axis, layer);
        close_box(&mut blood, cut);
        let one = secreting(&blood, &problem);
        (one, on_threads(4, || secreting(&blood, &problem)))
    });
    assert!(one.dry_tissue_um3 > 0.0);
    assert_eq!(one.voxels, four.voxels);
    assert_eq!(one.dry_tissue_um3.to_bits(), four.dry_tissue_um3.to_bits());
}

/// The step of the tests of the bile field in s: far below its diffusion bound at 1000 um (about
/// 250 s), and a whole share of every curve time.
const BILE_DT: f64 = 1.0;

/// The times the tests of the bile field take its totals at: every 60 s to 600 s.
fn curve_times() -> impl Iterator<Item = f64> {
    (1..=10).map(|k| 60.0 * f64::from(k))
}

/// The bile field `field` of set 10 at `voxel_um` planned on the bile's problem with the default
/// secretion and its solve, at the step [`BILE_DT`]: the problems, the bile's solve and the plan.
fn bile_plan(voxel_um: f64, field: &FieldSpec) -> (Phases, PerfusionSolution, TransportPlan) {
    let (_, _, bile, _) = set_10_bile(voxel_um);
    let phases = set_10_phases(voxel_um, bile.secretion_per_s);
    let flow = solve("bile", &phases.bile, &ONE, Precision::Double);
    let plan = on_threads(1, || {
        TransportPlan::new(&phases.bile, &flow, field, &VoxelOptions::default())
            .and_then(|plan| plan.with_step(BILE_DT))
    })
    .unwrap();
    (phases, flow, plan)
}

/// The amount of `transport` in its phase's tissue and its lumen.
fn amount(transport: &Transport) -> f64 {
    let amounts = transport.amounts().unwrap();
    amounts.tissue + amounts.lumen
}

#[test]
fn a_bile_field_leaves_through_the_biliary_root_and_balances() {
    // Set 10 at 1000 um, the bile at 1 mM at time 0, 600 s in double on the CPU: the field's one
    // boundary is B's root, through which nothing enters and the excreted amount leaves, more at
    // every curve time; its storage is the bile's share of the tissue; the balance closes to
    // 1e-12 throughout.
    let field = bile_field(1.0);
    let (phases, _, plan) = bile_plan(1000.0, &field);
    let tags: Vec<&str> = plan.boundaries().iter().map(|b| b.tag.as_str()).collect();
    assert_eq!(tags, ["B_root"]);
    let (_, _, bile, _) = set_10_bile(1000.0);
    let grid = phases.bile.grid;
    let tissue = phases.bile.fractions.tissue_values();
    let v = (0..grid.len()).find(|&v| tissue[v] > 0.0).unwrap();
    let c = plan.cell_of_voxel(v).unwrap();
    let expected = bile.fraction * f64::from(tissue[v]) * grid.voxel_um.powi(3);
    assert_eq!(plan.storage()[c].to_bits(), expected.to_bits());
    assert_eq!(
        plan.cells() - plan.tissue_cells(),
        phases.bile.graph.nodes.len()
    );

    let mut transport = Transport::new(plan, 1).unwrap();
    let start = amount(&transport);
    let mut excreted = 0.0;
    for t in curve_times() {
        transport.advance(t).unwrap();
        let totals = transport.boundary().unwrap();
        let residual = balance(&transport, start);
        eprintln!(
            "{t} s: amount {:.6e}, excreted {:.6e} mM um^3, residual {residual:.3e}",
            amount(&transport),
            totals.outflow[0]
        );
        assert_eq!(totals.inflow, [0.0], "{t} s");
        assert!(totals.outflow[0] > excreted, "{t} s: {totals:?}");
        assert!(residual.abs() <= 1e-12, "{t} s: {residual:e}");
        excreted = totals.outflow[0];
    }
}

#[test]
fn agent_free_secretion_dilutes_the_bile() {
    // The secreted water carries no agent: the bile at 1 mM never rises above it, no voxel or
    // node falls below 0, and the amount falls at every curve time.
    let (_, _, plan) = bile_plan(1000.0, &bile_field(1.0));
    let mut transport = Transport::new(plan, 1).unwrap();
    let mut before = amount(&transport);
    for t in curve_times() {
        transport.advance(t).unwrap();
        let state = transport.state().unwrap();
        let highest = state.iter().copied().fold(f64::MIN, f64::max);
        let lowest = state.iter().copied().fold(f64::MAX, f64::min);
        let now = amount(&transport);
        eprintln!("{t} s: {lowest:.6e} to {highest:.12} mM, amount {now:.6e} mM um^3");
        assert!(highest <= 1.0, "{t} s: {highest}");
        assert!(lowest >= 0.0, "{t} s: {lowest}");
        assert!(now < before, "{t} s: {now:e} after {before:e}");
        before = now;
    }
}

#[test]
fn a_blood_field_with_the_sink_still_balances_to_1e_12() {
    // The shipped field at 0.5 mM through A and P over the blood's problem with the sink of the
    // secreted water, 600 s in double: the balance closes to 1e-12 throughout.
    let (_, _, bile, _) = set_10_bile(1000.0);
    let phases = set_10_phases(1000.0, bile.secretion_per_s);
    let flow = solve(
        "blood with its sink",
        &phases.blood,
        &ONE,
        Precision::Double,
    );
    assert!(flow.volume_source.is_some());
    let field = blood_field();
    let plan = on_threads(1, || {
        TransportPlan::new(&phases.blood, &flow, &field, &VoxelOptions::default())
            .and_then(|plan| plan.with_step(BILE_DT))
    })
    .unwrap();
    assert!(plan.source().iter().all(|&q| q <= 0.0));
    assert!(plan.source().iter().any(|&q| q < 0.0));
    let mut transport = Transport::new(plan, 1).unwrap();
    let start = amount(&transport);
    for t in curve_times() {
        transport.advance(t).unwrap();
        let residual = balance(&transport, start);
        eprintln!(
            "{t} s: amount {:.6e}, residual {residual:.3e}",
            amount(&transport)
        );
        assert!(residual.abs() <= 1e-12, "{t} s: {residual:e}");
    }
}

/// The blood field of the shipped trees study: `ged`, 0.5 mM at A's and P's roots.
fn blood_field() -> FieldSpec {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = contracts::Study::load(dir.join("vessels_10_ged_trees.study.json")).unwrap();
    study.fields[0].clone()
}

#[test]
fn a_field_is_planned_on_the_problem_of_its_phase() {
    // A field of the bile phase on the blood's problem, and one of the blood phase on the bile's,
    // are refused naming the field and both phases.
    let (_, _, bile, _) = set_10_bile(1000.0);
    let phases = set_10_phases(1000.0, bile.secretion_per_s);
    let options = VoxelOptions::default();
    let blood_flow = solve("blood", &phases.blood, &ONE, Precision::Double);
    let bile_flow = solve("bile", &phases.bile, &ONE, Precision::Double);
    let error = TransportPlan::new(&phases.blood, &blood_flow, &bile_field(1.0), &options)
        .unwrap_err()
        .to_string();
    assert_eq!(
        error,
        "field 'ged_bile' of the bile phase: planned on the problem of the blood phase"
    );
    let error = TransportPlan::new(&phases.bile, &bile_flow, &blood_field(), &options)
        .unwrap_err()
        .to_string();
    assert_eq!(
        error,
        "field 'ged' of the blood phase: planned on the problem of the bile phase"
    );
    let error = check_step(&phases.blood, &bile_field(1.0), BILE_DT).unwrap_err();
    assert_eq!(
        error.to_string(),
        "field 'ged_bile' of the bile phase: planned on the problem of the blood phase"
    );
}

#[test]
fn the_partitioned_cpu_sweep_of_a_bile_field_equals_the_whole_bit_for_bit() {
    // The bile field of set 10 at 400 um (50 voxels along z, room for 2 parts of whole groups of
    // 16) at 1 mM over 20 steps of 1 s, on the whole grid and cut into 3 cards along x and 2
    // along z: the state, the amounts and the boundary's totals bit for bit.
    let (phases, _, plan) = bile_plan(400.0, &bile_field(1.0));
    let steps = 20;
    let run = |mut transport: Transport| {
        for k in 1..=steps {
            transport.advance(f64::from(k) * BILE_DT).unwrap();
        }
        results(&transport)
    };
    on_threads(PARTS_THREADS, || {
        let whole = run(Transport::new(plan.clone(), PARTS_THREADS).unwrap());
        for (axis, cards) in [(Axis::X, 3), (Axis::Z, 2)] {
            let partition = cut(&phases.bile, axis, cards, 1);
            let parted = Transport::on_parts(plan.clone(), &partition, PARTS_THREADS).unwrap();
            assert!(
                run(parted) == whole,
                "{cards} cards along {}: not the whole grid's bits",
                axis.letter()
            );
        }
    });
}

/// The threads of the partitioned sweeps' pool and of the pool their test runs on.
const PARTS_THREADS: usize = 4;

/// The totals of the store in `out` by their names.
fn store_totals(out: &std::path::Path) -> BTreeMap<String, Vec<f64>> {
    let store = out.join(RESULT_STORE);
    let storage = Arc::new(FilesystemStore::new(&store).unwrap());
    (std::fs::read_dir(store.join("totals")).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .map(|path| {
            let name = path.file_name().unwrap().to_str().unwrap().to_string();
            let array = Array::open(storage.clone(), &format!("/totals/{name}")).unwrap();
            let values: Vec<f64> = array.retrieve_array_subset(&array.subset_all()).unwrap();
            (name, values)
        })
        .collect()
}

/// The values of the array `path` (`/a/b`) of the store in `out`.
fn store_array<T: zarrs::array::ElementOwned>(out: &std::path::Path, path: &str) -> Vec<T> {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let array = Array::open(storage, path).unwrap();
    array.retrieve_array_subset(&array.subset_all()).unwrap()
}

#[test]
fn a_bile_study_runs_on_the_cpu_with_the_excreted_amount_and_the_fluid_balance() {
    // Set 10 trees at 1000 um with the blood field and the bile field at 1 mM over 20 s on the
    // CPU: the summary has B's root from the bile's solve, the bile's solve and the fluid
    // balance within the two solves' tolerances; each field balances to 1e-12 in its own phase,
    // with the totals of its own boundaries, the bile field's excreted amount at B's root; the
    // store's vessels are the blood's pieces and then B's, each field's lumen in its own.
    let dir = common::studies::scratch("bile", "cpu-run");
    let study = bile_study(&dir, 1000.0, 1.0, &[0.0, 10.0, 20.0], |_| {});
    let out = dir.join("out");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(PARTS_THREADS)),
    )
    .unwrap();
    let p = &summary.perfusion;
    let tags: Vec<&str> = p.roots.iter().map(|r| r.tag.as_str()).collect();
    assert_eq!(tags, ["A_root", "P_root", "V_root", "B_root"]);
    let root = |tag: &str| p.roots.iter().find(|r| r.tag == tag).unwrap();
    let (_, _, bile, _) = set_10_bile(1000.0);
    assert_eq!(root("B_root").pressure_pa, bile.root_pressure_pa);
    let of_bile = p.bile.as_ref().expect("the bile's solve");
    let b = -root("B_root").flow_um3_per_s;
    eprintln!("bile: {of_bile:?}");
    assert!(b > 0.0);
    assert_close(
        b,
        of_bile.secretion_um3_per_s,
        1e-9,
        "B's root against the secretion",
    );
    assert_eq!(of_bile.dry_tissue_um3, 0.0);
    assert!(of_bile.highest_pressure_pa > bile.root_pressure_pa);
    assert!(of_bile.imbalance <= of_bile.imbalance_tolerance);
    assert!(!of_bile.terminal_flows.is_empty());
    assert!(
        of_bile
            .terminal_flows
            .iter()
            .all(|t| t.flow_um3_per_s < 0.0)
    );
    let drained: f64 = of_bile
        .terminal_flows
        .iter()
        .map(|t| t.flow_um3_per_s)
        .sum();
    assert_close(-drained, b, 1e-9, "B's terminals against its root");
    let fluid = p.fluid.as_ref().expect("the fluid balance");
    eprintln!("fluid: {fluid:?}");
    let inflow = root("A_root").flow_um3_per_s + root("P_root").flow_um3_per_s;
    assert_eq!(fluid.inflow_um3_per_s, inflow);
    assert_eq!(fluid.venous_um3_per_s, -root("V_root").flow_um3_per_s);
    assert_eq!(fluid.biliary_um3_per_s, b);
    assert_eq!(fluid.secretion_um3_per_s, of_bile.secretion_um3_per_s);
    let residual = (inflow - fluid.venous_um3_per_s - b) / inflow;
    assert_eq!(fluid.residual, residual);
    // Both terms relative to A + P: the bile's tolerance is relative to the secretion, its inflow,
    // some 3e-4 of A + P.
    assert_eq!(
        fluid.tolerance,
        p.imbalance_tolerance + of_bile.imbalance_tolerance * of_bile.secretion_um3_per_s / inflow
    );
    assert!(fluid.tolerance < p.imbalance_tolerance + of_bile.imbalance_tolerance);
    assert!(fluid.residual.abs() <= fluid.tolerance, "{fluid:?}");
    let phases: Vec<(&str, Phase)> = (summary.transport.iter())
        .map(|t| (t.field.as_str(), t.phase))
        .collect();
    assert_eq!(phases, [("ged", Phase::Blood), ("ged_bile", Phase::Bile)]);
    for t in &summary.transport {
        assert!(t.residual <= 1e-12, "{}: {}", t.field, t.residual);
        // Each phase's sweep with its trees apart: the blood's arterial and portal nodes, the
        // tissue, its venous nodes; the bile's tissue, then its biliary nodes.
        assert_eq!(t.order, VoxelSweepOrder::TreesApart, "{}", t.field);
    }
    assert!(summary.phases.bile > 0.0);

    let totals = store_totals(&out);
    let names = |prefix: &str| -> Vec<String> {
        let mut names: Vec<String> = (totals.keys())
            .filter_map(|n| n.strip_prefix(prefix).map(String::from))
            .collect();
        names.sort();
        names
    };
    assert_eq!(
        names("ged_bile."),
        [
            "amount.bile",
            "amount.lumen",
            "continuity",
            "inflow.B_root",
            "outflow.B_root",
            "residual"
        ]
    );
    assert_eq!(
        names("ged."),
        [
            "amount.blood",
            "amount.lumen",
            "continuity",
            "inflow.A_root",
            "inflow.P_root",
            "inflow.V_root",
            "outflow.A_root",
            "outflow.P_root",
            "outflow.V_root",
            "residual"
        ]
    );
    let excreted = &totals["ged_bile.outflow.B_root"];
    assert_eq!(excreted[0], 0.0);
    assert!(excreted.windows(2).all(|w| w[1] > w[0]), "{excreted:?}");
    assert!(totals["ged_bile.inflow.B_root"].iter().all(|&x| x == 0.0));

    // The vessels: the blood's pieces, then B's; each field's lumen NaN in the other phase's.
    let attributes: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out.join(RESULT_STORE).join("vessels/zarr.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        attributes["attributes"]["trees"],
        serde_json::json!(["A", "P", "V", "B"])
    );
    let tree: Vec<u8> = store_array(&out, "/vessels/tree");
    let biliary = |row: usize| tree[row] == 3;
    let first_b = tree.iter().position(|&t| t == 3).unwrap();
    assert!((first_b..tree.len()).all(biliary) && !(0..first_b).any(biliary));
    let rows = tree.len();
    let ged: Vec<f32> = store_array(&out, "/vessels/ged");
    let ged_bile: Vec<f32> = store_array(&out, "/vessels/ged_bile");
    for (time, (blood, bile)) in ged.chunks(rows).zip(ged_bile.chunks(rows)).enumerate() {
        for row in 0..rows {
            assert_eq!(blood[row].is_nan(), biliary(row), "time {time}, row {row}");
            assert_eq!(bile[row].is_nan(), !biliary(row), "time {time}, row {row}");
        }
    }
    assert!(ged_bile[first_b..rows].iter().all(|&c| c == 1.0));
    let flows: Vec<f64> = store_array(&out, "/vessels/flow");
    assert!(flows.iter().all(|q| q.is_finite()));
    // The bile flows towards B's root in every piece of B: negative from the root's side, the
    // first piece, at the root, carrying it all.
    let of_b = &flows[first_b..];
    assert!(of_b.iter().all(|&q| q <= 0.0), "{of_b:?}");
    assert!(of_b[0] < 0.0, "{of_b:?}");
}
