//! The bile's pressure solve on the CPU: the secretion of the tissue drained through the biliary
//! tree B to its root, the blood losing the water the bile gains, and the tissue that reaches no
//! ball of a terminal of B left out of both.

use std::sync::Arc;

use contracts::{Phase, Precision};
use vessels::{TreeId, VesselTrees};
use voxel::PerfusionProblem;
use voxel::bile::{self, secreting};
use voxel::perfusion::VolumeSource;

mod common;

use common::bile::{ONE, on_threads, root_flow, set_10_bile, set_10_phases, solve};

/// Whether the bit of voxel `v` is set in `bits` (a bit per voxel, `v % 64` of word `v / 64`).
fn bit(bits: &[u64], v: usize) -> bool {
    (bits[v / 64] >> (v % 64)) & 1 == 1
}

/// The tissue volume in um^3 of the voxels of `problem` for which `of` holds, summed in the
/// order of the voxels.
fn tissue_um3(problem: &PerfusionProblem, of: impl Fn(usize) -> bool) -> f64 {
    let volume = problem.grid.voxel_um.powi(3);
    (problem.fractions.tissue.iter().enumerate())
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
    assert!(Arc::ptr_eq(&problem.fractions, &phases.blood.fractions));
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
    let a = root_flow(&phases.blood, &blood, "A");
    let p = root_flow(&phases.blood, &blood, "P");
    let v = -root_flow(&phases.blood, &blood, "V");
    let b = -root_flow(&phases.bile, &bile_flow, "B");
    let residual = (a + p - v - b) / (a + p);
    eprintln!("A {a:e}, P {p:e}, V {v:e}, B {b:e} um^3/s: residual {residual:e}");
    assert!(b > 0.0 && v > 0.0);
    assert!(residual.abs() <= 1e-9, "{residual:e}");
}

/// The axis and the side of a plane of faces of `problem` beyond which lies tissue but no voxel
/// of a ball of a terminal (a link of a well): `(axis, layer, above)` for the faces between the
/// layers `layer - 1` and `layer` along `axis`, the side beyond them that of the layers from
/// `layer` up where `above`, else of those below `layer`.
fn plane_without_balls(problem: &PerfusionProblem) -> (usize, usize, bool) {
    let grid = &problem.grid;
    let tissue = &problem.fractions.tissue;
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
            beyond && (0..grid.len()).any(|v| tissue[v] > 0.0 && (grid.ijk(v)[d] >= layer) == above)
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
    let whole = secreting(&problem);
    assert_eq!(
        whole.dry_tissue_um3, 0.0,
        "set 10 at 1000 um is one component"
    );

    // The faces across the plane closed: the side beyond it holds tissue but no ball.
    let (axis, layer, above) = plane_without_balls(&problem);
    close_plane(&mut problem, axis, layer);
    let beyond = |v: usize| (grid.ijk(v)[axis] >= layer) == above;
    let cut = secreting(&problem);
    let tissue = Arc::clone(&problem.fractions.tissue);
    for v in 0..grid.len() {
        let wet = tissue[v] > 0.0 && !beyond(v);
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
        assert_eq!(sink.at(v, tissue[v], volume), 0.0, "voxel {v}");
    }
    let bile_flow = solve("bile, cut", &bile_problem, &ONE, Precision::Double);
    for (v, p) in bile_flow.tissue_pa.iter().enumerate() {
        assert_eq!(p.is_nan(), tissue[v] == 0.0 || beyond(v), "voxel {v}: {p}");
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
        let blood = PerfusionProblem::assemble(&spec, &perfusion, &raw).unwrap();
        let mut problem = PerfusionProblem::assemble_bile(&spec, &bile, &raw, &blood).unwrap();
        // A plane of closed faces, so that the dry tissue is not 0.
        let (axis, layer, _) = plane_without_balls(&problem);
        close_plane(&mut problem, axis, layer);
        let one = secreting(&problem);
        (one, on_threads(4, || secreting(&problem)))
    });
    assert!(one.dry_tissue_um3 > 0.0);
    assert_eq!(one.voxels, four.voxels);
    assert_eq!(one.dry_tissue_um3.to_bits(), four.dry_tissue_um3.to_bits());
}
