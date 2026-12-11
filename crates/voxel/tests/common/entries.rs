//! A vessel set built in code whose arterial tree branches outside the grid's box and enters it
//! three times through vessels its entries share there, and leaves and re-enters it twice: the
//! trees of set 1000 in miniature. The portal and venous trees enter the box once each.
//!
//! The box runs from the origin to (2000, 1000, 1000) um in voxels of 100 um. The arterial root
//! lies 800 um before the face `x = 0`; its first segment (`A0`) and the segment after its first
//! bifurcation (`A1`) lie wholly outside the box and feed all three entries (`A2`, `A3`, `A4`).
//! Beyond the third entry the tree leaves the box through `y = 1000` twice: by 300 um (`A5`, back
//! in through `A6`) and by 10 um (`A7`, back in through `A8`), a dip shorter than a quarter
//! voxel. A branch of the first bifurcation (`A9`) stays outside and leads to no part inside.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use contracts::{FieldSpec, Inflow, Perfusion, Study, VoxelOptions, VoxelSpec, VoxelTerminals};
use vessels::{RawSegment, RawTerminal, RawTree, TreeId, VesselTrees};
use voxel::perfusion::PerfusionSolution;
use voxel::{Grid, PerfusionProblem};

use super::transport::{mm, on_one_thread, recorded_perfusion};

/// The box of the grid, in um.
pub const BOX_UM: [[f64; 3]; 2] = [[0.0; 3], [2000.0, 1000.0, 1000.0]];

/// The edge of a voxel, in um.
pub const VOXEL_UM: f64 = 100.0;

/// The arterial root, outside the box.
pub const A_ROOT: [f64; 3] = [-800.0, 500.0, 500.0];

/// The arterial segments, each as `(a, b, radius)` in um, `a` towards the root: `A0` to `A9` of
/// the module's description.
pub const A_SEGMENTS: [([f64; 3], [f64; 3], f64); 10] = [
    (A_ROOT, [-400.0, 500.0, 500.0], 60.0),
    ([-400.0, 500.0, 500.0], [-200.0, 300.0, 500.0], 50.0),
    ([-400.0, 500.0, 500.0], [600.0, 800.0, 500.0], 40.0),
    ([-200.0, 300.0, 500.0], [500.0, 150.0, 300.0], 35.0),
    ([-200.0, 300.0, 500.0], [300.0, 500.0, 800.0], 35.0),
    ([300.0, 500.0, 800.0], [700.0, 1300.0, 800.0], 30.0),
    ([700.0, 1300.0, 800.0], [1100.0, 600.0, 800.0], 30.0),
    ([300.0, 500.0, 800.0], [400.0, 1010.0, 800.0], 30.0),
    ([400.0, 1010.0, 800.0], [800.0, 500.0, 600.0], 30.0),
    ([-400.0, 500.0, 500.0], [-500.0, 900.0, 500.0], 20.0),
];

/// The arterial segments from the root to each arterial terminal, by their index in
/// [`A_SEGMENTS`], with the terminal point.
pub const A_PATHS: [(&[usize], [f64; 3]); 4] = [
    (&[0, 2], [600.0, 800.0, 500.0]),
    (&[0, 1, 3], [500.0, 150.0, 300.0]),
    (&[0, 1, 4, 5, 6], [1100.0, 600.0, 800.0]),
    (&[0, 1, 4, 7, 8], [800.0, 500.0, 600.0]),
];

/// The arterial segments of [`A_SEGMENTS`] the graph leaves out, which lead to no part inside the
/// box.
pub const A_LEFT_OUT: [usize; 1] = [9];

/// The arterial root's pressure, 80 mmHg, and the portal root's, 10 mmHg, in Pa.
const ROOT_PA: [f64; 2] = [10_666.0, 1_333.0];

/// The portal root, outside the box beyond `x = 2000`, and its segments.
const P_ROOT: [f64; 3] = [2600.0, 500.0, 500.0];
const P_SEGMENTS: [([f64; 3], [f64; 3], f64); 3] = [
    (P_ROOT, [1700.0, 500.0, 500.0], 50.0),
    ([1700.0, 500.0, 500.0], [1400.0, 200.0, 200.0], 30.0),
    ([1700.0, 500.0, 500.0], [1400.0, 800.0, 800.0], 30.0),
];

/// The venous root, outside the box below `z = 0`, and its segments.
const V_ROOT: [f64; 3] = [1000.0, 500.0, -400.0];
const V_SEGMENTS: [([f64; 3], [f64; 3], f64); 3] = [
    (V_ROOT, [1000.0, 500.0, 400.0], 60.0),
    ([1000.0, 500.0, 400.0], [200.0, 600.0, 200.0], 35.0),
    ([1000.0, 500.0, 400.0], [1700.0, 200.0, 700.0], 35.0),
];

/// The tree `id` of the segments `segments`, rooted at `root`.
fn tree(id: TreeId, root: [f64; 3], segments: &[([f64; 3], [f64; 3], f64)]) -> RawTree {
    RawTree {
        id,
        is_inflow: id != TreeId::V,
        root: Some(mm(root)),
        segments: (segments.iter())
            .map(|&(a, b, r)| RawSegment {
                a: mm(a),
                b: mm(b),
                volume_l: 0.0,
                radius_mm: Some(r / 1000.0),
            })
            .collect(),
    }
}

/// The grid and the vessel set: the arterial tree of the module's description, the portal and
/// the venous tree, and their terminals (at the leaves inside the box), with the pressures of
/// the arterial and the portal root.
pub fn three_entries_vessels() -> (Grid, VesselTrees) {
    let grid = Grid::new(BOX_UM, VOXEL_UM).unwrap();
    let trees = vec![
        tree(TreeId::A, A_ROOT, &A_SEGMENTS),
        tree(TreeId::P, P_ROOT, &P_SEGMENTS),
        tree(TreeId::V, V_ROOT, &V_SEGMENTS),
    ];
    let leaves = [
        (TreeId::A, A_PATHS.map(|(_, at)| at).to_vec()),
        (TreeId::P, vec![P_SEGMENTS[1].1, P_SEGMENTS[2].1]),
        (TreeId::V, vec![V_SEGMENTS[1].1, V_SEGMENTS[2].1]),
    ];
    let terminals = (leaves.iter())
        .flat_map(|(tree, points)| points.iter().map(move |&at| (*tree, at)))
        .enumerate()
        .map(|(row, (tree, at))| RawTerminal {
            tree,
            row,
            at: mm(at),
            pressure_pa: None,
            flow_um3_per_s: None,
            pressure_flow_um3_per_s: None,
        })
        .collect();
    let node_pressures_pa = HashMap::from([
        ((TreeId::A, mm(A_ROOT).map(f64::to_bits)), ROOT_PA[0]),
        ((TreeId::P, mm(P_ROOT).map(f64::to_bits)), ROOT_PA[1]),
    ]);
    let raw = VesselTrees {
        trees,
        terminals,
        node_pressures_pa,
    };
    (grid, raw)
}

/// The point of the terminal [`with_a_terminal_at_the_face`] adds, 10 um inside the face `x = 0`.
pub const FACE_TERMINAL: [f64; 3] = [10.0, 600.0, 500.0];

/// Adds to `raw` of [`three_entries_vessels`] an arterial branch from the first bifurcation
/// outside the box to a terminal 10 um inside it ([`FACE_TERMINAL`]): its part inside the box,
/// 10.3 um, is a sliver that merges into the last of its pieces outside, so the terminal sits on
/// a piece without a voxel.
pub fn with_a_terminal_at_the_face(raw: &mut VesselTrees) {
    let from = A_SEGMENTS[0].1;
    raw.trees[0].segments.push(RawSegment {
        a: mm(from),
        b: mm(FACE_TERMINAL),
        volume_l: 0.0,
        radius_mm: Some(20.0 / 1000.0),
    });
    raw.terminals.push(RawTerminal {
        tree: TreeId::A,
        row: raw.terminals.len(),
        at: mm(FACE_TERMINAL),
        pressure_pa: None,
        flow_um3_per_s: None,
        pressure_flow_um3_per_s: None,
    });
}

/// The trees scene of the vessel set ([`three_entries_vessels`]), with balls of 250 um, and the
/// field of the shipped set 10 trees study (the gadoxetate field held at the arterial and portal
/// roots) with its perfusion before the calibration ([`recorded_perfusion`]: `V_root` at 540.4
/// Pa, the arterial terminals' conductance alone). The calibrated totals are those of the whole
/// block of 100 x 100 x 20 mm: over this small box's few terminals they would push the block's
/// blood through it.
pub fn three_entries() -> (VoxelSpec, Perfusion, FieldSpec, VesselTrees) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join("vessels_10_ged_trees.study.json")).unwrap();
    let spec = VoxelSpec {
        path: PathBuf::new(),
        bounds_um: BOX_UM,
        voxel_um: VOXEL_UM,
        terminals: VoxelTerminals::Trees,
        bead_um: None,
        terminal_ball_um: Some(250.0),
        carve_lumen: true,
    };
    let (_, raw) = three_entries_vessels();
    let perfusion = recorded_perfusion(study.perfusion.unwrap(), &raw);
    (spec, perfusion, study.fields[0].clone(), raw)
}

/// The options that hold the field `field` at 1 mM at the arterial and the portal root from time
/// 0 on.
pub fn three_entries_inflow(field: &str) -> VoxelOptions {
    VoxelOptions {
        inflow: ["A_root", "P_root"]
            .map(|tag| Inflow {
                tag: tag.into(),
                field: field.into(),
                points: vec![[0.0, 1.0]],
            })
            .into(),
        ..VoxelOptions::default()
    }
}

/// The perfusion problem of [`three_entries`], assembled on one thread.
pub fn three_entries_problem() -> PerfusionProblem {
    let (spec, perfusion, _, raw) = three_entries();
    on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap()
}

/// Asserts the balance of the perfusion `solution` of [`three_entries_problem`] under `what`:
/// blood enters at the arterial root and leaves at the venous; each tree's root carries the sum of
/// its terminals' flows, to 1e-9 of the inflow; and the imbalance of the solve is within its
/// tolerance, at most the run's ([`contracts::PERFUSION_RTOL`]).
pub fn assert_three_entries_balance(
    problem: &PerfusionProblem,
    solution: &PerfusionSolution,
    what: &str,
) {
    let inflow: f64 = solution.root_flow.iter().filter(|q| **q > 0.0).sum();
    let mut flows = Vec::new();
    for (root, &q) in problem.graph.roots.iter().zip(&solution.root_flow) {
        let terminals: f64 = (problem.graph.terminals.iter())
            .zip(&solution.terminal_flow)
            .filter(|(terminal, _)| terminal.tree == root.tree)
            .map(|(_, q)| q)
            .sum();
        assert!(
            (q - terminals).abs() <= 1e-9 * inflow,
            "{what}: tree {:?}, root {q:e} against the terminals' {terminals:e}",
            root.tree
        );
        flows.push((root.tree, q));
    }
    eprintln!(
        "{what}: root flows {flows:?} um^3/s, {} iterations, imbalance {:.3e} (tolerance {:.3e})",
        solution.iterations, solution.imbalance, solution.imbalance_tolerance
    );
    assert_eq!(flows.len(), 3, "{what}: a root per tree");
    assert!(flows[0].1 > 0.0 && flows[2].1 < 0.0, "{what}: {flows:?}");
    assert!(
        solution.imbalance <= solution.imbalance_tolerance
            && solution.imbalance <= contracts::PERFUSION_RTOL,
        "{what}: imbalance {:e}, tolerance {:e}",
        solution.imbalance,
        solution.imbalance_tolerance
    );
}
