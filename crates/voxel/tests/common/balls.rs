//! Balls of the trees mode which overlap and which the box and the vessels' lumen cut, built in
//! code.

use std::collections::HashMap;

use contracts::{Coefficient, Perfusion, PressureBoundary, VoxelSpec, VoxelTerminals};
use vessels::{RawSegment, RawTerminal, RawTree, TreeId, VesselTrees};
use voxel::PerfusionProblem;

use super::MU;
use super::transport::{mm, on_one_thread};

/// A segment between two points given in um, of the radius `r_um`.
pub fn segment(a_um: [f64; 3], b_um: [f64; 3], r_um: f64) -> RawSegment {
    RawSegment {
        a: mm(a_um),
        b: mm(b_um),
        volume_l: 0.0,
        radius_mm: Some(r_um / 1000.0),
    }
}

/// An arterial tree whose two terminals lie one voxel apart, with balls of 300 um that share
/// most of their voxels and that its vessels' lumen cuts (the root's vessel, of 150 um, fills the
/// voxels along its axis), and a venous tree whose terminal lies
/// 100 um inside the face `y = 2000`, its ball cut by the box, in a box of 2 mm of 100 um voxels;
/// the arterial root at 1000 Pa, the venous at 500 Pa.
pub fn overlapping_wells() -> PerfusionProblem {
    let fork = [1000.0, 1000.0, 800.0];
    let (left, right) = ([950.0, 1000.0, 1000.0], [1050.0, 1000.0, 1000.0]);
    let (v_root, v_end) = ([1000.0, 1950.0, 1300.0], [1000.0, 1900.0, 1000.0]);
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
                    segment([1000.0, 1000.0, 200.0], fork, 150.0),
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
        terminal_conductance_total_um3_per_s_pa: Default::default(),
        boundaries: [("A_root", 1000.0), ("V_root", 500.0)]
            .map(|(tag, pressure)| PressureBoundary {
                tag: tag.into(),
                pressure,
            })
            .into(),
    };
    on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap()
}
