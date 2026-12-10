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

/// The centre of the voxel that [`crowded_wells`] crowds: voxel (10, 10, 10).
pub const CROWDED_VOXEL_UM: [f64; 3] = [1050.0; 3];

/// The terminals of [`crowded_wells`]: every second a venous one, whose links mostly flow out of
/// the crowded voxel, so twice the most the walk keeps out of a cell and takes at a time
/// ([`voxel::testing::WALKED_OUT`], [`voxel::testing::WALK_BATCH`], and the compact table's
/// [`voxel::testing::TABLE_BATCH`]), and 8 more: 40 with 16 each.
pub const CROWDED_TERMINALS: usize = {
    let (a, b, c) = (
        voxel::testing::WALKED_OUT,
        voxel::testing::WALK_BATCH,
        voxel::testing::TABLE_BATCH,
    );
    let most = if a > b { a } else { b };
    let most = if most > c { most } else { c };
    2 * most as usize + 8
};

/// [`CROWDED_TERMINALS`] terminals within 120 um of the centre of one voxel
/// ([`CROWDED_VOXEL_UM`]), each with a ball of 300 um, so that every ball holds that voxel whole:
/// an arterial tree of 20 terminals and a venous one of 20 (every second), each a star of thin
/// vessels from a fork, spread over the sphere's directions (a Fibonacci lattice), in a box of
/// 2 mm of 100 um voxels; the arterial root at 1000 Pa, the venous at 500 Pa.
pub fn crowded_wells() -> PerfusionProblem {
    let around = |i: usize| {
        let n = CROWDED_TERMINALS as f64;
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / n;
        let r = (1.0 - y * y).sqrt();
        let theta = i as f64 * std::f64::consts::PI * (3.0 - 5f64.sqrt());
        let dir = [r * theta.cos(), y, r * theta.sin()];
        std::array::from_fn(|a| CROWDED_VOXEL_UM[a] + 120.0 * dir[a])
    };
    let venous = |i: usize| i.is_multiple_of(2);
    let (a_root, a_fork) = ([1050.0, 1050.0, 150.0], [1050.0, 1050.0, 600.0]);
    let (v_root, v_fork) = ([1050.0, 1950.0, 1050.0], [1050.0, 1500.0, 1050.0]);
    let star = |id: TreeId, root: [f64; 3], fork: [f64; 3]| {
        let mut segments = vec![segment(root, fork, 60.0)];
        let mut terminals = Vec::new();
        for i in (0..CROWDED_TERMINALS).filter(|&i| venous(i) == (id == TreeId::V)) {
            terminals.push(RawTerminal {
                tree: id,
                row: segments.len(),
                at: mm(around(i)),
                pressure_pa: None,
                flow_um3_per_s: None,
                pressure_flow_um3_per_s: None,
            });
            segments.push(segment(fork, around(i), 15.0));
        }
        let tree = RawTree {
            id,
            is_inflow: id != TreeId::V,
            root: Some(mm(root)),
            segments,
        };
        (tree, terminals)
    };
    let (a, mut terminals) = star(TreeId::A, a_root, a_fork);
    let (v, venous_terminals) = star(TreeId::V, v_root, v_fork);
    terminals.extend(venous_terminals);
    let raw = VesselTrees {
        trees: vec![a, v],
        terminals,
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

/// A venous ball that feeds tissue: an arterial tree whose terminal at x = 600 um feeds the
/// tissue of a box of 4000 x 1000 x 1000 um of 100 um voxels, and a venous tree of two
/// terminals, one at x = 3500 um which drains the box and one at x = 2000 um whose ball of
/// 600 um spans the fall of the tissue's pressure along x and whose thin vessel (5 um) drains
/// little of it, so that its node's pressure lies between its ball's voxels': the voxels of its
/// ball past it in x lie below it and the node feeds them. The arterial root at 1000 Pa, the
/// venous at 500 Pa.
pub fn venous_ball_feeding_tissue() -> PerfusionProblem {
    let a_root = [100.0, 500.0, 500.0];
    let a_end = [600.0, 500.0, 500.0];
    let (v_root, v_fork) = ([3900.0, 500.0, 900.0], [3000.0, 500.0, 900.0]);
    let (v_drain, v_feed) = ([3500.0, 500.0, 500.0], [2000.0, 500.0, 500.0]);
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
            tree(TreeId::A, a_root, vec![segment(a_root, a_end, 30.0)]),
            tree(
                TreeId::V,
                v_root,
                vec![
                    segment(v_root, v_fork, 40.0),
                    segment(v_fork, v_drain, 30.0),
                    segment(v_fork, v_feed, 5.0),
                ],
            ),
        ],
        terminals: vec![
            terminal(TreeId::A, 0, a_end),
            terminal(TreeId::V, 1, v_drain),
            terminal(TreeId::V, 2, v_feed),
        ],
        node_pressures_pa: HashMap::new(),
    };
    let spec = VoxelSpec {
        path: Default::default(),
        bounds_um: [[0.0; 3], [4000.0, 1000.0, 1000.0]],
        voxel_um: 100.0,
        terminals: VoxelTerminals::Trees,
        bead_um: None,
        terminal_ball_um: Some(600.0),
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
