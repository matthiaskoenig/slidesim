//! The vessel trees as graphs of voxel pieces: clipping the segments to the voxels, merging the
//! slivers, the topology of each tree, the conductances and the terminals.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use vessels::fixture::{FixtureSchema, write_fixture};
use vessels::{RawSegment, RawTerminal, RawTree, TreeId, VesselTrees};
use voxel::clip::{MIN_PIECE_OVER_VOXEL, clip_segment, meets_box};
use voxel::{Grid, VesselGraph, VoxelError};

mod common;

use common::entries::{A_LEFT_OUT, A_PATHS, A_SEGMENTS, VOXEL_UM, three_entries_vessels};

/// The viscosity of blood the study uses for the tissue and the vessels, in Pa s.
const MU: f64 = 0.0024;

/// The viscosity of bile in Pa s, the bile phase's default.
const BILE_MU: f64 = 0.001;

/// An empty directory of its own for one test, under cargo's temporary directory of the tests.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("voxel-graph-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A box of `n` voxels of 100 um along each axis, from the origin.
fn cube(n: usize) -> Grid {
    let edge = 100.0 * n as f64;
    Grid::new([[0.0; 3], [edge; 3]], 100.0).unwrap()
}

/// A point given in um, as the files state it: in mm.
fn mm(p_um: [f64; 3]) -> [f64; 3] {
    p_um.map(|x| x / 1000.0)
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

/// A vessel set of the arterial tree alone: the segments, rooted at `root_um`, with the
/// terminals at the points `terminals_um`.
fn arterial(
    root_um: [f64; 3],
    segments: Vec<RawSegment>,
    terminals_um: &[[f64; 3]],
) -> VesselTrees {
    VesselTrees {
        trees: vec![RawTree {
            id: TreeId::A,
            is_inflow: true,
            root: Some(mm(root_um)),
            segments,
        }],
        terminals: (terminals_um.iter())
            .map(|&at| RawTerminal {
                tree: TreeId::A,
                row: 0,
                at: mm(at),
                pressure_pa: Some(1000.0),
                flow_um3_per_s: Some(1e6),
                pressure_flow_um3_per_s: None,
            })
            .collect(),
        node_pressures_pa: HashMap::new(),
    }
}

/// The distance between two points.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (b[i] - a[i]).powi(2)).sum::<f64>().sqrt()
}

/// The Poiseuille conductance of a tube of length `length_um` and radius `r_um`.
fn poiseuille(length_um: f64, r_um: f64) -> f64 {
    PI * r_um.powi(4) / (8.0 * MU * length_um)
}

/// The number of edges at each node.
fn degrees(graph: &VesselGraph) -> Vec<usize> {
    let mut degree = vec![0; graph.nodes.len()];
    for edge in &graph.edges {
        degree[edge.a as usize] += 1;
        degree[edge.b as usize] += 1;
    }
    degree
}

/// The nodes reached from `start` along the edges.
fn reachable(graph: &VesselGraph, start: u32) -> Vec<bool> {
    let mut adjacent = vec![Vec::new(); graph.nodes.len()];
    for edge in &graph.edges {
        adjacent[edge.a as usize].push(edge.b as usize);
        adjacent[edge.b as usize].push(edge.a as usize);
    }
    let mut seen = vec![false; graph.nodes.len()];
    let mut stack = vec![start as usize];
    seen[start as usize] = true;
    while let Some(n) = stack.pop() {
        for &m in &adjacent[n] {
            if !seen[m] {
                seen[m] = true;
                stack.push(m);
            }
        }
    }
    seen
}

#[test]
fn a_diagonal_segment_keeps_its_true_length() {
    // Through the corners of three voxels: every crossing is on all three axes at once.
    let (a, b, r) = ([10.0; 3], [390.0; 3], 20.0);
    let grid = cube(4);
    let raw = arterial(a, vec![segment(a, b, r)], &[]);
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();

    let length = distance(a, b);
    let voxels: Vec<Option<u64>> = graph.nodes.iter().map(|n| n.voxel).collect();
    let diagonal: Vec<Option<u64>> = (0..4).map(|k| Some(grid.index([k; 3]) as u64)).collect();
    assert_eq!(voxels, diagonal, "one node per voxel of the diagonal");
    let total: f64 = graph.nodes.iter().map(|n| n.length_um).sum();
    assert!(
        (total - length).abs() <= 1e-12 * length,
        "{total} != {length}"
    );
    for node in &graph.nodes {
        assert_eq!(node.radius_um, r);
        let volume = PI * r * r * node.length_um;
        assert!((node.volume_um3 - volume).abs() <= 1e-12 * volume);
    }

    // The resistance from the start to the end of the segment: the outer half of the first
    // piece, then the edges, the last of them reaching the segment's end, the pressure point of
    // its last piece.
    let resistance = |length: f64| 8.0 * MU * length / (PI * r.powi(4));
    let first = graph.nodes.first().unwrap().length_um;
    let series: f64 =
        graph.edges.iter().map(|e| 1.0 / e.conductance).sum::<f64>() + resistance(first / 2.0);
    let poiseuille = resistance(length);
    assert!(
        (series - poiseuille).abs() <= 1e-12 * poiseuille,
        "{series} != {poiseuille}"
    );
}

#[test]
fn clipping_steps_through_the_voxels_from_a_to_b() {
    let grid = cube(4);
    let length = 300.0;
    let pieces = clip_segment(&grid, [350.0, 50.0, 50.0], [50.0, 50.0, 50.0]);
    let voxels: Vec<u64> = pieces.iter().map(|p| p.voxel).collect();
    assert_eq!(
        voxels,
        [3, 2, 1, 0],
        "in order from a to b, against the axis"
    );
    let lengths: Vec<f64> = pieces.iter().map(|p| (p.t1 - p.t0) * length).collect();
    for (got, want) in lengths.iter().zip([50.0, 100.0, 100.0, 50.0]) {
        assert!((got - want).abs() < 1e-12, "{lengths:?}");
    }
    assert_eq!(pieces[0].t0, 0.0);
    assert_eq!(pieces[3].t1, 1.0);
    for pair in pieces.windows(2) {
        assert_eq!(pair[0].t1, pair[1].t0, "the pieces are contiguous");
    }
}

#[test]
fn slivers_merge_into_their_neighbour() {
    // In the plane z = 50: the segment passes 1 um above the corner of four voxels at
    // (100, 100), crossing x = 100 at y = 101 and y = 100 about 1.1 um later. The piece in
    // voxel (1, 1) between the two crossings is a sliver of about 1.5 um.
    let grid = cube(2);
    let (a, b) = ([50.0, 146.0, 50.0], [150.0, 56.0, 50.0]);
    let length = distance(a, b);
    let pieces = clip_segment(&grid, a, b);
    assert_eq!(pieces.len(), 3);
    let sliver = (pieces[1].t1 - pieces[1].t0) * length;
    assert!(sliver < 2.0, "the middle piece is a sliver: {sliver}");

    let floor = MIN_PIECE_OVER_VOXEL * grid.voxel_um;
    let graph = VesselGraph::rasterize(
        &arterial(a, vec![segment(a, b, 5.0)], &[]),
        &grid,
        MU,
        VesselGraph::BLOOD_TREES,
    )
    .unwrap();
    assert_eq!(graph.nodes.len(), 2, "the sliver is merged");
    for node in &graph.nodes {
        assert!(node.length_um >= floor, "{} < {floor}", node.length_um);
        // Each node sits in the voxel of its midpoint along the segment.
        let at = grid.voxel_of(node.centre_um).unwrap();
        assert_eq!(node.voxel, Some(grid.index(at) as u64));
    }
    // The sliver went to the longer of its neighbours, the first piece.
    assert_eq!(graph.nodes[0].voxel, Some(pieces[0].voxel));
    let total: f64 = graph.nodes.iter().map(|n| n.length_um).sum();
    assert!((total - length).abs() <= 1e-12 * length);
    let volume: f64 = graph.nodes.iter().map(|n| n.volume_um3).sum();
    let want = PI * 25.0 * length;
    assert!((volume - want).abs() <= 1e-12 * want);

    // A whole segment shorter than the floor stays one node, across a voxel face.
    let (a, b) = ([95.0, 50.0, 50.0], [105.0, 50.0, 50.0]);
    let graph = VesselGraph::rasterize(
        &arterial(a, vec![segment(a, b, 5.0)], &[]),
        &grid,
        MU,
        VesselGraph::BLOOD_TREES,
    )
    .unwrap();
    assert_eq!(graph.nodes.len(), 1);
    assert!((graph.nodes[0].length_um - 10.0).abs() < 1e-12);
    assert!(graph.edges.is_empty());
    // Its midpoint lies on the face x = 100, which belongs to the voxel above it.
    assert_eq!(graph.nodes[0].voxel, Some(grid.index([1, 0, 0]) as u64));
}

#[test]
fn pieces_run_end_to_end_along_their_segment() {
    // Four pieces, the slivers of the corner merged: each starts where the one before ends, the
    // first at the root, the last at the segment's end, each its length long and its midpoint
    // halfway.
    let grid = cube(2);
    let (a, b) = ([50.0, 50.3, 49.6], [150.0, 150.3, 149.6]);
    let graph = single(&grid, a, b);
    let nodes = &graph.nodes;
    assert_eq!(nodes[0].start_um, a);
    assert_eq!(nodes[nodes.len() - 1].end_um, b);
    for pair in nodes.windows(2) {
        assert_eq!(pair[0].end_um, pair[1].start_um);
    }
    for node in nodes {
        let length = distance(node.start_um, node.end_um);
        assert!((length - node.length_um).abs() <= 1e-12 * length);
        for axis in 0..3 {
            let mid = 0.5 * (node.start_um[axis] + node.end_um[axis]);
            assert!((mid - node.centre_um[axis]).abs() <= 1e-12 * 200.0);
        }
    }
}

/// The graph of a single arterial segment from `a` to `b` on `grid`, rooted at `a`.
fn single(grid: &Grid, a: [f64; 3], b: [f64; 3]) -> VesselGraph {
    VesselGraph::rasterize(
        &arterial(a, vec![segment(a, b, 5.0)], &[]),
        grid,
        MU,
        VesselGraph::BLOOD_TREES,
    )
    .unwrap()
}

#[test]
fn consecutive_slivers_merge_in_a_chain() {
    let grid = cube(2);
    let floor = MIN_PIECE_OVER_VOXEL * grid.voxel_um;

    // Near the corner (100, 100, 100) the centerline crosses y, x and z = 100 within 1.3 um:
    // two slivers in a row between two long pieces.
    let (a, b) = ([50.0, 50.3, 49.6], [150.0, 150.3, 149.6]);
    let length = distance(a, b);
    let pieces = clip_segment(&grid, a, b);
    let lengths: Vec<f64> = pieces.iter().map(|p| (p.t1 - p.t0) * length).collect();
    assert_eq!(pieces.len(), 4, "{lengths:?}");
    assert!(lengths[1] < 1.0 && lengths[2] < 1.0, "{lengths:?}");
    let graph = single(&grid, a, b);
    assert_eq!(graph.nodes.len(), 2);
    for node in &graph.nodes {
        assert!(node.length_um >= floor);
        let at = grid.voxel_of(node.centre_um).unwrap();
        assert_eq!(node.voxel, Some(grid.index(at) as u64));
    }
    let total: f64 = graph.nodes.iter().map(|n| n.length_um).sum();
    assert!((total - length).abs() <= 1e-12 * length);

    // Longer than the floor, but each of its three pieces shorter: one node of the whole.
    let (a, b) = ([85.0, 85.0, 50.0], [115.0, 112.0, 50.0]);
    let length = distance(a, b);
    assert!(length > floor);
    let pieces = clip_segment(&grid, a, b);
    assert_eq!(pieces.len(), 3);
    assert!(pieces.iter().all(|p| (p.t1 - p.t0) * length < floor));
    let graph = single(&grid, a, b);
    assert_eq!(graph.nodes.len(), 1);
    assert!((graph.nodes[0].length_um - length).abs() <= 1e-12 * length);
    let at = grid.voxel_of(graph.nodes[0].centre_um).unwrap();
    assert_eq!(graph.nodes[0].voxel, Some(grid.index(at) as u64));
}

#[test]
fn a_segment_on_a_voxel_face_lies_in_the_voxels_above_it() {
    let grid = Grid::new([[0.0; 3], [400.0, 200.0, 100.0]], 100.0).unwrap();
    // On the interior face y = 100: the voxels of j = 1, as `Grid::voxel_of` places the face.
    let graph = single(&grid, [50.0, 100.0, 50.0], [350.0, 100.0, 50.0]);
    let voxels: Vec<[usize; 3]> = (graph.nodes.iter())
        .map(|n| grid.ijk(n.voxel.unwrap() as usize))
        .collect();
    assert_eq!(voxels, [[0, 1, 0], [1, 1, 0], [2, 1, 0], [3, 1, 0]]);
    // On the lower face of the box, y = 0, which belongs to it: the voxels of j = 0.
    let graph = single(&grid, [50.0, 0.0, 50.0], [350.0, 0.0, 50.0]);
    let voxels: Vec<[usize; 3]> = (graph.nodes.iter())
        .map(|n| grid.ijk(n.voxel.unwrap() as usize))
        .collect();
    assert_eq!(voxels, [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]);
    let total: f64 = graph.nodes.iter().map(|n| n.length_um).sum();
    assert!((total - 300.0).abs() < 1e-12);
}

#[test]
fn segments_meeting_on_an_upper_face_link_and_a_terminal_there_is_in_the_box() {
    let grid = Grid::new([[0.0; 3], [400.0, 100.0, 100.0]], 100.0).unwrap();
    let (root, face, back) = ([50.0; 3], [400.0, 50.0, 50.0], [250.0, 90.0, 50.0]);
    let raw = arterial(
        root,
        vec![segment(root, face, 10.0), segment(face, back, 5.0)],
        &[back],
    );
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    assert_eq!(graph.roots.len(), 1);
    assert_eq!(graph.edges.len(), graph.nodes.len() - 1);
    assert!(reachable(&graph, graph.roots[0].node).iter().all(|&s| s));

    // A terminal on the face, at the end of the first segment, sits on its last piece, in the
    // last voxel along x.
    let raw = arterial(root, vec![segment(root, face, 10.0)], &[face]);
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    let node = graph.terminals[0].node as usize;
    assert_eq!(node, graph.nodes.len() - 1);
    assert_eq!(graph.nodes[node].voxel, Some(grid.index([3, 0, 0]) as u64));
    // Just beyond the face it is outside.
    let past = [400.5, 50.0, 50.0];
    let raw = arterial(root, vec![segment(root, past, 10.0)], &[past]);
    assert!(matches!(
        VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES),
        Err(VoxelError::Terminal {
            tree: TreeId::A,
            ..
        })
    ));
}

#[test]
fn a_segment_of_length_zero_and_positions_not_finite_are_errors_naming_them() {
    let grid = cube(4);
    let (p, q) = ([50.0; 3], [350.0, 50.0, 50.0]);

    let raw = arterial(p, vec![segment(p, q, 5.0), segment(q, q, 5.0)], &[]);
    let error = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap_err();
    assert!(matches!(
        error,
        VoxelError::Topology {
            tree: TreeId::A,
            ..
        }
    ));
    assert!(error.to_string().contains("segment 1"), "{error}");
    assert!(error.to_string().contains("length zero"), "{error}");

    let nan = [f64::NAN, 50.0, 50.0];
    let raw = arterial(p, vec![segment(p, q, 5.0), segment(q, nan, 5.0)], &[]);
    let error = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap_err();
    assert!(matches!(error, VoxelError::Vessels(_)), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("tree A") && message.contains("segment 1"),
        "{message}"
    );

    let raw = arterial(p, vec![segment(p, q, 5.0)], &[[f64::INFINITY, 50.0, 50.0]]);
    let error = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap_err();
    assert!(matches!(
        error,
        VoxelError::Terminal {
            tree: TreeId::A,
            ..
        }
    ));
    assert!(error.to_string().contains("not finite"), "{error}");
}

#[test]
fn each_tree_splits_into_a_tree_per_root() {
    let dir = scratch("each-tree");
    let n = 3;
    write_fixture(&dir, n, FixtureSchema::Regenerated).unwrap();
    let raw = VesselTrees::load(&dir).unwrap();
    // The fixture spreads the trees 100 mm apart along x, each within 40 mm of its hub.
    let grid = Grid::new([[0.0; 3], [240_000.0, 30_000.0, 10_000.0]], 1000.0).unwrap();
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();

    // A root per segment leaving the hub, the fixture's root point; the biliary tree has none.
    let trees = [TreeId::A, TreeId::P, TreeId::V];
    let roots: Vec<TreeId> = graph.roots.iter().map(|root| root.tree).collect();
    assert_eq!(roots, trees.map(|tree| [tree; 3]).concat());
    for tree in trees {
        let nodes = graph.nodes.iter().filter(|n| n.tree == tree).count();
        let edges = (graph.edges.iter())
            .filter(|e| graph.nodes[e.a as usize].tree == tree)
            .count();
        assert_eq!(edges, nodes - n, "tree {tree:?}");
        let mut seen = vec![false; graph.nodes.len()];
        for root in graph.roots.iter().filter(|root| root.tree == tree) {
            for (seen, reached) in seen.iter_mut().zip(reachable(&graph, root.node)) {
                assert!(!(*seen && reached), "tree {tree:?}: a node of two roots");
                *seen |= reached;
            }
        }
        for (node, seen) in graph.nodes.iter().zip(&seen) {
            assert_eq!(*seen, node.tree == tree, "tree {tree:?}");
        }
    }
    // The fixture's inflow trees state their root pressure, the vein does not.
    let mmhg = vessels::PA_PER_MMHG;
    for root in &graph.roots {
        let want = match root.tree {
            TreeId::A => Some(80.0 * mmhg),
            TreeId::P => Some(10.0 * mmhg),
            _ => None,
        };
        assert_eq!(root.pressure_pa, want);
    }
    // Each root, at a hub inside the box, is coupled to its node by the half of the node's piece.
    for root in &graph.roots {
        let node = &graph.nodes[root.node as usize];
        let want = poiseuille(node.length_um / 2.0, node.radius_um);
        assert!((root.conductance - want).abs() <= 1e-12 * want);
    }

    // Every terminal of the three trees sits on a leaf, the last piece of its segment.
    assert_eq!(graph.terminals.len(), trees.len() * n);
    let degree = degrees(&graph);
    for terminal in &graph.terminals {
        let node = &graph.nodes[terminal.node as usize];
        assert_eq!(node.tree, terminal.tree);
        assert_eq!(degree[terminal.node as usize], 1);
        assert_eq!(terminal.radius_um, node.radius_um);
        assert!(terminal.flow_um3_per_s.is_some());
        // The last piece ends at the terminal.
        let to_end = distance(node.centre_um, terminal.at_um);
        assert!((to_end - node.length_um / 2.0).abs() < 1e-6, "{to_end}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bifurcations_link_parent_to_children() {
    // A parent across three voxels along x, then two children up and down in y.
    let grid = cube(6);
    let (root, hub) = ([50.0, 250.0, 50.0], [350.0, 250.0, 50.0]);
    let (up, down) = ([550.0, 550.0, 50.0], [550.0, 50.0, 50.0]);
    let raw = arterial(
        root,
        vec![
            segment(hub, up, 10.0),
            segment(root, hub, 20.0),
            segment(down, hub, 8.0),
        ],
        &[up, down],
    );
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    let degree = degrees(&graph);

    // The parent's last piece ends at the hub: in voxel (3, 2, 0), of the parent's radius.
    let last = (graph.nodes.iter())
        .position(|n| n.radius_um == 20.0 && n.voxel == Some(grid.index([3, 2, 0]) as u64))
        .expect("the parent's last piece");
    assert_eq!(degree[last], 3);
    let children: Vec<f64> = (graph.edges.iter())
        .filter(|e| e.a as usize == last || e.b as usize == last)
        .map(|e| {
            let other = if e.a as usize == last { e.b } else { e.a };
            graph.nodes[other as usize].radius_um
        })
        .filter(|&r| r != 20.0)
        .collect();
    assert_eq!(children.len(), 2, "linked to the first piece of each child");

    // Each edge runs between pressure points: a piece's midpoint, or the segment's far end for
    // its last piece. Along a segment the half after the midpoint and the piece before the next
    // pressure point; across the bifurcation only the child's piece up to its pressure point.
    // The three segments have three radii, so a piece is the last of its segment where no edge
    // leads on to a piece of its radius.
    let is_last = |n: u32| {
        let radius = graph.nodes[n as usize].radius_um;
        !(graph.edges.iter()).any(|e| e.a == n && graph.nodes[e.b as usize].radius_um == radius)
    };
    for edge in &graph.edges {
        let (p, q) = (&graph.nodes[edge.a as usize], &graph.nodes[edge.b as usize]);
        let after = if is_last(edge.a) {
            0.0
        } else {
            p.length_um / 2.0
        };
        let before = if is_last(edge.b) {
            q.length_um
        } else {
            q.length_um / 2.0
        };
        let resistance =
            8.0 * MU / PI * (after / p.radius_um.powi(4) + before / q.radius_um.powi(4));
        assert!((edge.conductance * resistance - 1.0).abs() < 1e-12);
    }
    assert_eq!(graph.edges.len(), graph.nodes.len() - 1);
    assert_eq!(graph.roots.len(), 1);
    assert_eq!(
        graph.nodes[graph.roots[0].node as usize].voxel,
        Some(grid.index([0, 2, 0]) as u64)
    );

    // The child segment given from its far end is turned to run from the hub: its terminal
    // sits on its last piece, at the far end.
    for terminal in &graph.terminals {
        let node = &graph.nodes[terminal.node as usize];
        assert_eq!(degree[terminal.node as usize], 1);
        assert_eq!(
            node.voxel,
            grid.voxel_of(terminal.at_um).map(|v| grid.index(v) as u64)
        );
    }
}

/// A box of 1000 um voxels, `n` along x and one along y and z.
fn coarse_row(n: usize) -> Grid {
    Grid::new([[0.0; 3], [1000.0 * n as f64, 1000.0, 1000.0]], 1000.0).unwrap()
}

#[test]
fn a_root_on_a_single_piece_segment_holds_it_through_the_whole_piece() {
    // A segment of 500 um inside one voxel of 1000 um: one piece, whose pressure point is the
    // segment's far end, so the root's conductance is that of the whole segment.
    let (root, tip, r) = ([200.0, 500.0, 500.0], [600.0, 800.0, 500.0], 15.0);
    let raw = arterial(root, vec![segment(root, tip, r)], &[]);
    let graph = VesselGraph::rasterize(&raw, &coarse_row(1), MU, VesselGraph::BLOOD_TREES).unwrap();

    assert_eq!(graph.nodes.len(), 1, "one piece");
    assert!(graph.edges.is_empty());
    assert_eq!(graph.roots.len(), 1);
    let want = poiseuille(distance(root, tip), r);
    let got = graph.roots[0].conductance;
    assert!((got - want).abs() <= 1e-12 * want, "{got} != {want}");
}

#[test]
fn a_single_piece_child_links_through_its_whole_piece() {
    // A parent across three voxels of 1000 um, and a child of 400 um inside the last of them:
    // the edge from the parent's last piece (its pressure point at the hub) to the child's one
    // piece (its pressure point at the child's far end) is the whole child.
    let (root, hub, tip) = (
        [100.0, 500.0, 500.0],
        [2500.0, 500.0, 500.0],
        [2740.0, 820.0, 500.0],
    );
    let (r_parent, r_child) = (20.0, 12.0);
    let raw = arterial(
        root,
        vec![segment(root, hub, r_parent), segment(hub, tip, r_child)],
        &[tip],
    );
    let graph = VesselGraph::rasterize(&raw, &coarse_row(3), MU, VesselGraph::BLOOD_TREES).unwrap();

    let child = (graph.nodes.iter())
        .position(|n| n.radius_um == r_child)
        .expect("the child's piece") as u32;
    assert_eq!(
        (graph.nodes.iter())
            .filter(|n| n.radius_um == r_child)
            .count(),
        1,
        "the child is one piece"
    );
    let edge = (graph.edges.iter())
        .find(|e| e.a == child || e.b == child)
        .expect("the child's edge");
    let want = poiseuille(distance(hub, tip), r_child);
    assert!(
        (edge.conductance - want).abs() <= 1e-12 * want,
        "{} != {want}",
        edge.conductance
    );

    // From the root point to the tip the series is exact: the parent's and the child's
    // Poiseuille resistances.
    let series = 1.0 / graph.roots[0].conductance
        + (graph.edges.iter())
            .map(|e| 1.0 / e.conductance)
            .sum::<f64>();
    let exact = 1.0 / poiseuille(distance(root, hub), r_parent)
        + 1.0 / poiseuille(distance(hub, tip), r_child);
    assert!(
        (series - exact).abs() <= 1e-12 * exact,
        "{series} != {exact}"
    );
}

#[test]
fn a_y_bifurcation_splits_its_flow_as_the_exact_poiseuille_network() {
    // A parent of radius 20 um from the root to a hub, two children of radii 12 and 8 um from
    // the hub to their terminals, all off the voxel grid's axes. With the root and the two
    // terminals held, the flow into each child is that of the three tubes joined at the hub,
    // at any voxel size: the last piece of the parent has its pressure point at the hub.
    let (root, hub) = ([30.0, 70.0, 40.0], [430.0, 310.0, 180.0]);
    let (up, down) = ([760.0, 720.0, 260.0], [720.0, 90.0, 330.0]);
    let (r_parent, r_up, r_down) = (20.0, 12.0, 8.0);
    let (p_root, p_up, p_down) = (2000.0, 300.0, 700.0);
    let g = |a: [f64; 3], b: [f64; 3], r: f64| poiseuille(distance(a, b), r);
    let (g0, g1, g2) = (
        g(root, hub, r_parent),
        g(hub, up, r_up),
        g(hub, down, r_down),
    );
    let p_hub = (g0 * p_root + g1 * p_up + g2 * p_down) / (g0 + g1 + g2);
    let exact = [g1 * (p_hub - p_up), g2 * (p_hub - p_down)];
    let raw = arterial(
        root,
        vec![
            segment(root, hub, r_parent),
            segment(hub, up, r_up),
            segment(hub, down, r_down),
        ],
        &[up, down],
    );
    for voxel_um in [100.0, 40.0] {
        let grid = Grid::new([[0.0; 3], [800.0, 800.0, 400.0]], voxel_um).unwrap();
        let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
        // The tree solved directly: the root through its conductance, each terminal node at
        // its terminal's pressure (its pressure point is the terminal point).
        let n = graph.nodes.len();
        let held: Vec<Option<f64>> = (0..n as u32)
            .map(|v| {
                (graph.terminals.iter().zip([p_up, p_down]))
                    .find(|(t, _)| t.node == v)
                    .map(|(_, p)| p)
            })
            .collect();
        let free: Vec<usize> = (0..n).filter(|&v| held[v].is_none()).collect();
        let row: HashMap<usize, usize> = free.iter().enumerate().map(|(k, &v)| (v, k)).collect();
        let m = free.len();
        let mut a = vec![vec![0.0; m]; m];
        let mut b = vec![0.0; m];
        let root_node = graph.roots[0].node as usize;
        a[row[&root_node]][row[&root_node]] += graph.roots[0].conductance;
        b[row[&root_node]] += graph.roots[0].conductance * p_root;
        for e in &graph.edges {
            for (x, y) in [(e.a as usize, e.b as usize), (e.b as usize, e.a as usize)] {
                if let Some(&rx) = row.get(&x) {
                    a[rx][rx] += e.conductance;
                    match row.get(&y) {
                        Some(&ry) => a[rx][ry] -= e.conductance,
                        None => b[rx] += e.conductance * held[y].unwrap(),
                    }
                }
            }
        }
        for c in 0..m {
            for r in c + 1..m {
                let f = a[r][c] / a[c][c];
                for k in c..m {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
        let mut x = vec![0.0; m];
        for c in (0..m).rev() {
            let s: f64 = (c + 1..m).map(|k| a[c][k] * x[k]).sum();
            x[c] = (b[c] - s) / a[c][c];
        }
        let p = |v: usize| held[v].unwrap_or_else(|| x[row[&v]]);
        for (terminal, want) in graph.terminals.iter().zip(exact) {
            let t = terminal.node as usize;
            let flow: f64 = (graph.edges.iter())
                .filter(|e| e.b as usize == t)
                .map(|e| e.conductance * (p(e.a as usize) - p(t)))
                .sum();
            assert!(
                (flow - want).abs() <= 1e-9 * want.abs(),
                "{voxel_um} um: {flow} against {want}"
            );
        }
    }
}

#[test]
fn a_segment_leaving_the_box_is_clipped() {
    let grid = Grid::new([[0.0; 3], [400.0, 100.0, 100.0]], 100.0).unwrap();

    // Out through the upper face along x: the part beyond x = 400 is dropped.
    let pieces = clip_segment(&grid, [50.0, 50.0, 50.0], [550.0, 50.0, 50.0]);
    let voxels: Vec<u64> = pieces.iter().map(|p| p.voxel).collect();
    assert_eq!(voxels, [0, 1, 2, 3]);
    assert_eq!(pieces[0].t0, 0.0);
    assert!((pieces[3].t1 - 0.7).abs() < 1e-12, "{}", pieces[3].t1);

    // In through the lower face: the part before x = 0 is dropped.
    let pieces = clip_segment(&grid, [-150.0, 50.0, 50.0], [250.0, 50.0, 50.0]);
    let voxels: Vec<u64> = pieces.iter().map(|p| p.voxel).collect();
    assert_eq!(voxels, [0, 1, 2]);
    assert!((pieces[0].t0 - 0.375).abs() < 1e-12);
    assert_eq!(pieces[2].t1, 1.0);

    // Wholly outside, and along the upper face, which is outside too.
    assert!(clip_segment(&grid, [50.0, 150.0, 50.0], [350.0, 250.0, 50.0]).is_empty());
    assert!(clip_segment(&grid, [50.0, 100.0, 50.0], [350.0, 100.0, 50.0]).is_empty());

    // The box test without clipping agrees, a segment ending on a lower face from outside and
    // one touching the box at a corner having no part in it either.
    for (a, b) in [
        ([50.0, 50.0, 50.0], [550.0, 50.0, 50.0]),
        ([-150.0, 50.0, 50.0], [250.0, 50.0, 50.0]),
        ([50.0, 150.0, 50.0], [350.0, 250.0, 50.0]),
        ([50.0, 100.0, 50.0], [350.0, 100.0, 50.0]),
        ([-150.0, 50.0, 50.0], [0.0, 50.0, 50.0]),
        ([-100.0, -100.0, 50.0], [0.0, 0.0, 50.0]),
        ([-100.0, -100.0, -100.0], [500.0, 200.0, 200.0]),
        ([450.0, 50.0, 50.0], [400.0, 50.0, 50.0]),
    ] {
        let clipped = !clip_segment(&grid, a, b).is_empty();
        assert_eq!(meets_box(&grid, a, b), clipped, "{a:?} to {b:?}");
    }

    // A tree leaving the box keeps the length inside it.
    let (a, b) = ([50.0, 50.0, 50.0], [550.0, 50.0, 50.0]);
    let raw = arterial(a, vec![segment(a, b, 10.0)], &[]);
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    let total: f64 = graph.nodes.iter().map(|n| n.length_um).sum();
    assert!((total - 350.0).abs() < 1e-9, "{total}");
    assert_eq!(graph.nodes.len(), 4);
    assert_eq!(graph.edges.len(), 3);
}

#[test]
fn a_terminal_outside_the_box_is_an_error_naming_it() {
    let grid = Grid::new([[0.0; 3], [400.0, 100.0, 100.0]], 100.0).unwrap();
    let (a, b) = ([50.0, 50.0, 50.0], [550.0, 50.0, 50.0]);
    let raw = arterial(a, vec![segment(a, b, 10.0)], &[b]);
    let error = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap_err();
    let VoxelError::Terminal { tree, at_um, .. } = &error else {
        panic!("not a terminal error: {error:?}")
    };
    assert_eq!(*tree, TreeId::A);
    assert!(distance(*at_um, b) < 1e-9, "{at_um:?}");
    let message = error.to_string();
    assert!(message.contains("tree A"), "{message}");
    assert!(message.contains("550"), "{message}");
    assert!(message.contains("box"), "{message}");
}

#[test]
fn a_cycle_is_a_topology_error_naming_the_tree() {
    let grid = cube(4);
    let (p, q, r) = ([50.0; 3], [350.0, 50.0, 50.0], [350.0, 350.0, 50.0]);
    let mut raw = arterial(
        p,
        vec![segment(p, q, 5.0), segment(q, r, 5.0), segment(r, p, 5.0)],
        &[],
    );
    raw.trees[0].id = TreeId::P;
    let error = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap_err();
    assert!(
        matches!(
            error,
            VoxelError::Topology {
                tree: TreeId::P,
                ..
            }
        ),
        "{error:?}"
    );
    let message = error.to_string();
    assert!(message.contains("tree P"), "{message}");
    assert!(message.contains("cycle"), "{message}");
}

#[test]
fn a_segment_not_reached_from_the_root_is_a_topology_error() {
    let grid = cube(4);
    let (p, q) = ([50.0; 3], [350.0, 50.0, 50.0]);
    let (s, t) = ([50.0, 350.0, 50.0], [350.0, 350.0, 50.0]);
    let raw = arterial(p, vec![segment(p, q, 5.0), segment(s, t, 5.0)], &[]);
    let error = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap_err();
    assert!(matches!(
        error,
        VoxelError::Topology {
            tree: TreeId::A,
            ..
        }
    ));
    assert!(
        error.to_string().contains("not reached from the root"),
        "{error}"
    );

    // Nor is a tree with segments and no root.
    let mut raw = arterial(p, vec![segment(p, q, 5.0)], &[]);
    raw.trees[0].root = None;
    let error = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap_err();
    assert!(matches!(
        error,
        VoxelError::Topology {
            tree: TreeId::A,
            ..
        }
    ));
}

#[test]
fn the_radius_comes_from_the_volume_where_the_file_states_none() {
    let grid = cube(4);
    let (a, b) = ([50.0; 3], [350.0, 50.0, 50.0]);
    let mut raw = arterial(a, vec![segment(a, b, 0.0)], &[]);
    // A tube of radius 20 um and length 300 um: its volume in litres.
    let (r, length) = (20.0, 300.0);
    raw.trees[0].segments[0].radius_mm = None;
    raw.trees[0].segments[0].volume_l = PI * r * r * length * 1e-9 / vessels::VOLUME_UNIT_MM3;
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    for node in &graph.nodes {
        assert!((node.radius_um - r).abs() < 1e-9, "{}", node.radius_um);
    }
}

/// Where the segment from `a` to `b` enters the box from `lower` to `upper`, as a share of the
/// way from `a`: the slab test, for a segment that starts outside and ends inside.
fn entry(a: [f64; 3], b: [f64; 3], lower: [f64; 3], upper: [f64; 3]) -> f64 {
    (0..3)
        .filter(|&axis| b[axis] != a[axis])
        .map(|axis| {
            let d = b[axis] - a[axis];
            ((lower[axis] - a[axis]) / d).min((upper[axis] - a[axis]) / d)
        })
        .fold(0.0, f64::max)
}

#[test]
fn set_10_rasterizes_to_three_trees_entering_the_fem_box() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels/Rectangle_quad_10");
    let raw = VesselTrees::load(&dir).unwrap();
    let (lower, upper) = ([0.0; 3], [100_000.0, 100_000.0, 20_000.0]);
    let grid = Grid::new([lower, upper], 1000.0).unwrap();
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();

    assert_eq!(graph.edges.len(), graph.nodes.len() - 3);
    let terminals = (raw.terminals.iter())
        .filter(|t| t.tree != TreeId::B)
        .count();
    assert_eq!(graph.terminals.len(), terminals);
    let degree = degrees(&graph);
    assert!(graph.terminals.iter().all(|t| degree[t.node as usize] == 1));

    // Each tree's root lies 5 mm outside a face of the box, so the tree enters the box through
    // its inlet segment, cut where it crosses the face. The part outside the box is split into
    // equal pieces without a voxel, none longer than a voxel, the first fed by the tree's one root
    // at the root's own pressure; from the root to the first piece inside, the root's and the
    // edges' conductances in series are the inlet's part outside the box and the half of that
    // piece, the conductance the root had when it held that part itself: the flows of set 10 are
    // those of before.
    assert_eq!(graph.roots.len(), 3);
    for (root, tree) in graph.roots.iter().zip(&raw.trees) {
        assert_eq!(root.tree, tree.id);
        let nodes = graph.nodes.iter().filter(|n| n.tree == tree.id).count();
        let seen = reachable(&graph, root.node);
        assert_eq!(seen.iter().filter(|&&s| s).count(), nodes, "{:?}", tree.id);

        let root_mm = tree.root.unwrap();
        assert_eq!(grid.voxel_of(root_mm.map(|x| 1000.0 * x)), None);
        let inlets: Vec<_> = (tree.segments.iter())
            .filter(|s| s.a == root_mm || s.b == root_mm)
            .collect();
        assert_eq!(inlets.len(), 1, "{:?}", tree.id);
        let inner = if inlets[0].a == root_mm {
            inlets[0].b
        } else {
            inlets[0].a
        };
        let t = entry(
            root_mm,
            inner,
            lower.map(|x| x / 1000.0),
            upper.map(|x| x / 1000.0),
        );
        assert!(t > 0.0 && t < 1.0);

        let p_root = (raw.node_pressures_pa).get(&(tree.id, root_mm.map(f64::to_bits)));
        assert_eq!(root.pressure_pa.as_ref(), p_root, "{:?}", tree.id);

        let inlet_um = 1000.0 * distance(root_mm, inner);
        let outside_um = t * inlet_um;
        let pieces = (outside_um / 1000.0).ceil() as usize;
        let mut chain = vec![root.node];
        let mut next = root.node;
        while graph.nodes[next as usize].voxel.is_none() {
            next = (graph.edges.iter())
                .find(|e| e.a == next)
                .expect("an edge towards the box")
                .b;
            chain.push(next);
        }
        let inside = chain.pop().unwrap();
        assert_eq!(chain.len(), pieces, "{:?}", tree.id);
        let without_voxel = (graph.nodes.iter())
            .filter(|n| n.tree == tree.id && n.voxel.is_none())
            .count();
        assert_eq!(without_voxel, pieces, "{:?}", tree.id);
        for &n in &chain {
            let length = graph.nodes[n as usize].length_um;
            assert!(
                (length - outside_um / pieces as f64).abs() <= 1e-9 * outside_um,
                "{:?}: {length} um",
                tree.id
            );
        }
        let r = (inlets[0].radius_mm.map(|r| 1000.0 * r))
            .unwrap_or_else(|| vessels::radius_um(inlets[0].volume_l, inlet_um / 1000.0));
        let first = graph.nodes[inside as usize].length_um;
        let want = (outside_um + first / 2.0) / r.powi(4);
        let got = resistance_from_root(&graph, inside);
        assert!(
            (got - want).abs() <= 1e-9 * want,
            "{:?}: {got} != {want}",
            tree.id
        );

        // The length in the box: every segment but the part of the inlet outside it.
        let total: f64 = (tree.segments.iter())
            .map(|s| 1000.0 * distance(s.a, s.b))
            .sum();
        let want = total - t * 1000.0 * distance(root_mm, inner);
        let got: f64 = (graph.nodes.iter())
            .filter(|n| n.tree == tree.id && n.voxel.is_some())
            .map(|n| n.length_um)
            .sum();
        assert!(
            (got - want).abs() <= 1e-9 * want,
            "{:?}: {got} != {want}",
            tree.id
        );
    }
}

#[test]
fn the_bile_graph_holds_the_biliary_tree_alone() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/vessels/Rectangle_quad_10");
    let raw = VesselTrees::load(&dir).unwrap();
    // The box and the voxel of the set 10 trees scene.
    let grid = Grid::new([[0.0; 3], [100_000.0, 100_000.0, 20_000.0]], 400.0).unwrap();
    let bile = VesselGraph::rasterize(&raw, &grid, BILE_MU, &[TreeId::B]).unwrap();

    assert!(!bile.nodes.is_empty());
    assert!(bile.nodes.iter().all(|n| n.tree == TreeId::B));
    assert_eq!(bile.edges.len(), bile.nodes.len() - 1);
    assert_eq!(bile.roots.len(), 1);
    assert_eq!(bile.roots[0].tree, TreeId::B);
    let seen = reachable(&bile, bile.roots[0].node);
    assert!(seen.iter().all(|&s| s), "every piece hangs from B's root");
    let terminals = raw.terminals.iter().filter(|t| t.tree == TreeId::B).count();
    assert_eq!(terminals, 11);
    assert_eq!(bile.terminals.len(), terminals);
    assert!(bile.terminals.iter().all(|t| t.tree == TreeId::B));
    let degree = degrees(&bile);
    assert!(bile.terminals.iter().all(|t| degree[t.node as usize] == 1));

    // The blood's graph of the same set holds A, P and V alone, and none of B's pieces.
    let blood = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    let mut trees: Vec<TreeId> = blood.nodes.iter().map(|n| n.tree).collect();
    trees.dedup();
    assert_eq!(trees, [TreeId::A, TreeId::P, TreeId::V]);
    assert_eq!(blood.roots.len(), 3);
    assert!(blood.terminals.iter().all(|t| t.tree != TreeId::B));
}

/// The resistance over `8 mu / pi` from the root of `node`'s tree to the pressure point of `node`:
/// the root's conductance and those of the edges on the way, in series.
fn resistance_from_root(graph: &VesselGraph, node: u32) -> f64 {
    let into: HashMap<u32, &voxel::Edge> = graph.edges.iter().map(|e| (e.b, e)).collect();
    let (mut n, mut resistance) = (node, 0.0);
    while let Some(edge) = into.get(&n) {
        resistance += 1.0 / edge.conductance;
        n = edge.a;
    }
    let root = (graph.roots.iter())
        .find(|root| root.node == n)
        .expect("a root at the top of the path");
    (resistance + 1.0 / root.conductance) * PI / (8.0 * MU)
}

#[test]
fn a_root_outside_the_box_feeds_the_part_outside_as_a_node_without_a_voxel() {
    let grid = Grid::new([[0.0; 3], [400.0, 100.0, 100.0]], 100.0).unwrap();
    let r = 10.0;
    let (root, end) = ([-150.0, 50.0, 50.0], [350.0, 50.0, 50.0]);
    let mut raw = arterial(root, vec![segment(root, end, r)], &[]);
    raw.node_pressures_pa
        .insert((TreeId::A, mm(root).map(f64::to_bits)), 9000.0);
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    assert_eq!(graph.roots.len(), 1);
    let root = graph.roots[0];
    assert_eq!(root.pressure_pa, Some(9000.0), "the root's own pressure");
    // The 150 um outside the box are two pieces of 75 um without a voxel, the first the root's
    // node, coupled through its half; then the pieces of 100 um from x = 0, the first in voxel 0.
    assert_eq!(graph.nodes.len(), 6);
    let outside = graph.nodes[root.node as usize];
    let second = graph.edges.iter().find(|e| e.a == root.node).unwrap().b;
    for (node, end) in [(outside, -75.0), (graph.nodes[second as usize], 0.0)] {
        assert_eq!(node.voxel, None);
        assert!((node.length_um - 75.0).abs() < 1e-9, "{}", node.length_um);
        assert!((node.volume_um3 - PI * r * r * 75.0).abs() < 1e-6);
        assert!(distance(node.end_um, [end, 50.0, 50.0]) < 1e-9);
    }
    let want = poiseuille(37.5, r);
    assert!(
        (root.conductance - want).abs() <= 1e-12 * want,
        "{} != {want}",
        root.conductance
    );
    let first = graph.edges.iter().find(|e| e.a == second).unwrap().b;
    assert_eq!(graph.nodes[first as usize].voxel, Some(0));
    let resistance = resistance_from_root(&graph, first);
    let want = (150.0 + 50.0) / r.powi(4);
    assert!(
        (resistance - want).abs() <= 1e-12 * want,
        "{resistance} != {want}"
    );

    // A root two segments away: a whole segment of 150 um outside with its own radius, two
    // pieces of 75 um through which the root feeds the part of the next before the box (one piece
    // of 100 um), then the entry.
    let (root, joint) = ([-250.0, 50.0, 50.0], [-100.0, 50.0, 50.0]);
    let raw = arterial(
        root,
        vec![segment(joint, end, r), segment(root, joint, 20.0)],
        &[],
    );
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    assert_eq!(graph.roots.len(), 1);
    assert_eq!(graph.roots[0].pressure_pa, None);
    let without_voxel = graph.nodes.iter().filter(|n| n.voxel.is_none()).count();
    assert_eq!(without_voxel, 3);
    let want = poiseuille(37.5, 20.0);
    let got = graph.roots[0].conductance;
    assert!((got - want).abs() <= 1e-12 * want, "{got} != {want}");
    let first = (graph.nodes.iter())
        .position(|n| n.voxel == Some(0))
        .unwrap();
    let resistance = resistance_from_root(&graph, first as u32);
    let want = 150.0 / 20.0f64.powi(4) + (100.0 + 50.0) / r.powi(4);
    assert!(
        (resistance - want).abs() <= 1e-12 * want,
        "{resistance} != {want}"
    );
}

#[test]
fn a_root_inside_the_box_is_coupled_through_the_half_of_its_piece() {
    let grid = cube(4);
    let (root, end) = ([50.0; 3], [350.0, 50.0, 50.0]);
    let graph = VesselGraph::rasterize(
        &arterial(root, vec![segment(root, end, 10.0)], &[]),
        &grid,
        MU,
        VesselGraph::BLOOD_TREES,
    )
    .unwrap();
    let root = graph.roots[0];
    assert_eq!(root.node, 0);
    // The first piece runs from x = 50 to 100.
    let want = poiseuille(25.0, 10.0);
    assert!((root.conductance - want).abs() <= 1e-12 * want);
}

/// The arterial nodes of `graph` with and without a voxel, and the arterial edges from a node
/// without a voxel to one with a voxel: the entries into the box.
fn outside_inside_entries(graph: &VesselGraph) -> (usize, usize, usize) {
    let arterial = |n: &&voxel::Node| n.tree == TreeId::A;
    let outside = graph
        .nodes
        .iter()
        .filter(arterial)
        .filter(|n| n.voxel.is_none());
    let inside = graph
        .nodes
        .iter()
        .filter(arterial)
        .filter(|n| n.voxel.is_some());
    let entries = (graph.edges.iter())
        .filter(|e| graph.nodes[e.a as usize].tree == TreeId::A)
        .filter(|e| graph.nodes[e.a as usize].voxel.is_none())
        .filter(|e| graph.nodes[e.b as usize].voxel.is_some())
        .count();
    (outside.count(), inside.count(), entries)
}

#[test]
fn a_tree_leaving_the_box_and_entering_it_again_or_twice_through_one_vessel_is_one_tree() {
    let grid = Grid::new([[0.0; 3], [400.0, 100.0, 100.0]], 100.0).unwrap();

    // Out through y = 100 and back in: the tail of the first segment (150 um, two pieces) and the
    // head of the second (270 um, three pieces) outside the box are nodes of no voxel between the
    // pieces inside.
    let (root, out, back) = ([50.0; 3], [50.0, 250.0, 50.0], [350.0, 50.0, 50.0]);
    let raw = arterial(
        root,
        vec![segment(root, out, 5.0), segment(out, back, 5.0)],
        &[back],
    );
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    assert_eq!(graph.roots.len(), 1);
    assert_eq!(outside_inside_entries(&graph).0, 5);
    assert_eq!(outside_inside_entries(&graph).2, 1);
    assert!(reachable(&graph, graph.roots[0].node).iter().all(|&s| s));
    let want = (distance(root, out) + distance(out, back)) / 5.0f64.powi(4);
    let resistance = resistance_from_root(&graph, graph.terminals[0].node);
    assert!(
        (resistance - want).abs() <= 1e-12 * want,
        "{resistance} != {want}"
    );

    // Two branches entering the box from a vessel they share outside it: one root, at the
    // tree's root point.
    let (root, hub) = ([-200.0, 50.0, 50.0], [-100.0, 50.0, 50.0]);
    let (left, right) = ([150.0, 20.0, 50.0], [150.0, 80.0, 50.0]);
    let raw = arterial(
        root,
        vec![
            segment(root, hub, 10.0),
            segment(hub, left, 5.0),
            segment(hub, right, 5.0),
        ],
        &[left, right],
    );
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    assert_eq!(graph.roots.len(), 1);
    assert_eq!(graph.nodes[graph.roots[0].node as usize].voxel, None);
    // The shared vessel of 100 um is one piece outside, the heads of the branches of 100.7 um
    // two each.
    assert_eq!(outside_inside_entries(&graph), (5, 4, 2));
    assert!(reachable(&graph, graph.roots[0].node).iter().all(|&s| s));
    for (terminal, at) in graph.terminals.iter().zip([left, right]) {
        let want = 100.0 / 10.0f64.powi(4) + distance(hub, at) / 5.0f64.powi(4);
        let resistance = resistance_from_root(&graph, terminal.node);
        assert!(
            (resistance - want).abs() <= 1e-12 * want,
            "{resistance} != {want}"
        );
    }

    // Two branches from a root outside, each through a vessel of its own: a root per branch at
    // the root point, each coupled to its branch's first piece outside through its half, so
    // either path from the root point is the Poiseuille sum of its own vessel alone.
    let raw = arterial(
        hub,
        vec![segment(hub, left, 5.0), segment(hub, right, 3.0)],
        &[left, right],
    );
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    assert_eq!(graph.roots.len(), 2);
    assert_eq!(outside_inside_entries(&graph), (4, 4, 2));
    for root in &graph.roots {
        let node = graph.nodes[root.node as usize];
        assert_eq!(node.voxel, None);
        assert!(distance(node.start_um, hub) < 1e-9);
        let want = poiseuille(node.length_um / 2.0, node.radius_um);
        assert!((root.conductance - want).abs() <= 1e-12 * want);
    }
    for (terminal, (at, r)) in graph.terminals.iter().zip([(left, 5.0), (right, 3.0)]) {
        let want = distance(hub, at) / f64::powi(r, 4);
        let resistance = resistance_from_root(&graph, terminal.node);
        assert!(
            (resistance - want).abs() <= 1e-12 * want,
            "{resistance} != {want}"
        );
    }
}

#[test]
fn a_terminal_on_a_face_of_the_box_reached_from_outside_ends_its_vessel_there() {
    // The closed box holds a terminal on any of its faces. One on a lower face, at the end of a
    // segment that comes from outside, ends a vessel of pieces without a voxel; so does one on
    // an upper face reached from beyond it.
    let grid = Grid::new([[0.0; 3], [400.0, 100.0, 100.0]], 100.0).unwrap();
    let r = 10.0;
    for (root, face) in [
        ([-150.0, 50.0, 50.0], [0.0, 50.0, 50.0]),
        ([200.0, -120.0, 50.0], [200.0, 0.0, 50.0]),
        ([550.0, 50.0, 50.0], [400.0, 50.0, 50.0]),
        ([200.0, 50.0, 330.0], [200.0, 50.0, 100.0]),
    ] {
        let raw = arterial(root, vec![segment(root, face, r)], &[face]);
        let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES)
            .unwrap_or_else(|e| panic!("{root:?} to {face:?}: {e}"));
        assert_eq!(graph.roots.len(), 1);
        assert!(graph.nodes.iter().all(|node| node.voxel.is_none()));
        let length = distance(root, face);
        let pieces = (length / 100.0).ceil() as usize;
        assert_eq!(graph.nodes.len(), pieces, "{root:?} to {face:?}");
        let terminal = graph.terminals[0];
        assert_eq!(terminal.node as usize, graph.nodes.len() - 1);
        assert!(distance(graph.nodes[terminal.node as usize].end_um, face) < 1e-9);
        let want = length / r.powi(4);
        let resistance = resistance_from_root(&graph, terminal.node);
        assert!(
            (resistance - want).abs() <= 1e-12 * want,
            "{resistance} != {want}"
        );
    }
    // Along an upper face, which holds no voxel, to a terminal on it: pieces without a voxel.
    let (root, face) = ([50.0, 100.0, 50.0], [350.0, 100.0, 50.0]);
    let raw = arterial(root, vec![segment(root, face, r)], &[face]);
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();
    assert_eq!(graph.nodes.len(), 3);
    assert!(graph.nodes.iter().all(|node| node.voxel.is_none()));
}

#[test]
fn a_tree_branching_outside_the_box_enters_it_three_times_through_nodes_without_voxels() {
    let (grid, raw) = three_entries_vessels();
    let graph = VesselGraph::rasterize(&raw, &grid, MU, VesselGraph::BLOOD_TREES).unwrap();

    // One root per tree, at its root point, and a forest each root reaches all of its tree.
    let trees: Vec<TreeId> = graph.roots.iter().map(|root| root.tree).collect();
    assert_eq!(trees, [TreeId::A, TreeId::P, TreeId::V]);
    assert_eq!(graph.edges.len(), graph.nodes.len() - 3);
    for root in &graph.roots {
        let seen = reachable(&graph, root.node);
        for (n, node) in graph.nodes.iter().enumerate() {
            assert_eq!(seen[n], node.tree == root.tree, "node {n}");
        }
    }

    // A node has the voxel of its midpoint, or none where the midpoint lies outside the box; its
    // volume is its lumen's either way.
    for node in &graph.nodes {
        let voxel = (grid.voxel_of(node.centre_um)).map(|ijk| grid.index(ijk) as u64);
        assert_eq!(node.voxel, voxel, "{node:?}");
        let volume = PI * node.radius_um.powi(2) * node.length_um;
        assert!(
            (node.volume_um3 - volume).abs() <= 1e-12 * volume,
            "{node:?}"
        );
    }

    // The root feeds the vessel the three entries share outside the box, 400 um in four pieces
    // without a voxel, through the half of the first.
    let root = graph.roots[0];
    let shared = graph.nodes[root.node as usize];
    let (a, _, r) = A_SEGMENTS[0];
    assert_eq!(shared.voxel, None);
    let end = [a[0] + 100.0, a[1], a[2]];
    assert!(distance(shared.start_um, a) < 1e-9 && distance(shared.end_um, end) < 1e-9);
    let want = poiseuille(50.0, r);
    assert!((root.conductance - want).abs() <= 1e-12 * want);

    // Outside the box, in pieces of at most a voxel: A0 (400 um, 4 pieces), A1 (283 um, 3), the
    // heads of the three entries A2 (418 um, 5), A3 (212 um, 3) and A4 (247 um, 3), the tail of
    // A5 (335 um, 4) and the head of A6 (345 um, 4) where the tree leaves by 300 um and comes
    // back. The dip of 10 um of A7 and A8 merges into their pieces inside, and A9 leads to nothing
    // inside and is left out. Into the box: the three entries and the way back of A6.
    let (outside, _, entries) = outside_inside_entries(&graph);
    assert_eq!((outside, entries), (26, 4));
    for node in graph.nodes.iter().filter(|n| n.voxel.is_none()) {
        assert!(node.length_um <= VOXEL_UM * (1.0 + 1e-12), "{node:?}");
    }
    let length: f64 = (A_SEGMENTS.iter().enumerate())
        .filter(|(s, _)| !A_LEFT_OUT.contains(s))
        .map(|(_, &(a, b, _))| distance(a, b))
        .sum();
    let got: f64 = (graph.nodes.iter())
        .filter(|n| n.tree == TreeId::A)
        .map(|n| n.length_um)
        .sum();
    assert!((got - length).abs() <= 1e-9 * length, "{got} != {length}");

    // The resistance from the root to each terminal is the Poiseuille sum of its segments.
    for (path, at) in A_PATHS {
        let terminal = (graph.terminals.iter())
            .find(|t| distance(t.at_um, at) < 1e-9)
            .unwrap();
        let want: f64 = (path.iter())
            .map(|&s| distance(A_SEGMENTS[s].0, A_SEGMENTS[s].1) / A_SEGMENTS[s].2.powi(4))
            .sum();
        let resistance = resistance_from_root(&graph, terminal.node);
        assert!(
            (resistance - want).abs() <= 1e-12 * want,
            "{path:?}: {resistance} != {want}"
        );
    }
}

#[test]
fn a_graph_on_a_grid_past_32_bits_places_its_pieces_by_64_bit_voxels() {
    // 200000 x 200000 x 1 voxels of 20 um, 4e10 in all, and no array of them: a segment along x
    // near the far corner, its voxels past 2^32.
    let grid = Grid::new([[0.0; 3], [4e6, 4e6, 20.0]], 20.0).unwrap();
    let (a, b) = (
        [3_999_910.0, 3_999_990.0, 10.0],
        [3_999_990.0, 3_999_990.0, 10.0],
    );
    let graph = VesselGraph::rasterize(
        &arterial(a, vec![segment(a, b, 5.0)], &[]),
        &grid,
        MU,
        VesselGraph::BLOOD_TREES,
    )
    .unwrap();
    assert_eq!(graph.nodes.len(), 5, "voxels 199995 to 199999 along x");
    for node in &graph.nodes {
        let at = grid.voxel_of(node.centre_um).unwrap();
        assert_eq!(node.voxel, Some(grid.index(at) as u64));
        assert!(node.voxel.unwrap() > u64::from(u32::MAX), "{node:?}");
    }
    let pieces = clip_segment(&grid, a, b);
    let last = grid.index([199_999, 199_999, 0]) as u64;
    assert_eq!(pieces.last().map(|p| p.voxel), Some(last));
}
