//! The sweep order of the upwind graph ([`SweepOrder`]): the cells in wavefronts of their depth,
//! each cell after every cell upwind of it, each wavefront's tissue cells in the Morton order of
//! their voxels and then its nodes, and a flow against its pressures refused.

use contracts::{Precision, VoxelOptions};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::transport::TransportPlan;
use voxel::{PerfusionProblem, VoxelError};

mod common;

use common::transport::{ONE, field, on_one_thread, set_10_flow, tube};

/// The cell of each end of every flow of `flow` through `plan`'s problem that runs (above 0),
/// upwind cell first: the tissue faces between two cells, the edges and the well links. Found
/// from the perfusion's own arrays, not from the plan's faces.
fn upwind_pairs(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    plan: &TransportPlan,
) -> Vec<(usize, usize)> {
    let grid = &problem.grid;
    let [nx, ny, _] = grid.dims;
    let stride = [1, nx, nx * ny];
    let mut pairs = Vec::new();
    for (d, fluxes) in flow.face_flux.iter().enumerate() {
        for (v, &q) in fluxes.iter().enumerate() {
            if grid.ijk(v)[d] + 1 == grid.dims[d] {
                continue;
            }
            let w = v + stride[d];
            if let (Some(a), Some(b)) = (plan.cell_of_voxel(v), plan.cell_of_voxel(w)) {
                if q > 0.0 {
                    pairs.push((a, b));
                } else if q < 0.0 {
                    pairs.push((b, a));
                }
            }
        }
    }
    let node = |n: u32| plan.tissue_cells() + n as usize;
    for (e, edge) in problem.graph.edges.iter().enumerate() {
        let q = flow.edge_flow[e];
        if q > 0.0 {
            pairs.push((node(edge.a), node(edge.b)));
        } else if q < 0.0 {
            pairs.push((node(edge.b), node(edge.a)));
        }
    }
    for (w, well) in problem.wells.wells().iter().enumerate() {
        let (voxels, flows) = flow.well_flows(problem, w);
        for (&v, &q) in voxels.iter().zip(&flows) {
            let cell = plan
                .cell_of_voxel(v as usize)
                .expect("a well's voxel is a cell");
            if q > 0.0 {
                pairs.push((node(well.node), cell));
            } else if q < 0.0 {
                pairs.push((cell, node(well.node)));
            }
        }
    }
    pairs
}

/// The key of each cell of `plan` of `problem` in the order of a wavefront: a tissue cell's the
/// Morton key of its voxel (bit `b` of i, j and k at 3 b, 3 b + 1 and 3 b + 2, interleaved a bit
/// at a time here), a node's `u64::MAX` and then its index.
fn wavefront_keys(problem: &PerfusionProblem, plan: &TransportPlan) -> Vec<(u64, usize)> {
    let mut keys = vec![(u64::MAX, 0); plan.cells()];
    for v in 0..problem.grid.len() {
        if let Some(c) = plan.cell_of_voxel(v) {
            let ijk = problem.grid.ijk(v);
            let key = (0..21).fold(0u64, |key, b| {
                (0..3).fold(key, |key, a| {
                    key | ((ijk[a] as u64 >> b) & 1) << (3 * b + a)
                })
            });
            keys[c] = (key, 0);
        }
    }
    for (c, key) in keys.iter_mut().enumerate().skip(plan.tissue_cells()) {
        *key = (u64::MAX, c);
    }
    keys
}

/// The name of the voxel `v` of `problem` as a [`VoxelError::Cycle`] gives it.
fn voxel_name(problem: &PerfusionProblem, v: usize) -> String {
    let [i, j, k] = problem.grid.ijk(v);
    format!("voxel [{i}, {j}, {k}]")
}

#[test]
fn every_upwind_cell_lies_in_an_earlier_wavefront() {
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow(mode);
        let plan = on_one_thread(|| {
            TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()).unwrap()
        });
        let order = plan.order();
        let pairs = upwind_pairs(&problem, &flow, &plan);
        let wells = problem.wells.wells().len();
        let keys = wavefront_keys(&problem, &plan);
        assert!(
            pairs.len() > plan.tissue_cells(),
            "{mode}: {} flows that run",
            pairs.len()
        );
        for &(up, down) in &pairs {
            assert!(
                order.depth_of(up) < order.depth_of(down),
                "{mode}: cell {up} (depth {}) is upwind of cell {down} (depth {})",
                order.depth_of(up),
                order.depth_of(down)
            );
        }
        let mut seen = vec![false; plan.cells()];
        let mut held = 0;
        let mut largest = 0;
        for d in 0..order.depth() {
            let cells = order.wavefront(d);
            assert!(!cells.is_empty(), "{mode}: wavefront {d} is empty");
            assert!(
                (cells.windows(2)).all(|p| keys[p[0] as usize] < keys[p[1] as usize]),
                "{mode}: wavefront {d} is not in the Morton order of its voxels, then its nodes"
            );
            for &c in cells {
                assert!(!seen[c as usize], "{mode}: cell {c} in two wavefronts");
                seen[c as usize] = true;
                assert_eq!(
                    order.depth_of(c as usize) as usize,
                    d,
                    "{mode}: depth of {c}"
                );
            }
            held += cells.len();
            largest = largest.max(cells.len());
        }
        assert_eq!(held, plan.cells(), "{mode}: cells of the wavefronts");
        assert_eq!(
            order.largest_wavefront(),
            largest,
            "{mode}: largest wavefront"
        );
        eprintln!(
            "set 10 {mode} at 1000 um: {} cells, {wells} wells, {} flows, D {}, largest \
             wavefront {largest}",
            plan.cells(),
            pairs.len(),
            order.depth()
        );
    }
}

#[test]
fn a_flow_against_its_pressures_is_refused_naming_both_cells() {
    let (problem, mut flow, field) = set_10_flow("trees");
    let options = VoxelOptions::default();
    let plan = on_one_thread(|| TransportPlan::new(&problem, &flow, &field, &options)).unwrap();
    // The first tissue face between two cells that carries a flow: negated, it runs from the
    // voxel of the lower pressure to that of the higher.
    let grid = &problem.grid;
    let [nx, ny, _] = grid.dims;
    let stride = [1, nx, nx * ny];
    let (v, d) = (0..grid.len())
        .flat_map(|v| (0..3).map(move |d| (v, d)))
        .find(|&(v, d)| {
            grid.ijk(v)[d] + 1 < grid.dims[d]
                && flow.face_flux[d][v] != 0.0
                && plan.cell_of_voxel(v).is_some()
                && plan.cell_of_voxel(v + stride[d]).is_some()
        })
        .expect("an open tissue face");
    let w = v + stride[d];
    let q = flow.face_flux[d][v];
    flow.face_flux[d][v] = -q;
    let (low, high) = if q > 0.0 { (w, v) } else { (v, w) };
    assert!(flow.tissue_pa[low] < flow.tissue_pa[high]);

    // The plan builds its order and refuses the flow.
    let error = on_one_thread(|| TransportPlan::new(&problem, &flow, &field, &options))
        .expect_err("a flow against its pressures");
    let message = error.to_string();
    eprintln!("{message}");
    let VoxelError::Cycle {
        up,
        down,
        up_pa,
        down_pa,
    } = &error
    else {
        panic!("not a cycle: {error}");
    };
    assert_eq!(up, &voxel_name(&problem, low));
    assert_eq!(down, &voxel_name(&problem, high));
    assert_eq!(*up_pa, flow.tissue_pa[low]);
    assert_eq!(*down_pa, flow.tissue_pa[high]);
    assert!(message.contains(&voxel_name(&problem, low)), "{message}");
    assert!(message.contains(&voxel_name(&problem, high)), "{message}");
    assert!(
        message.contains("runs against their pressures: the upwind graph would have a cycle"),
        "{message}"
    );
}

#[test]
fn a_field_without_advection_is_one_wavefront() {
    let (problem, flow, mut field) = set_10_flow("trees");
    field.advection = false;
    let plan = on_one_thread(|| {
        TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()).unwrap()
    });
    let order = plan.order();
    assert_eq!(order.depth(), 1);
    assert_eq!(order.largest_wavefront(), plan.cells());
    // Every cell, the tissue cells in the Morton order of their voxels, then the nodes.
    let keys = wavefront_keys(&problem, &plan);
    let mut all: Vec<u32> = (0..plan.cells() as u32).collect();
    all.sort_by_key(|&c| keys[c as usize]);
    assert_eq!(order.wavefront(0), &all[..]);
}

#[test]
fn the_nodes_of_a_tube_follow_the_flow() {
    let problem = tube(30.0, 1000.0);
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-12).unwrap();
    let field = field(0.0, true, &["A_root"], 1.0);
    let plan = on_one_thread(|| {
        TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()).unwrap()
    });
    let order = plan.order();
    assert_eq!(plan.tissue_cells(), 0, "a tube without tissue");
    // The nodes from the inlet (at x = 100 um) to the outlet (at x = 4100 um).
    let mut nodes: Vec<usize> = (0..problem.graph.nodes.len()).collect();
    nodes.sort_by(|&a, &b| {
        let x = |n: usize| problem.graph.nodes[n].centre_um[0];
        x(a).total_cmp(&x(b))
    });
    let depths: Vec<u32> = nodes.iter().map(|&n| order.depth_of(n)).collect();
    assert!(
        depths.windows(2).all(|p| p[0] < p[1]),
        "depths from inlet to outlet {depths:?}"
    );
    assert!(order.depth() >= 40, "D {}", order.depth());
}
