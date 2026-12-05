//! Helpers of the transport tests: the gadoxetate field, the tube and set 10 with their flows,
//! plans at a chosen step and the mass balance.

use std::collections::HashMap;
use std::path::Path;

use contracts::{
    FieldSpec, MeshSource, Perfusion, Precision, Scene, Study, VoxelOptions, VoxelSpec,
};
use rayon::ThreadPoolBuilder;
use vessels::{RawSegment, RawTerminal, RawTree, TreeId, VesselTrees};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::transport::{Transport, TransportPlan};
use voxel::{Device, Fractions, Grid, PerfusionProblem, Root, VesselGraph};

use super::MU;

/// One CPU thread.
pub const ONE: Device = Device::Cpu { threads: 1 };

/// `f` on a rayon pool of one thread.
pub fn on_one_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(f)
}

/// The field of the gadoxetate studies (`diffusion` 300 um^2/s, porosity 0.15) with the
/// `initial` concentration, advected or not, held at `inflow` mM on the inflow `tags`.
pub fn field(initial: f64, advection: bool, tags: &[&str], inflow: f64) -> FieldSpec {
    let boundaries: Vec<String> = (tags.iter())
        .map(|tag| format!(r#"{{"tag": "{tag}", "dirichlet": {inflow}}}"#))
        .collect();
    let text = format!(
        r#"{{"id": "ged", "diffusion": 300.0, "porosity": 0.15, "advection": {advection},
            "initial": {initial}, "boundaries": [{}]}}"#,
        boundaries.join(", ")
    );
    serde_json::from_str(&text).unwrap()
}

/// A point given in um, as the files state it: in mm.
pub fn mm(p_um: [f64; 3]) -> [f64; 3] {
    p_um.map(|x| x / 1000.0)
}

/// A single vessel of radius `r_um` along x from 100 to 4100 um through voxels of 100 um, 40
/// pieces, in a box without tissue, held at `dp` Pa at its root and at 0 at its end (a second
/// root on its last piece, much more conductive than the vessel): the tube of the perfusion
/// tests, longer.
pub fn tube(r_um: f64, dp: f64) -> PerfusionProblem {
    let grid = Grid::new([[0.0; 3], [4200.0, 300.0, 300.0]], 100.0).unwrap();
    let (a_um, b_um) = ([100.0, 150.0, 150.0], [4100.0, 150.0, 150.0]);
    let raw = VesselTrees {
        trees: vec![RawTree {
            id: TreeId::A,
            is_inflow: true,
            root: Some(mm(a_um)),
            segments: vec![RawSegment {
                a: mm(a_um),
                b: mm(b_um),
                volume_l: 0.0,
                radius_mm: Some(r_um / 1000.0),
            }],
        }],
        terminals: vec![RawTerminal {
            tree: TreeId::A,
            row: 0,
            at: mm(b_um),
            pressure_pa: None,
            flow_um3_per_s: None,
            pressure_flow_um3_per_s: None,
        }],
        node_pressures_pa: HashMap::new(),
    };
    let mut graph = VesselGraph::rasterize(&raw, &grid, MU).unwrap();
    assert_eq!(graph.nodes.len(), 40, "pieces of the tube");
    let end = graph.terminals[0].node;
    let g_max = graph
        .edges
        .iter()
        .map(|e| e.conductance)
        .fold(0.0, f64::max);
    graph.roots.push(Root {
        tree: TreeId::A,
        node: end,
        pressure_pa: Some(0.0),
        conductance: 1e12 * g_max,
    });
    let mut fractions = Fractions::new(&grid, &[], false);
    fractions.tissue.fill(0.0);
    PerfusionProblem {
        grid,
        face_g: std::array::from_fn(|_| vec![0.0; grid.len()]),
        bead_pa: [f64::NAN; 4],
        bead_tag: Vec::new(),
        wells: Default::default(),
        graph,
        root_pa: vec![dp, 0.0],
        fractions,
    }
}

/// The plan of `problem` and `flow` for `field` with `options` at its largest stable step: a
/// single level, every cell stepping together.
pub fn plan_at_stable_step(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    field: &FieldSpec,
    options: &VoxelOptions,
) -> TransportPlan {
    let plan = TransportPlan::new(problem, flow, field, options).unwrap();
    let dt = plan.stable_dt();
    assert!(dt.is_finite() && dt > 0.0, "stable step {dt}");
    let plan = plan.with_dt(dt).unwrap();
    assert_eq!(plan.levels().max, 0, "levels at the stable step");
    plan
}

/// The plan of `problem` and `flow` for `field` with `options` at its base step
/// ([`TransportPlan::base_dt`]): the median tissue cell at level 0, faster cells on finer
/// levels.
pub fn plan_at_base_step(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    field: &FieldSpec,
    options: &VoxelOptions,
) -> TransportPlan {
    let plan = TransportPlan::new(problem, flow, field, options).unwrap();
    let dt = plan.base_dt();
    assert!(dt.is_finite() && dt > 0.0, "base step {dt}");
    plan.with_dt(dt).unwrap()
}

/// The study, the scene's voxel grid at `voxel_um` and the vessel set of set 10 in a mode, with
/// the study's field.
pub fn set_10(mode: &str, voxel_um: f64) -> (VoxelSpec, Perfusion, FieldSpec, VesselTrees) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join(format!("vessels_10_ged_{mode}.study.json"))).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = voxel_um;
    let raw = VesselTrees::load(&spec.path).unwrap();
    let field = study.fields[0].clone();
    (spec, study.perfusion.unwrap(), field, raw)
}

/// Set 10 in a mode at `voxel_um`: the problem, its perfusion and the study's field, on one CPU
/// thread.
pub fn set_10_flow_at(
    mode: &str,
    voxel_um: f64,
) -> (PerfusionProblem, PerfusionSolution, FieldSpec) {
    set_10_flow_on(mode, voxel_um, 1)
}

/// [`set_10_flow_at`] on `threads` CPU threads: the same bits as on one (the perfusion's tests of
/// one and four threads).
pub fn set_10_flow_on(
    mode: &str,
    voxel_um: f64,
    threads: usize,
) -> (PerfusionProblem, PerfusionSolution, FieldSpec) {
    let (spec, perfusion, field, raw) = set_10(mode, voxel_um);
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let problem = pool
        .install(|| PerfusionProblem::assemble(&spec, &perfusion, &raw))
        .unwrap();
    let device = Device::Cpu { threads };
    let flow = perfusion::solve(&problem, &device, Precision::Double, 1e-10).unwrap();
    (problem, flow, field)
}

/// Set 10 in a mode at 1000 um: the problem, its perfusion and the study's field.
pub fn set_10_flow(mode: &str) -> (PerfusionProblem, PerfusionSolution, FieldSpec) {
    set_10_flow_at(mode, 1000.0)
}

/// `amount(t) - amount(0) - inflow + outflow - continuity` over `amount(0) + inflow`, the
/// balance of `transport` since its amount was `start`.
pub fn balance(transport: &Transport, start: f64) -> f64 {
    let amounts = transport.amounts().unwrap();
    let totals = transport.boundary().unwrap();
    let inflow: f64 = totals.inflow.iter().sum();
    let outflow: f64 = totals.outflow.iter().sum();
    let amount = amounts.blood + amounts.lumen;
    (amount - start - inflow + outflow - totals.continuity) / (start + inflow)
}
