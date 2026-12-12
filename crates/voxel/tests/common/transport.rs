//! Helpers of the transport tests: the gadoxetate field, the tube and set 10 with their flows,
//! plans at a chosen step and the mass balance.

use std::collections::HashMap;
use std::path::Path;

use contracts::{
    Coefficient, FieldSpec, MeshSource, PERFUSION_RTOL, Perfusion, Phase, Precision, Scene, Study,
    TerminalTree, VoxelOptions, VoxelSpec,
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
/// tests, longer, in a box 3 voxels across ([`tube_in`]).
pub fn tube(r_um: f64, dp: f64) -> PerfusionProblem {
    tube_in(r_um, dp, 3)
}

/// [`tube`] in a box `across` voxels wide along y and z (odd), the vessel along the centres of
/// its middle voxels: a box of at least 9 voxels across holds a vessel of a radius of 3 voxels
/// with a voxel to spare on each side.
pub fn tube_in(r_um: f64, dp: f64, across: usize) -> PerfusionProblem {
    assert!(
        across % 2 == 1,
        "the vessel runs along the centres of the middle voxels"
    );
    let side = 100.0 * across as f64;
    let grid = Grid::new([[0.0; 3], [4200.0, side, side]], 100.0).unwrap();
    let (a_um, b_um) = (
        [100.0, side / 2.0, side / 2.0],
        [4100.0, side / 2.0, side / 2.0],
    );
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
    let mut graph = VesselGraph::rasterize(&raw, &grid, MU, Phase::Blood).unwrap();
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
    let fractions = Fractions::from_lumen_samples(vec![64; grid.len()]).unwrap();
    PerfusionProblem {
        grid,
        face_g: std::array::from_fn(|_| vec![0.0; grid.len()]),
        held_tag: Vec::new(),
        held: Vec::new(),
        wall_faces: Vec::new(),
        wells: Default::default(),
        graph,
        root_pa: vec![dp, 0.0],
        fractions,
        phase: Phase::Blood,
        volume_source: None,
        bile: None,
    }
}

/// The plan of `problem` and `flow` for `field` with `options` and the sweep's step `dt` s,
/// built on one thread.
pub fn plan_at(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    field: &FieldSpec,
    options: &VoxelOptions,
    dt: f64,
) -> TransportPlan {
    on_one_thread(|| TransportPlan::new(problem, flow, field, options)?.with_step(dt)).unwrap()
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

/// The perfusion of the trees study before its calibration (docs/methods/voxel/perfusion.md,
/// "Calibration") on the vessel set `raw`: the tissue's 107.4 um^2 and 5.45e7 um^3/(s Pa) for each
/// arterial terminal alone (the total 5.45e7 times the arterial terminals of `raw`, which the
/// engine divides back to 5.45e7 exactly), in place of those of `perfusion`. The frozen reference
/// extracts of `testdata/voxels/explicit` were recorded with it, and the explicit scheme that
/// wrote them is gone, so the comparisons with them keep it; so do the tests that need a terminal
/// of an inflow tree that drains the tissue, which the calibrated study has none of.
pub fn recorded_perfusion(mut perfusion: Perfusion, raw: &VesselTrees) -> Perfusion {
    let arterial = raw.terminals.iter().filter(|t| t.tree == TreeId::A).count();
    perfusion.k_across = Coefficient::Constant(107.4);
    perfusion.terminal_conductance_total_um3_per_s_pa =
        [(TerminalTree::A, 5.45e7 * arterial as f64)].into();
    perfusion
}

/// [`set_10`] with the perfusion of the frozen explicit references in the trees mode
/// ([`recorded_perfusion`]); the beads study is unchanged.
pub fn set_10_recorded(
    mode: &str,
    voxel_um: f64,
) -> (VoxelSpec, Perfusion, FieldSpec, VesselTrees) {
    let (spec, perfusion, field, raw) = set_10(mode, voxel_um);
    let perfusion = if mode == "trees" {
        recorded_perfusion(perfusion, &raw)
    } else {
        perfusion
    };
    (spec, perfusion, field, raw)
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
    flow_on(set_10(mode, voxel_um), threads)
}

/// [`set_10_flow_at`] with the perfusion of the frozen explicit references ([`set_10_recorded`]).
pub fn set_10_recorded_flow_at(
    mode: &str,
    voxel_um: f64,
) -> (PerfusionProblem, PerfusionSolution, FieldSpec) {
    flow_on(set_10_recorded(mode, voxel_um), 1)
}

/// [`set_10_flow_on`] on the vessel set in the directory `vessels` in place of set 10 (as
/// `scripts/slurm/derive_study.py --vessels` swaps it: set 1000 and set 10000, outside the
/// repository), the study's perfusion and field kept.
pub fn set_10_flow_on_vessels(
    mode: &str,
    voxel_um: f64,
    vessels: &Path,
    threads: usize,
) -> (PerfusionProblem, PerfusionSolution, FieldSpec) {
    let (mut spec, perfusion, field, _) = set_10(mode, voxel_um);
    spec.path = vessels.to_path_buf();
    let raw = VesselTrees::load(&spec.path)
        .unwrap_or_else(|e| panic!("the vessel set {}: {e}", vessels.display()));
    flow_on((spec, perfusion, field, raw), threads)
}

/// The problem of a scene's voxels, perfusion, field and vessels, and its perfusion on `threads`
/// CPU threads.
fn flow_on(
    (spec, perfusion, field, raw): (VoxelSpec, Perfusion, FieldSpec, VesselTrees),
    threads: usize,
) -> (PerfusionProblem, PerfusionSolution, FieldSpec) {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let problem = pool
        .install(|| PerfusionProblem::assemble(&spec, &perfusion, &raw))
        .unwrap();
    let device = Device::Cpu { threads };
    let flow = perfusion::solve(&problem, &device, Precision::Double, PERFUSION_RTOL).unwrap();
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
    let amount = amounts.tissue + amounts.lumen;
    (amount - start - inflow + outflow - totals.continuity) / (start + inflow)
}

/// The diffusion coefficient of the SPT model in um^2/s.
pub const D_SPT: f64 = 700.0;

/// A perfusion solution without any flow for `problem`, which has neither nodes nor wells.
pub fn no_flow(problem: &PerfusionProblem) -> PerfusionSolution {
    let n = problem.grid.len();
    PerfusionSolution {
        tissue_pa: vec![0.0; n].into(),
        node_pa: Vec::new(),
        face_flux: std::array::from_fn(|_| vec![0.0; n]),
        edge_flow: Vec::new(),
        held_flow: vec![0.0; 3],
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

/// A block of `n^3` voxels of `h` um of tissue alone, without flow, beads or trees.
pub fn block(n: usize, h: f64) -> PerfusionProblem {
    block_of([n; 3], h)
}

/// A block of `dims` voxels of `h` um of tissue alone, without flow, beads or trees.
pub fn block_of(dims: [usize; 3], h: f64) -> PerfusionProblem {
    let grid = Grid::new([[0.0; 3], dims.map(|n| n as f64 * h)], h).unwrap();
    assert_eq!(grid.dims, dims, "the block's voxels");
    PerfusionProblem {
        grid,
        face_g: std::array::from_fn(|_| vec![0.0; grid.len()]),
        held_tag: Vec::new(),
        held: Vec::new(),
        wall_faces: Vec::new(),
        wells: Default::default(),
        graph: super::empty_graph(),
        root_pa: Vec::new(),
        fractions: Fractions::new(&grid, &[], &[], false),
        phase: Phase::Blood,
        volume_source: None,
        bile: None,
    }
}

/// A field that is not advected, of the diffusion `d` um^2/s (porosity 0.15), at `initial` mM,
/// held at `inflow` mM on the inflow `tags`.
pub fn still_field(d: f64, initial: f64, tags: &[&str], inflow: f64) -> FieldSpec {
    let mut field = field(initial, false, tags, inflow);
    field.diffusion = Coefficient::Constant(d);
    field
}
