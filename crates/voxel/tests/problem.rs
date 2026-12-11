//! The perfusion problem: the tissue's face conductances, the beads of the beads mode, the wells
//! of the trees mode and the pressures at the roots.

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::PI;
use std::path::Path;

use contracts::{
    Coefficient, Direction, MeshSource, Perfusion, PressureBoundary, Scene, Study, Table,
    TerminalTree, VoxelSpec, VoxelTerminals,
};
use rayon::ThreadPoolBuilder;
use vessels::{Capsule, RawSegment, RawTerminal, RawTree, TreeId, VesselTrees};
use voxel::fractions::SAMPLES_PER_AXIS;
use voxel::problem::{terminal_tree, well_conductance};
use voxel::{Fractions, Grid, PerfusionProblem, VesselGraph, VoxelError};

mod common;

use common::{WellLinks, wells_of};

/// The viscosity of blood in Pa s, as the set 10 study.
const MU: f64 = 0.0024;

/// The tissue's permeability in um^2, as the set 10 study.
const K: f64 = 107.4;

/// The tissue's hydraulic conductivity `K / mu` in um^2/(Pa s).
const SIGMA: f64 = K / MU;

/// `f` on a rayon pool of `threads` threads, so that a test takes the CPUs it states.
fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(f)
}

/// The problem assembled on one thread.
fn assemble(
    spec: &VoxelSpec,
    perfusion: &Perfusion,
    raw: &VesselTrees,
) -> Result<PerfusionProblem, VoxelError> {
    on_threads(1, || PerfusionProblem::assemble(spec, perfusion, raw))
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

/// A tree rooted at `root_um`.
fn tree(id: TreeId, root_um: [f64; 3], segments: Vec<RawSegment>) -> RawTree {
    RawTree {
        id,
        is_inflow: id != TreeId::V,
        root: Some(mm(root_um)),
        segments,
    }
}

/// A vessel set of `trees` with the terminals at the points given in um, no pressures at its
/// nodes.
fn vessel_set(trees: Vec<RawTree>, terminals_um: &[(TreeId, [f64; 3])]) -> VesselTrees {
    VesselTrees {
        trees,
        terminals: (terminals_um.iter())
            .map(|&(tree, at)| RawTerminal {
                tree,
                row: 0,
                at: mm(at),
                pressure_pa: None,
                flow_um3_per_s: None,
                pressure_flow_um3_per_s: None,
            })
            .collect(),
        node_pressures_pa: HashMap::new(),
    }
}

/// A grid of voxels of 100 um over the box from `lower` to `upper` in um.
fn spec(lower: [f64; 3], upper: [f64; 3], terminals: VoxelTerminals, radius_um: f64) -> VoxelSpec {
    let (bead_um, terminal_ball_um) = match terminals {
        VoxelTerminals::Beads => (Some(radius_um), None),
        VoxelTerminals::Trees => (None, Some(radius_um)),
    };
    VoxelSpec {
        path: Default::default(),
        bounds_um: [lower, upper],
        voxel_um: 100.0,
        terminals,
        bead_um,
        terminal_ball_um,
        carve_lumen: terminals == VoxelTerminals::Trees,
    }
}

/// The perfusion of the set 10 study with the pressures in Pa by tag.
fn perfusion(pressures: &[(&str, f64)]) -> Perfusion {
    Perfusion {
        viscosity: MU,
        k_along: None,
        k_across: Coefficient::Constant(K),
        direction: None,
        terminal_conductance_total_um3_per_s_pa: Default::default(),
        boundaries: (pressures.iter())
            .map(|&(tag, pressure)| PressureBoundary {
                tag: tag.into(),
                pressure,
            })
            .collect(),
    }
}

/// The pressures of the beads mode.
fn bead_pressures() -> Perfusion {
    perfusion(&[
        ("A_terminal", 939.7),
        ("P_terminal", 1113.9),
        ("V_terminal", 540.4),
    ])
}

/// The share of the samples of voxel `index` within `r_um` of `centre_um`: the reference of a
/// ball's overlap, every sample tested.
fn ball_overlap(grid: &Grid, index: usize, centre_um: [f64; 3], r_um: f64) -> f64 {
    let n = SAMPLES_PER_AXIS;
    let ijk = grid.ijk(index);
    let mut inside = 0;
    for c in 0..n {
        for b in 0..n {
            for a in 0..n {
                let x: [f64; 3] = std::array::from_fn(|axis| {
                    let s = [a, b, c][axis];
                    grid.min_um[axis]
                        + (ijk[axis] as f64 + (s as f64 + 0.5) / n as f64) * grid.voxel_um
                });
                let d2: f64 = (0..3).map(|axis| (x[axis] - centre_um[axis]).powi(2)).sum();
                inside += usize::from(d2.sqrt() <= r_um);
            }
        }
    }
    inside as f64 / (n * n * n) as f64
}

/// The weights of a ball of `r_um` around `centre_um` by the reference: each voxel's overlap
/// times its tissue fraction, normalised to sum 1; the voxels of weight 0 left out.
fn reference_weights(
    problem: &PerfusionProblem,
    centre_um: [f64; 3],
    r_um: f64,
) -> Vec<(u64, f64)> {
    let grid = &problem.grid;
    let raw: Vec<(u64, f64)> = (0..grid.len())
        .map(|i| {
            let w = ball_overlap(grid, i, centre_um, r_um) * f64::from(problem.fractions.tissue(i));
            (i as u64, w)
        })
        .filter(|&(_, w)| w > 0.0)
        .collect();
    let sum: f64 = raw.iter().map(|&(_, w)| w).sum();
    raw.into_iter().map(|(i, w)| (i, w / sum)).collect()
}

fn assert_close(actual: f64, expected: f64, rel: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= rel * expected.abs(),
        "{what}: {actual} against {expected}"
    );
}

/// An arterial tree of one thick vessel along z from `[1000, 1000, 100]` to the terminal at
/// `[1000, 1000, 1000]` um, of radius 250 um, in a box of 20 voxels of 100 um per axis: the
/// voxels along its axis are wholly lumen. Terminal balls of `ball_um`.
fn thick_vessel(ball_um: f64) -> (VoxelSpec, Perfusion, VesselTrees) {
    let terminal = [1000.0, 1000.0, 1000.0];
    let raw = vessel_set(
        vec![tree(
            TreeId::A,
            [1000.0, 1000.0, 100.0],
            vec![segment([1000.0, 1000.0, 100.0], terminal, 250.0)],
        )],
        &[(TreeId::A, terminal)],
    );
    let spec = spec([0.0; 3], [2000.0; 3], VoxelTerminals::Trees, ball_um);
    (
        spec,
        perfusion(&[("A_root", 1000.0), ("V_root", 500.0)]),
        raw,
    )
}

#[test]
fn well_conductance_matches_the_formula_and_refuses_small_balls() {
    for (r_w, ball_r) in [(10.0, 20.0), (10.0, 1200.0), (250.0, 600.0), (3.5, 7.0)] {
        let expected = 4.0 * PI * SIGMA / (1.0 / r_w - 6.0 / (5.0 * ball_r));
        let g = well_conductance(SIGMA, r_w, ball_r).unwrap();
        assert_close(g, expected, 1e-14, &format!("r_w {r_w}, ball {ball_r}"));
    }
    // The ball's mean pressure is that of the point source at 5/6 of its radius, so a ball of
    // radius r_e 6/5 has the conductance of the shell from r_w to r_e.
    let (r_w, r_e) = (10.0, 50.0);
    let shell = 4.0 * PI * SIGMA / (1.0 / r_w - 1.0 / r_e);
    let g = well_conductance(SIGMA, r_w, r_e * 6.0 / 5.0).unwrap();
    assert_close(g, shell, 1e-14, "the shell to r_e");

    for (r_w, ball_r) in [(10.0, 19.999), (10.0, 12.0), (10.0, 5.0)] {
        let error = well_conductance(SIGMA, r_w, ball_r)
            .unwrap_err()
            .to_string();
        assert!(error.contains(&format!("{ball_r}")), "{error}");
        assert!(error.contains(&format!("{r_w}")), "{error}");
    }
    for (sigma, r_w, ball_r) in [
        (0.0, 10.0, 100.0),
        (f64::NAN, 10.0, 100.0),
        (SIGMA, 0.0, 100.0),
        (SIGMA, f64::INFINITY, 100.0),
        (SIGMA, 10.0, f64::NAN),
    ] {
        assert!(
            well_conductance(sigma, r_w, ball_r).is_err(),
            "{sigma} {r_w} {ball_r}"
        );
    }
}

#[test]
fn ball_weights_sum_to_one_and_skip_lumen_voxels() {
    let ball_um = 600.0;
    let (spec, perfusion, raw) = thick_vessel(ball_um);
    let problem = assemble(&spec, &perfusion, &raw).unwrap();
    assert_eq!(problem.wells.len(), 1);
    let wells = wells_of(&problem);
    let well = &wells[0];
    let terminal = &problem.graph.terminals[0];
    assert_eq!(well.terminal, 0);
    assert_eq!(well.node, terminal.node);
    assert_eq!(well.voxels.len(), well.g.len());

    let g = well_conductance(SIGMA, 250.0, ball_um).unwrap();
    assert_close(well.g.iter().sum(), g, 1e-12, "the well's conductance");

    // The ball reaches wholly lumen voxels, and the well takes none of them.
    let tissue = problem.fractions.tissue_values();
    let lumen_in_ball = (0..problem.grid.len())
        .filter(|&i| {
            tissue[i] == 0.0 && ball_overlap(&problem.grid, i, terminal.at_um, ball_um) > 0.0
        })
        .count();
    assert!(lumen_in_ball > 0);
    assert!(well.voxels.iter().all(|&v| tissue[v as usize] > 0.0));
    assert!(well.g.iter().all(|&g| g > 0.0));

    let weights = reference_weights(&problem, terminal.at_um, ball_um);
    assert_eq!(weights.len(), well.voxels.len());
    for (&(voxel, w), (&v, &g_v)) in weights.iter().zip(well.voxels.iter().zip(&well.g)) {
        assert_eq!(voxel, v);
        assert_close(g_v, g * w, 1e-12, &format!("voxel {v}"));
    }
}

#[test]
fn a_ball_reaching_the_box_face_renormalises_its_weights() {
    // A terminal on the lower x face of the box, and the same terminal inside a box 10 voxels
    // longer to -x: the ball's centre lies on a plane of voxel faces, so the half inside the
    // smaller box is a mirror of the other and holds half the weight in the larger one.
    let ball_um = 450.0;
    let terminal = [0.0, 1000.0, 1000.0];
    let raw = vessel_set(
        vec![tree(
            TreeId::A,
            [500.0, 1000.0, 1000.0],
            vec![segment([500.0, 1000.0, 1000.0], terminal, 20.0)],
        )],
        &[(TreeId::A, terminal)],
    );
    let perfusion = perfusion(&[("A_root", 1000.0), ("V_root", 500.0)]);
    let mut face = spec([0.0; 3], [2000.0; 3], VoxelTerminals::Trees, ball_um);
    face.carve_lumen = false;
    let mut inner = face.clone();
    inner.bounds_um[0][0] = -1000.0;
    let clipped = assemble(&face, &perfusion, &raw).unwrap();
    let whole = assemble(&inner, &perfusion, &raw).unwrap();
    let (clipped, whole) = (&wells_of(&clipped)[0], &wells_of(&whole)[0]);

    let g = well_conductance(SIGMA, 20.0, ball_um).unwrap();
    assert_close(clipped.g.iter().sum(), g, 1e-12, "the clipped well");
    assert_close(whole.g.iter().sum(), g, 1e-12, "the whole well");
    assert_eq!(2 * clipped.voxels.len(), whole.voxels.len());

    let face_grid = Grid::new(face.bounds_um, 100.0).unwrap();
    let inner_grid = Grid::new(inner.bounds_um, 100.0).unwrap();
    let in_whole: HashMap<u64, f64> = whole
        .voxels
        .iter()
        .copied()
        .zip(whole.g.iter().copied())
        .collect();
    for (&v, &g_v) in clipped.voxels.iter().zip(&clipped.g) {
        let [i, j, k] = face_grid.ijk(v as usize);
        let mirror = inner_grid.index([i + 10, j, k]) as u64;
        assert_close(g_v, 2.0 * in_whole[&mirror], 1e-12, &format!("voxel {v}"));
    }
}

#[test]
fn a_ball_without_tissue_is_an_error_naming_the_terminal() {
    // The arterial terminal lies in the lumen of a venous vessel of radius 700 um, which fills
    // every voxel its ball of 300 um reaches.
    let terminal = [1000.0, 1000.0, 1000.0];
    let raw = vessel_set(
        vec![
            tree(
                TreeId::A,
                [1000.0, 1000.0, 1200.0],
                vec![segment([1000.0, 1000.0, 1200.0], terminal, 20.0)],
            ),
            tree(
                TreeId::V,
                [200.0, 1000.0, 1000.0],
                vec![segment(
                    [200.0, 1000.0, 1000.0],
                    [1800.0, 1000.0, 1000.0],
                    700.0,
                )],
            ),
        ],
        &[(TreeId::A, terminal)],
    );
    let spec = spec([0.0; 3], [2000.0; 3], VoxelTerminals::Trees, 300.0);
    let perfusion = perfusion(&[("A_root", 1000.0), ("V_root", 500.0)]);
    let error = assemble(&spec, &perfusion, &raw).unwrap_err();
    let VoxelError::Terminal { tree, at_um, .. } = &error else {
        panic!("{error}");
    };
    assert_eq!((*tree, *at_um), (TreeId::A, terminal));
    assert!(error.to_string().contains("tissue"), "{error}");
}

#[test]
fn bead_voxels_fill_the_bead_volume() {
    let bead_um = 600.0;
    let terminal = [1523.0, 1491.0, 1508.0];
    let raw = vessel_set(
        vec![tree(
            TreeId::A,
            [100.0, 1537.0, 1511.0],
            vec![segment([100.0, 1537.0, 1511.0], terminal, 20.0)],
        )],
        &[(TreeId::A, terminal)],
    );
    let spec = spec([0.0; 3], [3000.0; 3], VoxelTerminals::Beads, bead_um);
    let problem = assemble(&spec, &bead_pressures(), &raw).unwrap();

    let beads: Vec<usize> = (0..problem.grid.len())
        .filter(|&i| problem.held_tag[i] != 0)
        .collect();
    let volume = beads.len() as f64 * problem.grid.voxel_volume_um3();
    let sphere = 4.0 / 3.0 * PI * bead_um.powi(3);
    assert!(
        (volume / sphere - 1.0).abs() < 0.05,
        "{volume} against {sphere}"
    );
    assert_eq!(problem.held_tag.len(), problem.grid.len());
    assert_eq!(bits(&held_pa(&problem)), bits(&[939.7, 1113.9, 540.4]));
    for i in 0..problem.grid.len() {
        let centre = problem.grid.centre_um(problem.grid.ijk(i));
        let d2: f64 = (0..3).map(|a| (centre[a] - terminal[a]).powi(2)).sum();
        let expected = if d2.sqrt() <= bead_um { 1 } else { 0 };
        assert_eq!(problem.held_tag[i], expected, "voxel {i}");
    }
    // Beads do not simulate the trees, nor carve their lumen.
    assert!(problem.graph.nodes.is_empty() && problem.graph.terminals.is_empty());
    assert!(problem.wells.is_empty() && problem.root_pa.is_empty());
    assert!(problem.fractions.tissue_values().iter().all(|&t| t == 1.0));
}

#[test]
fn a_bead_without_a_voxel_centre_is_an_error_naming_the_terminal() {
    // A bead of 30 um at a corner of voxels, 87 um from the nearest centre.
    let terminal = [1000.0, 1000.0, 1000.0];
    let raw = vessel_set(
        vec![tree(
            TreeId::P,
            [200.0, 1000.0, 1000.0],
            vec![segment([200.0, 1000.0, 1000.0], terminal, 20.0)],
        )],
        &[(TreeId::P, terminal)],
    );
    let spec = spec([0.0; 3], [2000.0; 3], VoxelTerminals::Beads, 30.0);
    let error = assemble(&spec, &bead_pressures(), &raw).unwrap_err();
    let VoxelError::Terminal { tree, at_um, .. } = &error else {
        panic!("{error}");
    };
    assert_eq!((*tree, *at_um), (TreeId::P, terminal));
    assert!(error.to_string().contains("voxel centre"), "{error}");
}

#[test]
fn a_voxel_in_beads_of_two_trees_takes_the_nearer_bead() {
    let (a, v) = ([1000.0, 1000.0, 1000.0], [1300.0, 1000.0, 1000.0]);
    let raw = vessel_set(
        vec![
            tree(
                TreeId::A,
                [200.0, 1000.0, 1000.0],
                vec![segment([200.0, 1000.0, 1000.0], a, 20.0)],
            ),
            tree(
                TreeId::V,
                [1800.0, 1000.0, 1000.0],
                vec![segment([1800.0, 1000.0, 1000.0], v, 20.0)],
            ),
        ],
        &[(TreeId::A, a), (TreeId::V, v)],
    );
    let spec = spec([0.0; 3], [2000.0; 3], VoxelTerminals::Beads, 250.0);
    let problem = assemble(&spec, &bead_pressures(), &raw).unwrap();
    let grid = &problem.grid;
    let distance = |p: [f64; 3], q: [f64; 3]| -> f64 {
        (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt()
    };
    let mut both = 0;
    for i in 0..grid.len() {
        let c = grid.centre_um(grid.ijk(i));
        let (da, dv) = (distance(c, a), distance(c, v));
        let (expected, pa) = match (da <= 250.0, dv <= 250.0) {
            (true, true) => {
                both += 1;
                if da <= dv { (1, 939.7) } else { (3, 540.4) }
            }
            (true, false) => (1, 939.7),
            (false, true) => (3, 540.4),
            (false, false) => (0, f64::NAN),
        };
        let tag = problem.held_tag[i];
        assert_eq!(tag, expected, "voxel {i}");
        if tag != 0 {
            assert_eq!(
                problem.held_pa(tag).to_bits(),
                f64::to_bits(pa),
                "voxel {i}"
            );
        }
    }
    assert!(both > 0);
}

#[test]
fn faces_into_full_lumen_voxels_are_closed() {
    let (spec, perfusion, raw) = thick_vessel(600.0);
    let problem = assemble(&spec, &perfusion, &raw).unwrap();
    let grid = &problem.grid;
    let tissue = problem.fractions.tissue_values();
    let mut closed_by_lumen = 0;
    let mut open = 0;
    for d in 0..3 {
        assert_eq!(problem.face_g[d].len(), grid.len());
        for i in 0..grid.len() {
            let ijk = grid.ijk(i);
            let g = problem.face_g[d][i];
            if ijk[d] + 1 == grid.dims[d] {
                assert_eq!(g, 0.0, "the upper box face of voxel {i} along {d}");
                continue;
            }
            let mut next = ijk;
            next[d] += 1;
            let (a, b) = (f64::from(tissue[i]), f64::from(tissue[grid.index(next)]));
            if a == 0.0 || b == 0.0 {
                assert_eq!(g, 0.0, "voxel {i} along {d}");
                closed_by_lumen += usize::from(a + b > 0.0);
            } else {
                let mean = 2.0 * a * b / (a + b);
                // `sigma A / dx` with `A = dx^2`, dx = 100 um.
                assert_close(g, SIGMA * 100.0 * mean, 1e-14, "a face");
                open += 1;
            }
        }
    }
    // Faces between tissue and full lumen, and faces between partly carved voxels.
    assert!(closed_by_lumen > 0);
    assert!(open > 0);
    let partial = |i: usize| tissue[i] > 0.0 && tissue[i] < 1.0;
    assert!((0..grid.len()).any(partial));
}

#[test]
fn overlapping_balls_both_couple() {
    // Two terminals one voxel apart, branching off one vessel, with balls of 300 um.
    let ball_um = 300.0;
    let fork = [1000.0, 1000.0, 800.0];
    let (left, right) = ([950.0, 1000.0, 1000.0], [1050.0, 1000.0, 1000.0]);
    let raw = vessel_set(
        vec![tree(
            TreeId::A,
            [1000.0, 1000.0, 200.0],
            vec![
                segment([1000.0, 1000.0, 200.0], fork, 30.0),
                segment(fork, left, 20.0),
                segment(fork, right, 20.0),
            ],
        )],
        &[(TreeId::A, left), (TreeId::A, right)],
    );
    let spec = spec([0.0; 3], [2000.0; 3], VoxelTerminals::Trees, ball_um);
    let perfusion = perfusion(&[("A_root", 1000.0), ("V_root", 500.0)]);
    let problem = assemble(&spec, &perfusion, &raw).unwrap();
    assert_eq!(problem.wells.len(), 2);
    let g = well_conductance(SIGMA, 20.0, ball_um).unwrap();
    let wells = wells_of(&problem);
    let sets: Vec<BTreeSet<u64>> = (wells.iter())
        .map(|w: &WellLinks| w.voxels.iter().copied().collect())
        .collect();
    for (n, (well, at)) in wells.iter().zip([left, right]).enumerate() {
        assert_eq!(well.terminal, n as u32);
        assert_close(well.g.iter().sum(), g, 1e-12, "a well");
        let expected: Vec<u64> = (reference_weights(&problem, at, ball_um).into_iter())
            .map(|(v, _)| v)
            .collect();
        assert_eq!(well.voxels, expected);
    }
    assert_ne!(wells[0].node, wells[1].node);
    let shared = sets[0].intersection(&sets[1]).count();
    assert!(shared > sets[0].len() / 2, "{shared} of {}", sets[0].len());
}

#[test]
fn root_pressures_take_the_study_override_else_the_vessel_set() {
    let (spec, _, mut raw) = thick_vessel(600.0);
    let root = raw.trees[0].root.unwrap();
    raw.node_pressures_pa
        .insert((TreeId::A, root.map(f64::to_bits)), 1234.5);

    let from_set = assemble(&spec, &perfusion(&[("V_root", 500.0)]), &raw).unwrap();
    assert_eq!(from_set.graph.roots.len(), 1);
    assert_eq!(from_set.root_pa, vec![1234.5]);
    let overridden = perfusion(&[("A_root", 999.0), ("V_root", 500.0)]);
    assert_eq!(
        assemble(&spec, &overridden, &raw).unwrap().root_pa,
        vec![999.0]
    );

    raw.node_pressures_pa.clear();
    let error = assemble(&spec, &perfusion(&[("V_root", 500.0)]), &raw)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tree A") && error.contains("A_root"),
        "{error}"
    );
}

#[test]
fn a_permeability_by_map_or_direction_is_refused() {
    let (spec, good, raw) = thick_vessel(600.0);
    let refused = |change: &dyn Fn(&mut Perfusion), what: &str| {
        let mut perfusion = good.clone();
        change(&mut perfusion);
        let error = assemble(&spec, &perfusion, &raw).unwrap_err();
        assert!(matches!(error, VoxelError::Contract(_)), "{what}: {error}");
        let message = error.to_string();
        assert!(message.contains(what), "{what}: {message}");
    };
    refused(
        &|p| {
            p.k_across = Coefficient::Table(Table {
                map: "zonation".into(),
                points: vec![[0.0, 1.0], [1.0, 2.0]],
            })
        },
        "perfusion.k_across",
    );
    refused(
        &|p| {
            p.k_along = Some(Coefficient::Constant(2.0 * K));
            p.direction = Some(Direction {
                map: "zonation".into(),
                g0: 1e-3,
            });
        },
        "perfusion.direction",
    );
    refused(
        &|p| p.k_along = Some(Coefficient::Constant(2.0 * K)),
        "perfusion.k_along",
    );
}

#[test]
fn a_permeability_or_viscosity_not_finite_and_positive_is_refused() {
    let (spec, good, raw) = thick_vessel(600.0);
    for (k, mu) in [
        (0.0, MU),
        (-K, MU),
        (f64::NAN, MU),
        (K, 0.0),
        (K, f64::INFINITY),
    ] {
        let mut perfusion = good.clone();
        perfusion.k_across = Coefficient::Constant(k);
        perfusion.viscosity = mu;
        let error = assemble(&spec, &perfusion, &raw).unwrap_err();
        assert!(
            matches!(error, VoxelError::Contract(_)),
            "{k} {mu}: {error}"
        );
        let what = if k == K { "viscosity" } else { "k_across" };
        assert!(error.to_string().contains(what), "{k} {mu}: {error}");
    }
}

#[test]
fn a_terminal_conductance_lies_in_series_with_its_trees_wells() {
    // The well's conductances sum to the series of the well conductance and the terminal's,
    // split by the same weights; a tree left out keeps its well alone.
    let ball_um = 600.0;
    let (spec, mut perfusion, raw) = thick_vessel(ball_um);
    let alone = assemble(&spec, &perfusion, &raw).unwrap();
    let g_well = well_conductance(SIGMA, 250.0, ball_um).unwrap();
    let g_terminal = 0.25 * g_well;
    perfusion
        .terminal_conductance_total_um3_per_s_pa
        .insert(TerminalTree::A, g_terminal);
    let series = assemble(&spec, &perfusion, &raw).unwrap();
    let (alone, series) = (&wells_of(&alone)[0], &wells_of(&series)[0]);
    assert_eq!(alone.voxels, series.voxels);
    assert_close(
        series.g.iter().sum(),
        0.2 * g_well,
        1e-12,
        "1 / (1 / G + 4 / G)",
    );
    for (a, s) in alone.g.iter().zip(&series.g) {
        assert_close(*s, 0.2 * a, 1e-12, "a voxel's share");
    }
    // A total of a tree the vessel set has no terminal of is refused, naming the tree.
    perfusion
        .terminal_conductance_total_um3_per_s_pa
        .insert(TerminalTree::P, g_terminal);
    let error = assemble(&spec, &perfusion, &raw).unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    assert!(
        error.to_string().contains(
            "perfusion.terminal_conductance_total_um3_per_s_pa: tree 'P' has a total but the \
             vessel set has no terminal of it"
        ),
        "{error}"
    );
}

#[test]
fn a_trees_total_is_shared_by_its_terminals() {
    // Two arterial terminals and a portal one, each at the end of its own vessel: the arterial
    // total gives each arterial terminal half of it, in series with its well, and leaves the
    // portal well alone.
    let ball_um = 400.0;
    let (a1, a2, p) = (
        [1000.0, 1000.0, 1000.0],
        [3000.0, 1000.0, 1000.0],
        [2000.0, 1000.0, 1000.0],
    );
    let raw = vessel_set(
        vec![
            tree(
                TreeId::A,
                [2000.0, 1000.0, 100.0],
                vec![
                    segment([2000.0, 1000.0, 100.0], [2000.0, 1000.0, 400.0], 60.0),
                    segment([2000.0, 1000.0, 400.0], a1, 50.0),
                    segment([2000.0, 1000.0, 400.0], a2, 50.0),
                ],
            ),
            tree(
                TreeId::P,
                [2000.0, 1000.0, 1900.0],
                vec![segment([2000.0, 1000.0, 1900.0], p, 50.0)],
            ),
        ],
        &[(TreeId::A, a1), (TreeId::A, a2), (TreeId::P, p)],
    );
    let spec = spec(
        [0.0; 3],
        [4000.0, 2000.0, 2000.0],
        VoxelTerminals::Trees,
        ball_um,
    );
    let mut perfusion = perfusion(&[("A_root", 1000.0), ("P_root", 800.0), ("V_root", 500.0)]);
    let alone = assemble(&spec, &perfusion, &raw).unwrap();
    let g_terminal = 1e5;
    perfusion
        .terminal_conductance_total_um3_per_s_pa
        .insert(TerminalTree::A, 2.0 * g_terminal);
    let shared = assemble(&spec, &perfusion, &raw).unwrap();
    let terminals = &shared.graph.terminals;
    let (alone, shared) = (wells_of(&alone), wells_of(&shared));
    assert_eq!(alone.len(), 3);
    for (a, s) in alone.iter().zip(&shared) {
        let tree = terminals[a.terminal as usize].tree;
        let g_well: f64 = a.g.iter().sum();
        let expected = match tree {
            TreeId::A => 1.0 / (1.0 / g_well + 1.0 / g_terminal),
            _ => g_well,
        };
        assert_close(s.g.iter().sum(), expected, 1e-12, &format!("{tree:?}"));
        if tree != TreeId::A {
            assert_eq!(s, a, "the portal well");
        }
    }
}

#[test]
fn terminal_conductances_are_refused_in_the_beads_mode() {
    let terminal = [1000.0, 1000.0, 1000.0];
    let raw = vessel_set(
        vec![tree(
            TreeId::A,
            [200.0, 1000.0, 1000.0],
            vec![segment([200.0, 1000.0, 1000.0], terminal, 20.0)],
        )],
        &[(TreeId::A, terminal)],
    );
    let spec = spec([0.0; 3], [2000.0; 3], VoxelTerminals::Beads, 300.0);
    let mut perfusion = bead_pressures();
    perfusion
        .terminal_conductance_total_um3_per_s_pa
        .insert(TerminalTree::A, 1e8);
    let error = assemble(&spec, &perfusion, &raw).unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    assert!(
        error
            .to_string()
            .contains("perfusion.terminal_conductance_total_um3_per_s_pa"),
        "{error}"
    );
}

#[test]
fn a_missing_bead_pressure_is_an_error_naming_the_tag() {
    let terminal = [1000.0, 1000.0, 1000.0];
    let raw = vessel_set(
        vec![tree(
            TreeId::A,
            [200.0, 1000.0, 1000.0],
            vec![segment([200.0, 1000.0, 1000.0], terminal, 20.0)],
        )],
        &[(TreeId::A, terminal)],
    );
    let spec = spec([0.0; 3], [2000.0; 3], VoxelTerminals::Beads, 300.0);
    for missing in ["A_terminal", "P_terminal", "V_terminal"] {
        let mut perfusion = bead_pressures();
        perfusion.boundaries.retain(|b| b.tag != missing);
        let error = assemble(&spec, &perfusion, &raw).unwrap_err();
        assert!(
            matches!(error, VoxelError::Contract(_)),
            "{missing}: {error}"
        );
        assert!(error.to_string().contains(missing), "{missing}: {error}");
    }
}

#[test]
fn a_terminal_ball_smaller_than_a_voxel_is_refused() {
    // 50 um is twice the vessel's 20 um and more, but half a voxel.
    let terminal = [1000.0, 1000.0, 1000.0];
    let raw = vessel_set(
        vec![tree(
            TreeId::A,
            [200.0, 1000.0, 1000.0],
            vec![segment([200.0, 1000.0, 1000.0], terminal, 20.0)],
        )],
        &[(TreeId::A, terminal)],
    );
    let spec = spec([0.0; 3], [2000.0; 3], VoxelTerminals::Trees, 50.0);
    let perfusion = perfusion(&[("A_root", 1000.0), ("V_root", 500.0)]);
    let error = assemble(&spec, &perfusion, &raw).unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    let message = error.to_string();
    assert!(
        message.contains("terminal_ball_um 50 um") && message.contains("voxel_um 100 um"),
        "{message}"
    );
    // A ball of one voxel is enough.
    let mut spec = spec;
    spec.terminal_ball_um = Some(100.0);
    assert_eq!(assemble(&spec, &perfusion, &raw).unwrap().wells.len(), 1);
}

/// The study, the scene's voxel grid at `voxel_um` and the vessel set of set 10 in a mode, as
/// the testdata ship them but for the voxel size.
fn set_10(mode: &str, voxel_um: f64) -> (VoxelSpec, Perfusion, VesselTrees) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join(format!("vessels_10_ged_{mode}.study.json"))).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = voxel_um;
    let raw = VesselTrees::load(&spec.path).unwrap();
    (spec, study.perfusion.unwrap(), raw)
}

#[test]
fn set_10_assembles_in_both_modes() {
    let (spec, perfusion, raw) = set_10("beads", 1000.0);
    let bead_um = spec.bead_um.unwrap();
    let beads = assemble(&spec, &perfusion, &raw).unwrap();
    let terminals = raw.terminals.iter().filter(|t| t.tree != TreeId::B).count();
    assert_eq!(bits(&held_pa(&beads)), bits(&[939.7, 1113.9, 540.4]));
    for tag in 1..=3 {
        assert!(beads.held_tag.contains(&tag), "tag {tag}");
    }

    let (spec, perfusion, raw) = set_10("trees", 1000.0);
    let ball_um = spec.terminal_ball_um.unwrap();
    let trees = assemble(&spec, &perfusion, &raw).unwrap();
    assert_eq!(trees.wells.len(), terminals);
    assert_eq!(trees.graph.terminals.len(), terminals);
    assert!(trees.held.is_empty());
    assert!(trees.held_tag.is_empty());
    assert_eq!(trees.root_pa.len(), 3);
    for (root, &pa) in trees.graph.roots.iter().zip(&trees.root_pa) {
        match root.tree {
            TreeId::V => assert_eq!(pa, 540.4),
            _ => assert_eq!(Some(pa), root.pressure_pa, "{:?}", root.tree),
        }
    }
    // The calibrated study gives every tree a total terminal conductance, which each of its
    // terminals takes a share of in series with its well, and the tissue its own permeability.
    let totals = &perfusion.terminal_conductance_total_um3_per_s_pa;
    assert_eq!(
        totals.keys().collect::<Vec<_>>(),
        [&TerminalTree::A, &TerminalTree::P, &TerminalTree::V]
    );
    let series: HashMap<TerminalTree, f64> = (totals.iter())
        .map(|(&tree, &total)| {
            let count = (trees.graph.terminals.iter())
                .filter(|t| terminal_tree(t.tree) == Some(tree))
                .count();
            assert_eq!(count, 11, "set 10's terminals of {tree:?}");
            (tree, total / count as f64)
        })
        .collect();
    let Coefficient::Constant(k) = perfusion.k_across else {
        panic!("the trees study has a uniform permeability");
    };
    let sigma = k / perfusion.viscosity;
    for well in &wells_of(&trees) {
        let terminal = &trees.graph.terminals[well.terminal as usize];
        let mut g = well_conductance(sigma, terminal.radius_um, ball_um).unwrap();
        if let Some(g_terminal) = terminal_tree(terminal.tree).and_then(|t| series.get(&t)) {
            g = 1.0 / (1.0 / g + 1.0 / g_terminal);
        }
        assert_close(well.g.iter().sum(), g, 1e-12, "a well of set 10");
    }

    // The beads lie at the graph's terminals with the graph's vessel radii: each voxel takes the
    // deepest bead holding its centre, the first of equals.
    let grid = &beads.grid;
    for (i, &tag) in beads.held_tag.iter().enumerate() {
        let centre = grid.centre_um(grid.ijk(i));
        let mut expected = (0u8, f64::INFINITY);
        for terminal in &trees.graph.terminals {
            let r = terminal.radius_um.max(bead_um);
            let d2: f64 = (0..3)
                .map(|a| (centre[a] - terminal.at_um[a]).powi(2))
                .sum();
            let depth = d2.sqrt() - r;
            if depth <= 0.0 && depth < expected.1 {
                let tag = match terminal.tree {
                    TreeId::A => 1,
                    TreeId::P => 2,
                    _ => 3,
                };
                expected = (tag, depth);
            }
        }
        assert_eq!(tag, expected.0, "voxel {i}");
    }
}

#[test]
fn the_trees_testdata_scene_assembles() {
    // The testdata studies and scenes as shipped, at 1000 um: the rules of the problem (a
    // terminal ball at least twice its vessel's radius, a voxel centre in each bead) hold for
    // them.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    for mode in ["trees", "beads"] {
        let study = Study::load(dir.join(format!("vessels_10_ged_{mode}.study.json"))).unwrap();
        let scene = Scene::load(&study.scene).unwrap();
        contracts::check_voxels(&study, &scene).unwrap();
        let MeshSource::Voxels(mut spec) = scene.mesh else {
            panic!("not a voxels scene");
        };
        spec.voxel_um = 1000.0;
        let raw = VesselTrees::load(&spec.path).unwrap();
        if let Err(error) = assemble(&spec, study.perfusion.as_ref().unwrap(), &raw) {
            panic!("{mode}: {error}");
        }
    }
}

/// The bits of each value, to compare arrays that hold NaN.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

/// The pressures of the problem's held boundaries, in their order.
fn held_pa(problem: &PerfusionProblem) -> Vec<f64> {
    problem.held.iter().map(|held| held.pressure_pa).collect()
}

#[test]
fn assemble_is_bitwise_alike_on_one_and_three_threads() {
    for mode in ["beads", "trees"] {
        let (spec, perfusion, raw) = set_10(mode, 1000.0);
        let one = assemble(&spec, &perfusion, &raw).unwrap();
        let three = on_threads(3, || PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap();
        for d in 0..3 {
            assert_eq!(bits(&one.face_g[d]), bits(&three.face_g[d]), "{mode}");
        }
        assert_eq!(one.held, three.held, "{mode}");
        assert_eq!(one.held_tag, three.held_tag, "{mode}");
        // Wells and root pressures hold no NaN, so equal values are equal bits.
        assert_eq!(one.wells, three.wells, "{mode}");
        assert_eq!(bits(&one.root_pa), bits(&three.root_pa), "{mode}");
        assert_eq!(one.fractions, three.fractions, "{mode}");
        assert_eq!(one.graph, three.graph, "{mode}");
    }
}

/// The lumen of the segments of the trees `trees` of `raw` as capsules in um, of the radius the
/// file states or, where it states none, that of a cylinder of the segment's volume and length.
fn capsules_of(raw: &VesselTrees, trees: &[TreeId]) -> Vec<Capsule> {
    let um = |p: [f64; 3]| p.map(|x| 1000.0 * x);
    (raw.trees.iter())
        .filter(|tree| trees.contains(&tree.id))
        .flat_map(|tree| &tree.segments)
        .map(|s| {
            let (a, b) = (um(s.a), um(s.b));
            let length_mm = (0..3)
                .map(|i| (s.b[i] - s.a[i]).powi(2))
                .sum::<f64>()
                .sqrt();
            let r = (s.radius_mm.map(|r| 1000.0 * r))
                .unwrap_or_else(|| vessels::radius_um(s.volume_l, length_mm));
            Capsule { a, b, r }
        })
        .collect()
}

/// The lumen volume in um^3 of `fractions` on `grid`: the voxels' lumen fractions summed (each a
/// multiple of 1/64, so the sum in double is exact) times the voxel volume.
fn lumen_um3(grid: &Grid, fractions: &Fractions) -> f64 {
    let sum: f64 = (0..fractions.len())
        .map(|v| f64::from(fractions.lumen(v)))
        .sum();
    sum * grid.voxel_um.powi(3)
}

#[test]
fn the_biliary_lumen_is_carved_from_the_tissue() {
    let (spec, perfusion, raw) = set_10("trees", 400.0);
    let problem = assemble(&spec, &perfusion, &raw).unwrap();
    let grid = problem.grid;
    let carved = &problem.fractions;

    let blood = capsules_of(&raw, VesselGraph::BLOOD_TREES);
    let bile = capsules_of(&raw, VesselGraph::BILE_TREES);
    assert!(!bile.is_empty());
    let every = [blood.as_slice(), bile.as_slice()].concat();
    let (blood, bile, every) = on_threads(1, || {
        (
            Fractions::new(&grid, &blood, &[], true),
            Fractions::new(&grid, &bile, &bile, true),
            Fractions::new(&grid, &every, &bile, true),
        )
    });
    // The carved fractions are those of the lumen of the four trees together, bit for bit, B's
    // share of each voxel that of its lumen alone where it has some.
    assert_eq!(*carved, every);
    let alone: Vec<(u64, u8)> = (bile.lumen_samples().iter().enumerate())
        .filter(|&(_, &m)| m > 0)
        .map(|(v, &m)| (v as u64, m))
        .collect();
    assert!(!alone.is_empty());
    assert_eq!(carved.bile_lumen_samples(), alone);
    for &(v, b) in carved.bile_lumen_samples() {
        assert!(b <= carved.lumen_samples()[v as usize], "voxel {v}");
    }
    let (total, blood_um3, bile_um3) = (
        lumen_um3(&grid, carved),
        lumen_um3(&grid, &blood),
        lumen_um3(&grid, &bile),
    );
    assert!(bile_um3 > 0.0);
    assert!(
        total > blood_um3,
        "{total} um^3 against the blood's {blood_um3} um^3"
    );

    // The lumen is the samples inside any capsule: the blood's and B's joined. Where a voxel
    // holds only one of them, the carved lumen is that one's; where it holds both, at least the
    // larger and at most their sum, the samples inside both counted once (B crosses the portal
    // and venous vessels of set 10, so some of its lumen lies inside theirs).
    let (mut b_apart, mut shared) = (0.0, 0usize);
    for v in 0..grid.len() {
        let (c, p, b) = (carved.lumen(v), blood.lumen(v), bile.lumen(v));
        if p == 0.0 || b == 0.0 {
            assert_eq!(c, p + b, "voxel {v}");
            if p == 0.0 {
                b_apart += f64::from(b);
            }
        } else {
            assert!(
                c >= p.max(b) && c <= (p + b).min(1.0),
                "voxel {v}: {c} {p} {b}"
            );
            shared += 1;
        }
        assert_eq!(carved.tissue(v), 1.0 - c, "voxel {v}");
    }
    assert!(b_apart > 0.0, "B's lumen carved away from the blood's");
    // The carved lumen exceeds the blood's by B's sampled volume less the samples inside both.
    assert!(shared > 0);
    assert!(total - blood_um3 <= bile_um3);
}

/// The FNV-1a hash of the problem's face conductances, held voxels, held pressures and lumen
/// samples, in this order.
fn problem_hash(problem: &PerfusionProblem) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for faces in &problem.face_g {
        for g in faces {
            eat(&g.to_le_bytes());
        }
    }
    eat(&problem.held_tag);
    for held in &problem.held {
        eat(&held.pressure_pa.to_le_bytes());
    }
    eat(problem.fractions.lumen_samples());
    hash
}

/// The beads mode keeps its bits as its beads became held voxels: set 10's problem at 400 um
/// hashes as before, its beads the three held boundaries of the terminals' tags (the arterial
/// and portal ones inflows, the venous one an outflow), and it has no wall faces.
#[test]
fn the_beads_problem_hashes_unchanged() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/voxels");
    let study = Study::load(dir.join("vessels_10_ged_beads.study.json")).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let MeshSource::Voxels(mut spec) = scene.mesh else {
        panic!("not a voxels scene");
    };
    spec.voxel_um = 400.0;
    let raw = VesselTrees::load(&spec.path).unwrap();
    let problem = assemble(&spec, study.perfusion.as_ref().unwrap(), &raw).unwrap();
    assert_eq!(problem.grid.dims, [250, 250, 50]);
    let held: Vec<(&str, bool)> = (problem.held.iter())
        .map(|h| (h.tag.as_str(), h.inflow))
        .collect();
    assert_eq!(
        held,
        [
            ("A_terminal", true),
            ("P_terminal", true),
            ("V_terminal", false)
        ]
    );
    assert!(problem.wall_faces.is_empty());
    assert_eq!(problem_hash(&problem), 0xf857_67eb_be04_618b);
}
