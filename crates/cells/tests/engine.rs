//! Tests of the cells on the coarse elements of a mesh: their parameters from the maps
//! ([`CellSetup`]) and their models on sbmlsim-core's engine ([`EngineCells`]). nextest runs
//! each test in its own process, so every test initializes PETSc once.
//! `parallel_on_2_processes` and `parallel_on_3_processes` run some of them again under
//! `mpiexec`.
//!
//! The compiled models go to a cache directory of this test binary in the temporary directory
//! (`SBMLSIM_C_CACHE`), not to the cache of the user.

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use ceed::Ceed;
use cells::{BatchedCells, CellSetup, CellSolver, CellsError, EngineCells};
use common::{
    advance, advance_held, c_cache, ceed, finest, linear_spec, mesh, model, oscillator_model,
    parameter, spt_spec, table, testdata,
};
use contracts::{
    CellParameter, CellSolverKind, CellsSpec, Coefficient, MapSpec, Replace, Scene, SpeciesLink,
    Study, VolumeLink,
};
use maps::{MapRef, Maps};
use mesh::Mesh;
use pde::Discretization;
use petsc::Petsc;
use sbmlsim_abi::{IntegratorSettings, Tolerance};
use sbmlsim_engine::Stepper;

/// The pixel size of the test maps over `two_areas.msh` (um).
const PIXEL: f64 = 0.01;

/// A directory of this process for the maps of a test, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Scratch {
        let dir =
            std::env::temp_dir().join(format!("voxstrata-cells-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    /// The map `id` of `f` over `two_areas.msh` (the rectangle [0, 2] x [0, 1] um) and a margin,
    /// at the pixel centres.
    fn map(&self, id: &str, f: impl Fn([f64; 2]) -> f64) -> MapSpec {
        let origin = [-0.05, -0.05];
        let (rows, cols) = (111, 211);
        let values: Vec<f64> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (r, c)))
            .map(|(r, c)| f([origin[0] + c as f64 * PIXEL, origin[1] + r as f64 * PIXEL]))
            .collect();
        let path = self.0.join(format!("{id}.zarr"));
        let mut spec = maps::write_test_map(&path, &values, rows, cols, PIXEL, origin);
        spec.id = id.to_string();
        spec
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn read_maps(specs: &[MapSpec], mesh: &Mesh) -> Maps {
    let ids: Vec<&str> = specs.iter().map(|s| s.id.as_str()).collect();
    Maps::read(specs, &ids, mesh.local_bounds().unwrap()).unwrap()
}

/// The value of parameter `id` of cell `i` of `setup`.
fn value(setup: &CellSetup, i: usize, id: &str) -> f64 {
    setup.parameters[i]
        .iter()
        .find(|(p, _)| p == id)
        .unwrap_or_else(|| panic!("no parameter {id} in {:?}", setup.parameters[i]))
        .1
}

/// The local coarse cells of `mesh` in the area `tissue`, by the area tags of level 0.
fn tissue_cells(mesh: &Mesh, ceed: &Ceed) -> Vec<usize> {
    let coarse = Discretization::new(mesh, 0, ceed, 1).unwrap();
    let n = mesh.levels()[0].height_stratum(0).unwrap().len();
    (0..n)
        .filter(|&c| coarse.cell_area_tag(c).as_deref() == Some("tissue"))
        .collect()
}

/// The weighted mean of `f` over the quadrature points of the finest cells in each coarse cell
/// of `mesh` (`weights` and `points` of the finest level).
fn child_means(mesh: &Mesh, fine: &Discretization, f: impl Fn([f64; 3]) -> f64) -> Vec<f64> {
    let n = mesh.levels()[0].height_stratum(0).unwrap().len();
    let finest = mesh.levels().len() - 1;
    let q = fine.quadrature_points().len() / mesh.finest().height_stratum(0).unwrap().len();
    let mut sums = vec![[0.0; 2]; n];
    for (k, (x, w)) in fine
        .quadrature_points()
        .iter()
        .zip(fine.quadrature_weights())
        .enumerate()
    {
        let c = mesh.coarse_cell(finest, k / q);
        sums[c][0] += w * f(*x);
        sums[c][1] += w;
    }
    sums.iter().map(|[s, w]| s / w).collect()
}

/// The centroids of the local coarse cells of `mesh`, from the quadrature of level 0.
fn centroids(mesh: &Mesh, ceed: &Ceed) -> Vec<[f64; 2]> {
    let coarse = Discretization::new(mesh, 0, ceed, 1).unwrap();
    let x = child_means_on(&coarse, |x| x[0]);
    let y = child_means_on(&coarse, |x| x[1]);
    x.into_iter().zip(y).map(|(x, y)| [x, y]).collect()
}

/// The weighted mean of `f` over the quadrature points of each local cell of `disc`.
fn child_means_on(disc: &Discretization, f: impl Fn([f64; 3]) -> f64) -> Vec<f64> {
    let n = disc.dm().height_stratum(0).unwrap().len();
    let q = disc.quadrature_points().len() / n;
    let pairs: Vec<(f64, f64)> = disc
        .quadrature_points()
        .iter()
        .zip(disc.quadrature_weights())
        .map(|(x, w)| (w * f(*x), *w))
        .collect();
    pairs
        .chunks_exact(q)
        .map(|c| c.iter().map(|p| p.0).sum::<f64>() / c.iter().map(|p| p.1).sum::<f64>())
        .collect()
}

/// A parameter from a map of `x` over a mesh of two areas, the model in one of them: the cells
/// are the coarse elements of that area, each parameter the mean of `x` over the quadrature
/// points of its finest children (the centroid's `x`, for a linear map), the volumes the mean
/// porosity and its complement.
#[test]
fn parameters_are_area_means() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let mesh = mesh(&p, "two_areas.msh", 2);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let scratch = Scratch::new("area-means");
    let maps = read_maps(&[scratch.map("x", |x| x[0])], &mesh);
    let spec = linear_spec(vec![parameter("k", table("x", &[[0.0, 0.0], [2.0, 2.0]]))]);
    let porosity = table("x", &[[0.0, 0.1], [2.0, 0.3]]);
    let setup = CellSetup::new(&fine, &mesh, &spec, &maps, &porosity).unwrap();

    let expected_cells = tissue_cells(&mesh, &ceed);
    assert_eq!(setup.cells, expected_cells);
    let total = p
        .comm()
        .sum_int(setup.cells.len().try_into().unwrap())
        .unwrap();
    assert!(total > 0);
    let means = child_means(&mesh, &fine, |x| x[0]);
    let centroids = centroids(&mesh, &ceed);
    assert_eq!(setup.parameters.len(), setup.cells.len());
    for (i, &c) in setup.cells.iter().enumerate() {
        let k = value(&setup, i, "k");
        assert!(
            (k - means[c]).abs() <= 1e-12,
            "cell {c}: {k} against {}",
            means[c]
        );
        assert!((k - centroids[c][0]).abs() <= 1e-12, "cell {c}: {k}");
        assert!(k < 1.0 + 1e-12, "cell {c} at x = {k} is not in the tissue");
        let porosity = 0.1 + 0.1 * centroids[c][0];
        assert!((value(&setup, i, "Vext") - porosity).abs() <= 1e-12);
        assert!((value(&setup, i, "Vli") - (1.0 - porosity)).abs() <= 1e-12);
        assert_eq!(setup.parameters[i].len(), 3, "{:?}", setup.parameters[i]);
        assert_eq!(setup.elements[i], mesh.element_ids()[c]);
        for axis in 0..2 {
            assert!((setup.centroids[i][axis] - centroids[c][axis]).abs() <= 1e-12);
        }
    }
}

/// Where the mean of the map of a replacement rule is above its threshold, the parameter is
/// the mean of the replacement value instead.
#[test]
fn replace_rule_switches_value() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let mesh = mesh(&p, "two_areas.msh", 1);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let scratch = Scratch::new("replace");
    let flag = |x: [f64; 2]| if x[1] > 0.5 { 1.0 } else { 0.0 };
    let maps = read_maps(
        &[scratch.map("x", |x| x[0]), scratch.map("flag", flag)],
        &mesh,
    );
    let spec = linear_spec(vec![CellParameter {
        id: "k".to_string(),
        value: Coefficient::Constant(1.0),
        replace: Some(Replace {
            map: "flag".to_string(),
            above: 0.5,
            value: table("x", &[[0.0, 10.0], [2.0, 12.0]]),
        }),
    }]);
    let setup = CellSetup::new(&fine, &mesh, &spec, &maps, &Coefficient::Constant(0.2)).unwrap();
    let Ok(MapRef::Raster(flag_map)) = maps.get("flag") else {
        panic!("flag is not a raster");
    };
    let flags = child_means(&mesh, &fine, |x| flag_map.sample([x[0], x[1]]).unwrap());
    let centroids = centroids(&mesh, &ceed);
    let mut replaced = 0;
    for (i, &c) in setup.cells.iter().enumerate() {
        let k = value(&setup, i, "k");
        if flags[c] > 0.5 {
            replaced += 1;
            let expected = 10.0 + centroids[c][0];
            assert!(
                (k - expected).abs() <= 1e-12,
                "cell {c}: {k} against {expected}"
            );
        } else {
            assert_eq!(k, 1.0, "cell {c}");
        }
        assert_eq!(value(&setup, i, "Vext"), 0.2);
    }
    // Both: the areas are split along x, the flag along y.
    let comm = p.comm();
    let replaced = comm.sum_int(replaced).unwrap();
    let total = comm.sum_int(setup.cells.len().try_into().unwrap()).unwrap();
    assert!(replaced > 0 && replaced < total, "{replaced} of {total}");
}

/// A no-value pixel in the tissue of a cell is an error on every process, naming the map and
/// the element; in the area without cells it is not.
#[test]
fn no_value_in_tissue_is_an_error() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let mesh = mesh(&p, "two_areas.msh", 1);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let scratch = Scratch::new("no-value");
    // No value in the lumen (x > 1): it holds no cells.
    let lumen = |x: [f64; 2]| if x[0] > 1.05 { f64::NAN } else { x[0] };
    let hole = |x: [f64; 2]| {
        if (x[0] - 0.5).powi(2) + (x[1] - 0.5).powi(2) < 0.01 {
            f64::NAN
        } else {
            lumen(x)
        }
    };
    let maps = read_maps(
        &[scratch.map("lumen", lumen), scratch.map("hole", hole)],
        &mesh,
    );
    let porosity = Coefficient::Constant(0.2);
    let spec = linear_spec(vec![parameter(
        "k",
        table("lumen", &[[0.0, 0.0], [1.0, 1.0]]),
    )]);
    CellSetup::new(&fine, &mesh, &spec, &maps, &porosity).unwrap();
    let spec = linear_spec(vec![parameter(
        "k",
        table("hole", &[[0.0, 0.0], [1.0, 1.0]]),
    )]);
    let elements = p
        .comm()
        .sum_int(mesh.element_ids().len().try_into().unwrap())
        .unwrap();
    match CellSetup::new(&fine, &mesh, &spec, &maps, &porosity) {
        Err(CellsError::Element {
            element,
            centroid,
            dim,
            message,
        }) => {
            assert!(element < u64::try_from(elements).unwrap());
            assert_eq!((dim, centroid[2]), (2, 0.0), "{centroid:?}");
            let distance = (centroid[0] - 0.5).hypot(centroid[1] - 0.5);
            assert!(distance < 0.1 + 0.25, "{centroid:?}");
            assert!(message.contains("map 'hole'"), "{message}");
            assert!(message.contains("'k'"), "{message}");
        }
        other => panic!("expected an error naming the element, got {other:?}"),
    }
}

/// The checks at study start: unknown areas, ids which the model does not have, tolerances.
#[test]
fn study_start_checks() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let mesh = mesh(&p, "two_areas.msh", 1);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let maps = Maps::default();
    let porosity = Coefficient::Constant(0.2);
    let sbml = model("linear_uptake.xml");
    let base = linear_spec(vec![parameter("k", Coefficient::Constant(0.5))]);
    let setup = CellSetup::new(&fine, &mesh, &base, &maps, &porosity).unwrap();
    // The default: every area tag.
    let all = CellsSpec {
        areas: None,
        ..base.clone()
    };
    let n = mesh.levels()[0].height_stratum(0).unwrap().len();
    assert_eq!(
        CellSetup::new(&fine, &mesh, &all, &maps, &porosity)
            .unwrap()
            .cells
            .len(),
        n
    );
    let unknown_area = CellsSpec {
        areas: Some(vec!["tissue".into(), "stroma".into()]),
        ..base.clone()
    };
    let e = CellSetup::new(&fine, &mesh, &unknown_area, &maps, &porosity).unwrap_err();
    assert!(e.to_string().contains("'stroma'"), "{e}");
    assert!(e.to_string().contains("lumen, tissue"), "{e}");

    // States and assignment rule targets are outputs.
    let outputs = CellsSpec {
        outputs: vec!["A".into(), "uptake_rate".into()],
        ..base.clone()
    };
    EngineCells::new(&setup, &outputs, &sbml).unwrap();
    let cases: Vec<(CellsSpec, &str)> = vec![
        (
            CellsSpec {
                outputs: vec!["k".into()],
                ..base.clone()
            },
            "'k'",
        ),
        (
            CellsSpec {
                species: vec![SpeciesLink {
                    species: "B_ext".into(),
                    field: "a".into(),
                }],
                ..base.clone()
            },
            "'B_ext'",
        ),
        (
            CellsSpec {
                species: vec![SpeciesLink {
                    species: "A".into(),
                    field: "a".into(),
                }],
                ..base.clone()
            },
            "'A'",
        ),
        (
            CellsSpec {
                volumes: VolumeLink {
                    blood: "Vb".into(),
                    cells: "Vli".into(),
                    bile: None,
                },
                ..base.clone()
            },
            "'Vb'",
        ),
        (
            CellsSpec {
                volumes: VolumeLink {
                    blood: "Vext".into(),
                    cells: "k".into(),
                    bile: None,
                },
                ..base.clone()
            },
            "'k'",
        ),
        (
            CellsSpec {
                parameters: vec![parameter("kk", Coefficient::Constant(1.0))],
                ..base.clone()
            },
            "'kk'",
        ),
        (
            CellsSpec {
                rtol: 0.0,
                ..base.clone()
            },
            "rtol",
        ),
        (
            CellsSpec {
                atol: -1.0,
                ..base.clone()
            },
            "atol",
        ),
    ];
    for (spec, named) in cases {
        let setup = CellSetup::new(&fine, &mesh, &spec, &maps, &porosity).unwrap();
        let e = EngineCells::new(&setup, &spec, &sbml).unwrap_err();
        assert!(e.to_string().contains(named), "{named}: {e}");
    }
    // The settable states are parameters of the cells too: the error lists them as available.
    let spec = CellsSpec {
        parameters: vec![parameter("kk", Coefficient::Constant(1.0))],
        ..base.clone()
    };
    let setup = CellSetup::new(&fine, &mesh, &spec, &maps, &porosity).unwrap();
    let e = EngineCells::new(&setup, &spec, &sbml).unwrap_err();
    let available = e.to_string();
    let available = available.split("it has: ").nth(1).unwrap_or_default();
    let ids: Vec<&str> = available.split(", ").collect();
    assert!(ids.contains(&"k") && ids.contains(&"A"), "{e}");
}

/// The SPT model on 10 coarse elements of `lobule_toy`, the blood held fixed (`S_ext` and
/// `P_ext` driven along constant paths): each cell is the standalone stepper of its parameters
/// with the same paths (the same code, so the same values), and the exchange of each cell its
/// accumulators.
#[test]
fn engine_cells_match_stepper() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let mesh = mesh(&p, "lobule_toy.msh", 0);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let study = Study::load(testdata("studies/lobule_toy/study.json")).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let maps = Maps::read(&scene.maps, &["zonation"], mesh.local_bounds().unwrap()).unwrap();
    let spec = spt_spec(CellSolverKind::Engine);
    let porosity = Coefficient::Constant(0.15);
    let mut setup = CellSetup::new(&fine, &mesh, &spec, &maps, &porosity).unwrap();
    let n = 10;
    assert!(setup.cells.len() >= n);
    setup.cells.truncate(n);
    setup.parameters.truncate(n);
    setup.elements.truncate(n);
    setup.centroids.truncate(n);
    let sbml = model("spt_liver_cell.xml");
    let mut cells = EngineCells::new(&setup, &spec, &sbml).unwrap();
    assert_eq!(cells.n_cells(), n);
    assert_eq!(cells.species(), ["S_ext", "P_ext"]);

    let driven = ["S_ext".to_string(), "P_ext".to_string()];
    let source = sbmlsim_c::generate_with(&sbml, &driven).unwrap();
    let library = sbmlsim_c::Library::build(&source.code).unwrap();
    let model = sbmlsim_c::CModel::new(library, &source.description).unwrap();
    let description = Arc::new(source.description);
    let settings = IntegratorSettings {
        relative_tolerance: spec.rtol,
        absolute_tolerance: Tolerance::Scalar(spec.atol),
        ..IntegratorSettings::default()
    };
    let ids: Vec<String> = description.states.iter().map(|s| s.id.clone()).collect();
    assert_eq!(cells.state_ids(), ids.as_slice());
    let ns = ids.len();
    let state = |id: &str| ids.iter().position(|s| s == id).unwrap();
    let drives = description.driven.clone();
    let t_ref = description.t_ref.unwrap();
    let mut steppers: Vec<Stepper> = setup
        .parameters
        .iter()
        .map(|changes| {
            Stepper::new(
                Box::new(model.clone()),
                Arc::clone(&description),
                settings.clone(),
                changes,
                None,
            )
            .unwrap()
        })
        .collect();
    let fixed: Vec<f64> = (0..n).flat_map(|i| [0.5 + 0.4 * i as f64, 0.1]).collect();
    let mut exchange = vec![0.0; 2 * n];
    let mut steps = 0;
    for step in 0..6 {
        let (t0, t1) = (600.0 * step as f64, 600.0 * (step + 1) as f64);
        let stats = advance_held(&mut cells, t0, t1, &fixed, &mut exchange).unwrap();
        steps += stats.steps;
        assert!(stats.seconds >= 0.0);
        for (i, stepper) in steppers.iter_mut().enumerate() {
            let mut paths = vec![(t_ref, t0 / 60.0)];
            for (k, d) in drives.iter().enumerate() {
                paths.push((d.value, fixed[2 * i + k]));
                paths.push((d.slope, 0.0));
            }
            stepper.set_parameters(&paths).unwrap();
            let mut y = stepper.state().to_vec();
            for d in &drives {
                y[d.exchange as usize] = 0.0;
            }
            stepper.advance(&y, t0 / 60.0, t1 / 60.0).unwrap();
            let expected = stepper.state();
            let actual = &cells.states()[i * ns..(i + 1) * ns];
            for (k, (a, e)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-12 * e.abs() + 1e-300,
                    "cell {i}, {} at {t1} s: {a} against {e}",
                    ids[k]
                );
            }
            for (k, d) in drives.iter().enumerate() {
                let e = expected[d.exchange as usize];
                let a = exchange[2 * i + k];
                assert!((a - e).abs() <= 1e-12 * e.abs(), "{a} against {e}");
            }
        }
    }
    assert!(steps > 0);
    // The outputs: the states, species as concentrations, the driven species (their paths), then
    // the rule target protein, which pattern 7 sets to protein_ext.
    let values = cells.output_values();
    let names: Vec<&str> = values.iter().map(|v| v.id.as_str()).collect();
    let mut expected_names: Vec<&str> = ids.iter().map(String::as_str).collect();
    expected_names.extend(["S_ext", "P_ext", "protein"]);
    assert_eq!(names, expected_names);
    for (v, compartment) in [("S_ext", "Vext"), ("S", "Vli"), ("T", "Vli")] {
        let value = &values[names.iter().position(|n| *n == v).unwrap()];
        assert_eq!(value.compartment.as_deref(), Some(compartment), "{v}");
    }
    assert_eq!(values.last().unwrap().compartment, None);
    let mut outputs = Vec::new();
    cells.outputs(&mut outputs);
    let no = names.len();
    assert_eq!(outputs.len(), n * no);
    let vli = description
        .parameters
        .iter()
        .position(|p| p.id == "Vli")
        .unwrap();
    for (i, stepper) in steppers.iter().enumerate() {
        let row = &outputs[i * no..(i + 1) * no];
        let s = stepper.state()[state("S")] / stepper.parameters()[vli];
        assert!((row[state("S")] - s).abs() <= 1e-14 * s.abs(), "{row:?}");
        let protein = setup.parameters[i]
            .iter()
            .find(|(id, _)| id == "protein_ext")
            .unwrap()
            .1;
        assert!((row[no - 1] - protein).abs() <= 1e-14, "cell {i}: {row:?}");
    }
    // The substrate is taken up: every cell takes S_ext from the blood over a step.
    for i in 0..n {
        assert!(exchange[2 * i] < 0.0, "cell {i}");
    }
    let per_cell = cells.memory_bytes() / n;
    println!("memory per cell: {per_cell} bytes");
    assert!(per_cell > 1000 && per_cell < 100_000, "{per_cell}");
}

/// A cell model which fails on one process (a decay rate whose growth overflows) stops every
/// process with the same error, naming the element; the cells are not advanced after it. The
/// last cell of that process fails too: the error names the first, also where the balance of
/// the work has another process advance the last (on 3 processes, the last of 359 cells goes to
/// the first process, of 357).
#[test]
fn failure_on_one_process_stops_all() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let mesh = mesh(&p, "lobule_toy.msh", 0);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let spec = CellsSpec {
        areas: None,
        ..linear_spec(vec![
            parameter("k", Coefficient::Constant(0.1)),
            parameter("d", Coefficient::Constant(0.01)),
        ])
    };
    let mut setup = CellSetup::new(
        &fine,
        &mesh,
        &spec,
        &Maps::default(),
        &Coefficient::Constant(0.2),
    )
    .unwrap();
    let failing = comm.size() - 1;
    if comm.rank() == failing {
        let last = setup.parameters.len() - 1;
        for i in [0, last] {
            for (id, value) in &mut setup.parameters[i] {
                if id == "d" {
                    *value = -1e6;
                }
            }
        }
    }
    let element = comm
        .max_int(if comm.rank() == failing {
            setup.elements[0].try_into().unwrap()
        } else {
            -1
        })
        .unwrap();
    let element = u64::try_from(element).unwrap();
    let mut cells = EngineCells::new(&setup, &spec, &model("linear_uptake.xml")).unwrap();
    let blood = vec![1.0; cells.n_cells()];
    match advance(&mut cells, 0.0, 600.0, &blood) {
        Err(CellsError::Element {
            element: id,
            message,
            ..
        }) => {
            println!("{message}");
            assert_eq!(id, element, "{message}");
            assert!(message.contains("600"), "{message}");
        }
        other => panic!("expected an error naming the element, got {other:?}"),
    }
    // The cells are not advanced again: the same error, the states as they were.
    let states = cells.states().to_vec();
    match advance(&mut cells, 600.0, 1200.0, &blood) {
        Err(CellsError::Element { element: id, .. }) => assert_eq!(id, element),
        other => panic!("expected the error again, got {other:?}"),
    }
    assert_eq!(cells.states(), states.as_slice());
}

/// A setup whose lists differ in length on one process only: an error on every process, none
/// waits in the compilation.
#[test]
fn invalid_setup_on_one_process_is_an_error_everywhere() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let mesh = mesh(&p, "lobule_toy.msh", 0);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let spec = CellsSpec {
        areas: None,
        ..linear_spec(Vec::new())
    };
    let mut setup = CellSetup::new(
        &fine,
        &mesh,
        &spec,
        &Maps::default(),
        &Coefficient::Constant(0.2),
    )
    .unwrap();
    if comm.rank() == comm.size() - 1 {
        setup.centroids.pop();
    }
    let e = EngineCells::new(&setup, &spec, &model("linear_uptake.xml")).unwrap_err();
    assert!(e.to_string().contains("centroids"), "{e}");
}

/// The cells keep the communicator of the mesh: dropped with the mesh, the setup and the
/// discretization before them, both paths still advance (each advance agrees on errors by an
/// `MPI_Allreduce` on the communicator, which PETSc frees with its last object).
#[test]
fn cells_outlive_the_mesh() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let mesh = mesh(&p, "lobule_toy.msh", 0);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let spec = |solver| CellsSpec {
        areas: None,
        solver,
        ..linear_spec(vec![
            parameter("k", Coefficient::Constant(0.1)),
            parameter("d", Coefficient::Constant(0.01)),
        ])
    };
    let (engine_spec, batched_spec) = (spec(CellSolverKind::Engine), spec(CellSolverKind::Batched));
    let setup = CellSetup::new(
        &fine,
        &mesh,
        &engine_spec,
        &Maps::default(),
        &Coefficient::Constant(0.2),
    )
    .unwrap();
    let sbml = model("linear_uptake.xml");
    let mut engine = EngineCells::new(&setup, &engine_spec, &sbml).unwrap();
    let mut batched =
        BatchedCells::new(&setup, &batched_spec, &sbml, &ceed, &common::parallel()).unwrap();
    drop(setup);
    drop(fine);
    drop(mesh);
    let n = engine.n_cells();
    let blood = vec![1.0; n];
    let mut exchange = vec![0.0; n];
    advance_held(&mut engine, 0.0, 600.0, &blood, &mut exchange).unwrap();
    assert!(
        exchange.iter().all(|e| e.is_finite() && *e < 0.0),
        "{exchange:?}"
    );
    advance_held(&mut batched, 0.0, 600.0, &blood, &mut exchange).unwrap();
    assert!(
        exchange.iter().all(|e| e.is_finite() && *e < 0.0),
        "{exchange:?}"
    );
}

/// On 2 and 3 processes, the cells of the engine path advance alike with and without the
/// balance of their work (`cells.balance`): the oscillator model on every coarse element of
/// `lobule_toy`, its frequency a function of the centroid and 4 times higher on process 0, 3
/// advances of 10 s: the states, the outputs and the exchange of every cell bit for bit equal, and
/// the steps and rejected steps of every advance, summed over the processes. The balance moved
/// work: the steps of a process differ in some advance.
#[test]
fn balanced_cells_match_unbalanced() {
    for ranks in [2, 3] {
        test_support::parallel(ranks, &["balanced_cells_match_unbalanced"]);
    }
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let mesh = mesh(&p, "lobule_toy.msh", 0);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let sbml = oscillator_model();
    let run = |balance: bool| {
        let spec = CellsSpec {
            areas: None,
            balance,
            ..linear_spec(vec![
                parameter("k", Coefficient::Constant(0.1)),
                parameter("w", Coefficient::Constant(1.0)),
            ])
        };
        let mut setup = CellSetup::new(
            &fine,
            &mesh,
            &spec,
            &Maps::default(),
            &Coefficient::Constant(0.2),
        )
        .unwrap();
        let factor = if comm.rank() == 0 { 4.0 } else { 1.0 };
        for (cell, [x, y, _]) in setup.parameters.iter_mut().zip(&setup.centroids) {
            let w = factor * (0.5 + 0.4 * (0.01 * x + 0.02 * y).sin());
            cell.iter_mut().find(|(id, _)| id == "w").unwrap().1 = w;
        }
        let mut cells = EngineCells::new(&setup, &spec, &sbml).unwrap();
        let blood: Vec<f64> = setup
            .centroids
            .iter()
            .map(|[x, _, _]| 1.0 + 0.001 * x)
            .collect();
        let mut exchange = vec![0.0; blood.len()];
        let local: Vec<(u64, u64)> = (0..3)
            .map(|k| {
                let (t0, t1) = (10.0 * k as f64, 10.0 * (k + 1) as f64);
                let stats = advance_held(&mut cells, t0, t1, &blood, &mut exchange).unwrap();
                (stats.steps, stats.rejected)
            })
            .collect();
        let mut outputs = Vec::new();
        cells.outputs(&mut outputs);
        (local, cells.states().to_vec(), outputs, exchange)
    };
    let (off, on) = (run(false), run(true));
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&off.1), bits(&on.1));
    assert_eq!(bits(&off.2), bits(&on.2));
    assert_eq!(bits(&off.3), bits(&on.3));
    let sum = |x: u64| comm.sum_int(x.try_into().unwrap()).unwrap();
    for (a, b) in off.0.iter().zip(&on.0) {
        assert_eq!((sum(a.0), sum(a.1)), (sum(b.0), sum(b.1)));
    }
    let moved = off.0.iter().zip(&on.0).any(|(a, b)| a != b);
    let moved = comm.max_int(moved.into()).unwrap() > 0;
    println!(
        "{} processes: work moved {moved}, {:?} against {:?}",
        comm.size(),
        on.0,
        off.0
    );
    assert_eq!(moved, comm.size() > 1);
}

#[test]
fn mpi_world_has_the_expected_size() {
    let p = Petsc::init(&[]).unwrap();
    assert_eq!(p.comm().size(), test_support::ranks());
}

/// The tests `parallel_on_*_processes` run on several processes: the paths a single process does
/// not take (cells on every process, errors one process finds).
const PARALLEL_TESTS: [&str; 8] = [
    "mpi_world_has_the_expected_size",
    "cells_outlive_the_mesh",
    "parameters_are_area_means",
    "replace_rule_switches_value",
    "no_value_in_tissue_is_an_error",
    "study_start_checks",
    "failure_on_one_process_stops_all",
    "invalid_setup_on_one_process_is_an_error_everywhere",
];

#[test]
fn parallel_on_2_processes() {
    test_support::parallel(2, &PARALLEL_TESTS);
}

#[test]
fn parallel_on_3_processes() {
    test_support::parallel(3, &PARALLEL_TESTS);
}
