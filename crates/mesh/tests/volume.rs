//! Tests of loading 3D meshes: the tetrahedra of the mesher's 3D lobules and a 3D gmsh mesh, with
//! their volume and face tags. nextest runs each test in its own process, so every test
//! initializes PETSc once. `parallel_on_2_processes` runs some of them again under `mpiexec`.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use contracts::{LengthUnit, MeshSource, SCENE_VERSION, Scene, Units};
use mesh::{Mesh, Tag};
use mesher::{GeneratedMesh, MeshQuality};
use petsc::{Dm, Petsc};

fn testdata(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(path)
}

fn tag(name: &str, dim: u8) -> Tag {
    Tag {
        name: name.to_string(),
        dim,
    }
}

/// The number of cells over all processes (each counted by its owner).
fn global_cells(dm: &Dm) -> i32 {
    let owned = (dm.cell_numbering().unwrap().iter())
        .filter(|&&g| g >= 0)
        .count();
    dm.comm().sum_int(owned as i32).unwrap()
}

/// The volume of the mesh: the sum of the volumes of the owned cells over all processes.
fn volume(dm: &Dm) -> f64 {
    let cells = dm.height_stratum(0).unwrap();
    let numbers = dm.cell_numbering().unwrap();
    let local: f64 = (cells.zip(&numbers))
        .filter(|&(_, &g)| g >= 0)
        .map(|(c, _)| dm.cell_volume(c).unwrap())
        .sum();
    dm.comm().sum_real(local).unwrap()
}

/// The tests `parallel_on_2_processes` runs on 2 processes: the mesh of process 0 distributed.
const PARALLEL_TESTS: [&str; 2] = ["mpi_world_has_the_expected_size", "lobule_3d_scene_loads"];

#[test]
fn mpi_world_has_the_expected_size() {
    let p = Petsc::init(&[]).unwrap();
    assert_eq!(p.comm().size(), test_support::ranks());
}

#[test]
fn parallel_on_2_processes() {
    test_support::parallel(2, &PARALLEL_TESTS);
}

/// The small 3D lobule scene (one lobule of R 100 um, 20 um high in two intervals of the control
/// heights, wall 8 um, interior 16 um: about 26k tetrahedra) meshed on process 0 into tetrahedra and distributed: its volume and face tags, 8
/// times the coarse cells after one refinement, and the volume of the prism of the hexagon
/// without its tubes.
#[test]
fn lobule_3d_scene_loads() {
    let p = Petsc::init(&[]).unwrap();
    let scene = Scene::load(testdata("studies/lobules3d/small.scene.json")).unwrap();
    let mesh = Mesh::load(&p, &scene, 1).unwrap();
    assert_eq!(
        mesh.tags(),
        [
            tag("central_wall", 2),
            tag("field_cut", 2),
            tag("portal_wall", 2),
            tag("tissue", 3)
        ]
    );
    assert_eq!(mesh.finest().dimension().unwrap(), 3);
    let coarse = global_cells(&mesh.levels()[0]);
    assert_eq!(global_cells(mesh.finest()), 8 * coarse);
    let exact = 20.0 * (1.5 * 3f64.sqrt() * 100f64.powi(2) - PI * 15f64.powi(2) - 2.0 * PI * 144.0);
    let v = volume(mesh.finest());
    assert!(
        ((v - exact) / exact).abs() < 1e-2,
        "volume {v}, exact {exact}"
    );
    // Process 0 meshed, and holds the mesh and its quality.
    assert_eq!(mesh.generated().is_some(), p.comm().rank() == 0);
    if let Some((generated, quality)) = mesh.generated() {
        let (GeneratedMesh::Tetrahedra(tet), MeshQuality::Tetrahedra(quality)) =
            (generated, quality)
        else {
            panic!("a 3D scene meshed in {}D", generated.dimension());
        };
        assert_eq!(tet.tetrahedra.len() as i32, coarse);
        assert_eq!(quality.tetrahedra as i32, coarse);
        assert_eq!(quality.components, 1);
        eprintln!("{quality:?}");
    }
}

/// A 3D gmsh mesh is read as it is: its one tag on the cells, and through the mesher's type one
/// tetrahedron without tagged faces, its quality without the measures against a domain.
#[test]
fn gmsh_3d_is_kept() {
    let p = Petsc::init(&[]).unwrap();
    let scene = Scene {
        version: SCENE_VERSION.to_string(),
        dimension: 3,
        units: Units {
            length: LengthUnit::Um,
        },
        mesh: MeshSource::Gmsh {
            path: testdata("meshes/unit_tetrahedron.msh"),
        },
        maps: Vec::new(),
        slide: None,
    };
    let mesh = Mesh::load(&p, &scene, 0).unwrap();
    assert_eq!(mesh.tags(), [tag("domain", 3)]);
    assert!(mesh.generated().is_none());
    let (generated, quality) = mesh::mesh_serial(&p, &scene).unwrap();
    let (GeneratedMesh::Tetrahedra(tet), MeshQuality::Tetrahedra(quality)) = (generated, quality)
    else {
        panic!("a 3D gmsh mesh read as 2D");
    };
    assert_eq!(tet.tetrahedra.len(), 1);
    assert!(tet.faces.is_empty());
    assert_eq!(tet.tags.len(), 1);
    assert_eq!((tet.tags[0].name.as_str(), tet.tags[0].dim), ("domain", 3));
    assert_eq!(quality.wall_deviation, None);
    assert_eq!(quality.edge_ratio, None);
    // A 2D scene of the 3D file: the dimension is the error.
    let mut flat = scene.clone();
    flat.dimension = 2;
    let e = mesh::mesh_serial(&p, &flat).unwrap_err();
    assert!(
        e.to_string()
            .contains("has dimension 3, but the scene has dimension 2"),
        "{e}"
    );
}
