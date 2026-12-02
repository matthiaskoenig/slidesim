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

/// The small 3D lobule scene meshed on process 0 into tetrahedra and distributed: its volume and
/// face tags, 8 times the coarse cells after one refinement, the volume of the prism of the
/// hexagon without its tubes, and the labels on the refined mesh (the 3D twin of
/// `tags_survive_refinement` of tests/mesh.rs). The scene is one lobule of R 100 um, 20 um high
/// in two intervals of the control heights, wall 8 um, interior 16 um: about 26k tetrahedra.
#[test]
fn lobule_3d_scene_loads() {
    let p = Petsc::init(&[]).unwrap();
    let scene = Scene::load(testdata("studies/lobules3d/small.scene.json")).unwrap();
    let mesh = Mesh::load(&p, &scene, 1, &mut |_| {}).unwrap();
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
        assert!(quality.min_dihedral_deg > 5.0, "{quality:?}");
    }
    assert_labels_survive_refinement(&mesh);
    assert_canonical_tetrahedra(&mesh);
}

/// The canonical mesh of the 3D `mesh` on process 0 (collective): every tetrahedron of the
/// finest level once, of positive volume, starting at its vertex of the smallest coordinates and
/// its other vertices by their coordinates but for the orientation, the volumes summing to that
/// of the mesh, the vertices numbered by first appearance, the elements in order; the volume tag
/// on every cell, each face tag on as many faces as the mesh marks, each face three vertices
/// ascending, the faces ascending.
fn assert_canonical_tetrahedra(mesh: &Mesh) {
    let finest = mesh.finest();
    let cells = global_cells(finest) as usize;
    let exact = volume(finest);
    let faces: Vec<(String, i32)> = (mesh.tags().iter())
        .filter(|t| t.dim == 2)
        .map(|t| {
            let stratum = finest.height_stratum(1).unwrap();
            let ghosts = finest.ghost_points().unwrap();
            let mut points: Vec<_> = (finest.label_values(&t.name).unwrap().iter())
                .flat_map(|&v| finest.stratum_points(&t.name, v).unwrap())
                .filter(|p| stratum.contains(p) && ghosts.binary_search(p).is_err())
                .collect();
            points.sort_unstable();
            points.dedup();
            let n = finest.comm().sum_int(points.len() as i32).unwrap();
            (t.name.clone(), n)
        })
        .collect();
    let canonical = mesh.canonical().unwrap();
    assert_eq!(canonical.is_some(), finest.comm().rank() == 0);
    let Some(canonical) = canonical else {
        return;
    };
    assert_eq!(canonical.dimension, 3);
    assert_eq!(canonical.cell_count(), cells);
    assert_eq!(canonical.element.len(), cells);
    assert!(canonical.element.is_sorted());
    let less = |a: &[f64], b: &[f64]| {
        (0..3)
            .map(|k| a[k].total_cmp(&b[k]))
            .find(|o| o.is_ne())
            .is_some_and(|o| o.is_lt())
    };
    let mut next = 0;
    let mut sum = 0.0;
    for t in canonical.cells.as_chunks::<4>().0 {
        for &v in t {
            assert!(v <= next, "vertex {v} appears before {next}");
            next = next.max(v + 1);
        }
        let [a, b, c, d] = t.map(|v| canonical.vertex(v as usize));
        assert!(
            less(a, b) && less(a, c) && less(a, d),
            "{t:?} does not start lowest"
        );
        let (c, d) = if less(c, d) { (c, d) } else { (d, c) };
        assert!(
            less(b, c),
            "{t:?}: its vertices are not by their coordinates"
        );
        let e = |p: &[f64]| [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
        let (u, v, w) = (e(b), e(c), e(d));
        let six = (u[1] * v[2] - u[2] * v[1]) * w[0]
            + (u[2] * v[0] - u[0] * v[2]) * w[1]
            + (u[0] * v[1] - u[1] * v[0]) * w[2];
        assert!(six != 0.0, "{t:?} is flat");
        sum += six.abs() / 6.0;
        let [_, _, c, d] = t.map(|v| canonical.vertex(v as usize));
        let (v, w) = (e(c), e(d));
        let signed = (u[1] * v[2] - u[2] * v[1]) * w[0]
            + (u[2] * v[0] - u[0] * v[2]) * w[1]
            + (u[0] * v[1] - u[1] * v[0]) * w[2];
        assert!(signed > 0.0, "{t:?} has a negative volume");
    }
    assert_eq!(next as usize, canonical.vertex_count());
    assert!(
        ((sum - exact) / exact).abs() < 1e-12,
        "volume {sum}, {exact}"
    );
    for tag in &canonical.tags {
        match tag.dim {
            3 => assert_eq!(tag.cells, (0..cells as u32).collect::<Vec<_>>()),
            2 => {
                let expected = faces.iter().find(|(n, _)| *n == tag.name).unwrap().1;
                let triples = tag.facets.as_chunks::<3>().0;
                assert_eq!(triples.len(), expected as usize, "{}", tag.name);
                assert!(tag.cells.is_empty(), "{}", tag.name);
                assert!(triples.is_sorted(), "{}", tag.name);
                assert!(
                    triples.iter().all(|[a, b, c]| a < b && b < c),
                    "{}",
                    tag.name
                );
            }
            _ => assert!(
                tag.cells.is_empty() && tag.facets.is_empty(),
                "{}",
                tag.name
            ),
        }
    }
}

/// The labels of the 3D `mesh` after its refinements: on every level; a face tag on boundary faces
/// alone, 4 times as many owned ones on each level as on the one before (each triangle into 4);
/// the volume tag on every cell.
fn assert_labels_survive_refinement(mesh: &Mesh) {
    // The owned points of `level` which the label `name` marks, of the height `height`, over all
    // processes, and whether every one of them is a boundary face.
    let marked = |level: &Dm, name: &str, height: usize| {
        let stratum = level.height_stratum(height).unwrap();
        let ghosts = level.ghost_points().unwrap();
        let boundary = level.boundary_faces().unwrap();
        let mut points: Vec<_> = (level.label_values(name).unwrap().iter())
            .flat_map(|&v| level.stratum_points(name, v).unwrap())
            .filter(|p| stratum.contains(p))
            .collect();
        points.sort_unstable();
        points.dedup();
        let on_boundary = points.iter().all(|p| boundary.binary_search(p).is_ok());
        let owned = points
            .iter()
            .filter(|p| ghosts.binary_search(p).is_err())
            .count();
        (level.comm().sum_int(owned as i32).unwrap(), on_boundary)
    };
    for t in mesh.tags() {
        for level in mesh.levels() {
            assert!(level.has_label(&t.name).unwrap(), "{} lost", t.name);
        }
        let height = usize::from(3 - t.dim);
        let counts: Vec<i32> = (mesh.levels().iter())
            .map(|level| {
                let (n, on_boundary) = marked(level, &t.name, height);
                assert!(on_boundary || t.dim == 3, "{} off the boundary", t.name);
                n
            })
            .collect();
        assert!(counts[0] > 0, "{} marks nothing", t.name);
        let factor = if t.dim == 2 { 4 } else { 8 };
        for pair in counts.windows(2) {
            assert_eq!(pair[1], factor * pair[0], "{}: {counts:?}", t.name);
        }
    }
    // The volume tag marks every cell of the finest level.
    let finest = mesh.finest();
    let (tissue, _) = marked(finest, "tissue", 0);
    assert_eq!(tissue, global_cells(finest));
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
    let mesh = Mesh::load(&p, &scene, 0, &mut |_| {}).unwrap();
    assert_eq!(mesh.tags(), [tag("domain", 3)]);
    assert!(mesh.generated().is_none());
    let (generated, quality) = mesh::mesh_serial(&p, &scene, &mut |_| {}).unwrap();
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
    let e = mesh::mesh_serial(&p, &flat, &mut |_| {}).unwrap_err();
    assert!(
        e.to_string()
            .contains("has dimension 3, but the scene has dimension 2"),
        "{e}"
    );
}
