//! Tests of loading gmsh meshes. nextest runs each test in its own process, so every test
//! initializes PETSc once. `parallel_on_*_processes` run some of them again under `mpiexec`.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use contracts::{LengthUnit, MeshSource, SCENE_VERSION, Scene, Units};
use mesh::{CanonicalMesh, Mesh, MeshError, Tag};
use mesher::{GeneratedMesh, MeshQuality, TaggedMesh};
use petsc::{Dm, Petsc, Point};

/// The radius in um of the two holes of `tissue_small.msh` (`HOLE_RADIUS` of
/// `testdata/meshes/make_fixtures.py`).
const HOLE_RADIUS: f64 = 20.0;

fn fixture(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/meshes")
        .join(file)
}

fn scene_at(path: PathBuf, dimension: u8) -> Scene {
    Scene {
        version: SCENE_VERSION.to_string(),
        dimension,
        units: Units {
            length: LengthUnit::Um,
        },
        mesh: MeshSource::Gmsh { path },
        maps: Vec::new(),
        slide: None,
    }
}

fn scene(file: &str) -> Scene {
    scene_at(fixture(file), 2)
}

/// The number of cells over all processes (each counted by its owner).
fn global_cells(dm: &Dm) -> i32 {
    let owned = dm
        .cell_numbering()
        .unwrap()
        .iter()
        .filter(|&&g| g >= 0)
        .count();
    dm.comm().sum_int(owned as i32).unwrap()
}

/// The integral of 1 over the mesh: the sum of the volumes of the owned cells over all processes.
fn area(dm: &Dm) -> f64 {
    let cells = dm.height_stratum(0).unwrap();
    let numbers = dm.cell_numbering().unwrap();
    let local: f64 = cells
        .zip(&numbers)
        .filter(|&(_, &g)| g >= 0)
        .map(|(c, _)| dm.cell_volume(c).unwrap())
        .sum();
    dm.comm().sum_real(local).unwrap()
}

fn tag(name: &str, dim: u8) -> Tag {
    Tag {
        name: name.to_string(),
        dim,
    }
}

#[test]
fn unit_square_has_edges() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("unit_square.msh"), 0, &mut |_| {}).unwrap();
    for name in ["left", "right", "top", "bottom"] {
        assert_eq!(mesh.tag(name).unwrap(), tag(name, 1));
    }
    assert_eq!(mesh.tag("domain").unwrap(), tag("domain", 2));
}

#[test]
fn refinement_quadruples_cells() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("unit_square.msh"), 1, &mut |_| {}).unwrap();
    let levels = mesh.levels();
    assert_eq!(levels.len(), 2);
    let coarse = global_cells(&levels[0]);
    assert!(coarse > 0);
    assert_eq!(global_cells(&levels[1]), 4 * coarse);
}

#[test]
fn unknown_tag_lists_available() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("tissue_small.msh"), 0, &mut |_| {}).unwrap();
    let e = mesh.tag("portal_wall").unwrap_err();
    assert!(matches!(e, MeshError::UnknownTag { .. }), "{e:?}");
    assert_eq!(
        e.to_string(),
        "mesh has no tag 'portal_wall'; available: section_edge, tissue, vessel_wall"
    );
}

#[test]
fn tissue_area() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("tissue_small.msh"), 1, &mut |_| {}).unwrap();
    let exact = 40000.0 - 2.0 * PI * HOLE_RADIUS * HOLE_RADIUS;
    let a = area(mesh.finest());
    assert!(
        ((a - exact) / exact).abs() < 1e-2,
        "area {a}, exact {exact}"
    );
    // Refinement does not change the polygonal domain.
    let coarse = area(&mesh.levels()[0]);
    assert!(((a - coarse) / coarse).abs() < 1e-12, "{a} != {coarse}");
}

#[test]
fn tags_are_the_physical_names() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("tissue_small.msh"), 0, &mut |_| {}).unwrap();
    assert_eq!(
        mesh.tags(),
        [
            tag("section_edge", 1),
            tag("tissue", 2),
            tag("vessel_wall", 1)
        ]
    );
}

#[test]
fn tags_survive_refinement() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("tissue_small.msh"), 2, &mut |_| {}).unwrap();
    assert_eq!(mesh.levels().len(), 3);
    let finest = mesh.finest();
    let edges = finest.depth_stratum(1).unwrap();
    let cells = finest.height_stratum(0).unwrap();
    for t in mesh.tags() {
        for level in mesh.levels() {
            assert!(level.has_label(&t.name).unwrap(), "{} lost", t.name);
        }
        let marked = finest.label_values(&t.name).unwrap();
        let points: Vec<_> = marked
            .iter()
            .flat_map(|&v| finest.stratum_points(&t.name, v).unwrap())
            .collect();
        let of_dim = match t.dim {
            1 => &edges,
            _ => &cells,
        };
        let n = points.iter().filter(|p| of_dim.contains(p)).count();
        assert!(n > 0, "{} marks no points of dimension {}", t.name, t.dim);
    }
    // The tissue label marks every cell of the finest level.
    let tissue = finest.stratum_points("tissue", 3).unwrap();
    let n = tissue.iter().filter(|p| cells.contains(p)).count();
    assert_eq!(n, cells.len());
}

#[test]
fn levels_are_coarse_first_and_linked() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("unit_square.msh"), 2, &mut |_| {}).unwrap();
    let levels = mesh.levels();
    assert_eq!(mesh.finest().as_raw(), levels[2].as_raw());
    assert!(levels[0].coarse_dm().unwrap().is_none());
    for pair in levels.windows(2) {
        let coarse = pair[1].coarse_dm().unwrap().unwrap();
        assert_eq!(coarse.as_raw(), pair[0].as_raw());
        assert_eq!(global_cells(&pair[1]), 4 * global_cells(&pair[0]));
    }
}

#[test]
fn zero_refinements_has_one_level() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("unit_square.msh"), 0, &mut |_| {}).unwrap();
    assert_eq!(mesh.levels().len(), 1);
    assert_eq!(mesh.finest().as_raw(), mesh.levels()[0].as_raw());
    assert_eq!(mesh.finest().dimension().unwrap(), 2);
    assert_eq!(mesh.finest().coordinate_dimension().unwrap(), 2);
    assert!((area(mesh.finest()) - 1.0).abs() < 1e-12);
}

#[test]
fn load_leaves_the_options_unchanged() {
    let p = Petsc::init(&[]).unwrap();
    Mesh::load(&p, &scene("unit_square.msh"), 0, &mut |_| {}).unwrap();
    assert_eq!(p.option("-dm_plex_gmsh_use_regions").unwrap(), None);
}

#[test]
fn missing_mesh_file_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let path = fixture("no_such_mesh.msh");
    let e = Mesh::load(&p, &scene_at(path.clone(), 2), 0, &mut |_| {})
        .err()
        .unwrap();
    assert!(matches!(e, MeshError::NotFound { .. }), "{e:?}");
    assert_eq!(
        e.to_string(),
        format!("mesh file not found: {}", path.display())
    );
}

#[test]
fn malformed_mesh_file_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let dir = std::env::temp_dir().join(format!("voxstrata-mesh-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("broken.msh");
    std::fs::write(&path, "$MeshFormat\nnot a mesh\n").unwrap();
    let e = Mesh::load(&p, &scene_at(path.clone(), 2), 0, &mut |_| {})
        .err()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(matches!(e, MeshError::Read { .. }), "{e:?}");
    let text = e.to_string();
    assert!(
        text.starts_with(&format!("cannot read mesh {}: PETSc error", path.display())),
        "{text}"
    );
}

#[test]
fn dimension_mismatch_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let path = fixture("unit_square.msh");
    let e = Mesh::load(&p, &scene_at(path.clone(), 3), 0, &mut |_| {})
        .err()
        .unwrap();
    assert_eq!(
        e.to_string(),
        format!(
            "mesh {} has dimension 2, but the scene has dimension 3",
            path.display()
        )
    );
}

/// The edge cut of the distributed mesh `dm` (distributed without overlap): the number of interior
/// faces whose two cells are owned by different processes, over all processes. Without overlap,
/// such a face is on both processes and is a ghost on exactly one of them; every other face is
/// on one process only. Collective.
fn edge_cut(dm: &Dm) -> i32 {
    let faces = dm.height_stratum(1).unwrap();
    let ghosts = dm.ghost_points().unwrap();
    let cut = ghosts.iter().filter(|p| faces.contains(p)).count();
    dm.comm().sum_int(cut as i32).unwrap()
}

/// The number of cells this process owns.
fn owned_cells(dm: &Dm) -> usize {
    let numbers = dm.cell_numbering().unwrap();
    numbers.iter().filter(|&&g| g >= 0).count()
}

/// Distributed meshes are partitioned compactly: the edge cut of the default partitioner is at
/// most a third of the cut of PETSc's `simple` partitioner (which splits the cells by their number
/// in the file), and every process owns cells.
#[test]
fn partition_is_compact() {
    let p = Petsc::init(&[]).unwrap();
    let scene = scene("tissue_small.msh");
    let mesh = Mesh::load(&p, &scene, 0, &mut |_| {}).unwrap();
    let simple = p
        .with_option("-petscpartitioner_type", Some("simple"), || {
            Mesh::load(&p, &scene, 0, &mut |_| {})
        })
        .unwrap();
    let (dm, dm_simple) = (mesh.finest(), simple.finest());
    let (cut, cut_simple) = (edge_cut(dm), edge_cut(dm_simple));
    let ranks = p.comm().size();
    if p.comm().rank() == 0 {
        println!("edge cut on {ranks} processes: default {cut}, simple {cut_simple}");
    }
    assert!(
        3 * cut <= cut_simple,
        "edge cut {cut} is more than a third of the simple partitioner's {cut_simple}"
    );
    assert!(
        owned_cells(dm) > 0,
        "process {} owns no cell",
        p.comm().rank()
    );
    assert_eq!(global_cells(dm), global_cells(dm_simple));
}

/// Loading a mesh again gives the same partition: it depends on the mesh and the number of
/// processes only, not on the partitionings before in this process.
#[test]
fn partition_is_reproducible() {
    let p = Petsc::init(&[]).unwrap();
    let scene = scene("tissue_small.msh");
    let first = Mesh::load(&p, &scene, 0, &mut |_| {}).unwrap();
    for _ in 0..2 {
        let again = Mesh::load(&p, &scene, 0, &mut |_| {}).unwrap();
        let (a, b) = (first.finest(), again.finest());
        // Not assert_eq: the coordinates are long.
        assert!(
            a.cell_numbering().unwrap() == b.cell_numbering().unwrap()
                && a.local_coordinates().unwrap() == b.local_coordinates().unwrap(),
            "process {}: the partition differs",
            p.comm().rank()
        );
    }
}

/// The vertices of the finest level this process owns and those it has as ghosts: `[owned,
/// ghosts]`.
fn owned_and_ghosts(dm: &Dm) -> [usize; 2] {
    let vertices = dm.depth_stratum(0).unwrap();
    let ghosts = dm.ghost_points().unwrap();
    let ghosts = ghosts.iter().filter(|p| vertices.contains(p)).count();
    [vertices.len() - ghosts, ghosts]
}

/// `Mesh::partition` reports the partitioner of the distribution and, over the processes, the
/// fewest and the most vertices of the finest level a process owns and has in its halo (the
/// ghosts it receives and the owned vertices it sends, once per process which has them as ghosts),
/// and their ratios: on one process all its vertices and no halo, ratios 1; on two the same halo
/// on both, every ghost vertex of either.
#[test]
fn partition_reports_partitioner_and_imbalance() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("tissue_small.msh"), 1, &mut |_| {}).unwrap();
    let partition = mesh.partition().unwrap();
    let comm = p.comm();
    let [owned, ghosts] = owned_and_ghosts(mesh.finest());
    let range = |n: usize| {
        let n = n as i32;
        [
            -comm.max_int(-n).unwrap() as usize,
            comm.max_int(n).unwrap() as usize,
        ]
    };
    let all_ghosts = comm.sum_int(ghosts as i32).unwrap() as usize;
    assert_eq!(partition.partitioner, mesh.partitioner());
    assert_eq!(partition.owned_vertices, range(owned));
    assert!(
        partition.owned_vertices[0] > 0,
        "every process owns vertices"
    );
    let ratio = |[min, max]: [usize; 2]| max as f64 / min as f64;
    let [fewest, most] = partition.halo_vertices;
    match comm.size() {
        1 => {
            assert_eq!(partition.halo_vertices, [0, 0]);
            assert_eq!(partition.imbalance(), [Some(1.0), Some(1.0)]);
        }
        size => {
            if size == 2 {
                assert_eq!(partition.halo_vertices, [all_ghosts; 2]);
            }
            assert!(fewest > 0, "every process has neighbours");
            assert!(range(ghosts)[1] <= most && most <= 2 * all_ghosts);
            assert_eq!(
                partition.imbalance(),
                [
                    Some(ratio(partition.owned_vertices)),
                    Some(ratio(partition.halo_vertices))
                ]
            );
        }
    }
}

/// PT-Scotch distributes the mesh where PETSc has it, else PETSc's `simple` partitioner; the
/// option `-petscpartitioner_type` selects another. The native PETSc has it
/// (`scripts/deps/build-native.sh`), so a build of the dependencies without it fails here.
#[test]
fn ptscotch_is_used_when_built() {
    let p = Petsc::init(&[]).unwrap();
    #[cfg(not(target_os = "wasi"))]
    assert!(
        p.has_external_package("ptscotch").unwrap(),
        "a native PETSc without PT-Scotch"
    );
    let scene = scene("tissue_small.msh");
    let expected = if p.has_external_package("ptscotch").unwrap() {
        "ptscotch"
    } else {
        "simple"
    };
    let mesh = Mesh::load(&p, &scene, 0, &mut |_| {}).unwrap();
    assert_eq!(mesh.partitioner(), expected);
    assert_eq!(mesh.partition().unwrap().partitioner, expected);
    let simple = p
        .with_option("-petscpartitioner_type", Some("simple"), || {
            Mesh::load(&p, &scene, 0, &mut |_| {})
        })
        .unwrap();
    assert_eq!(simple.partitioner(), "simple");
}

#[test]
fn local_bounds_cover_the_local_cells() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("tissue_small.msh"), 1, &mut |_| {}).unwrap();
    let [lo, hi] = mesh.local_bounds().expect("cells on every process");
    // Every vertex of every level of this process is inside, and the box is in the section
    // (200 x 200 um).
    for level in mesh.levels() {
        for x in level.local_coordinates().unwrap().as_chunks::<2>().0 {
            assert!((0..2).all(|i| lo[i] <= x[i] && x[i] <= hi[i]), "{x:?}");
        }
    }
    assert!(
        0.0 <= lo[0] && lo[0] < hi[0] && hi[0] <= 200.0,
        "{lo:?} {hi:?}"
    );
    assert!(
        0.0 <= lo[1] && lo[1] < hi[1] && hi[1] <= 200.0,
        "{lo:?} {hi:?}"
    );
    if p.comm().size() == 1 {
        assert_eq!([lo, hi], [[0.0, 0.0], [200.0, 200.0]]);
    }
}

/// The mesh file `file` as PETSc reads it, on process 0 (with the labels of the physical names),
/// before `Mesh::load` changes anything.
fn read_raw(p: &Petsc, file: &str) -> Dm {
    p.with_option("-dm_plex_gmsh_use_regions", Some("true"), || {
        Dm::plex_from_file(&p.comm(), &fixture(file), "mesh", true)
    })
    .unwrap()
}

/// The numbers of cells, edges and vertices of `dm` over all processes, each point counted by
/// its owner, and for each of its tags the numbers of the cells, edges and vertices it marks.
fn census(dm: &Dm, tags: &[Tag]) -> Vec<(String, [i32; 3])> {
    let ghosts = dm.ghost_points().unwrap();
    let strata = [2, 1, 0].map(|d| dm.depth_stratum(d).unwrap());
    let count = |points: &mut dyn Iterator<Item = petsc::Point>| -> [i32; 3] {
        let mut n = [0; 3];
        for point in points {
            if ghosts.binary_search(&point).is_ok() {
                continue;
            }
            let d = strata.iter().position(|s| s.contains(&point)).unwrap();
            n[d] += 1;
        }
        n.map(|k| dm.comm().sum_int(k).unwrap())
    };
    let all = strata.clone().into_iter().flatten();
    let mut census = vec![("mesh".to_string(), count(&mut all.into_iter()))];
    for tag in tags {
        let mut points = Vec::new();
        for value in dm.label_values(&tag.name).unwrap() {
            points.extend(dm.stratum_points(&tag.name, value).unwrap());
        }
        census.push((tag.name.clone(), count(&mut points.into_iter())));
    }
    census
}

/// `pinched.msh` has a vertex at (2, 1) where two holes touch, with two fans of cells around it:
/// loaded, it is two vertices at (2, 1), one per fan, so no vertex has more than two edges of the
/// boundary. The cells, the edges and the tags stay: each tag marks the same numbers of cells,
/// edges and vertices.
#[test]
fn pinched_vertex_is_split_per_fan() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("pinched.msh"), 0, &mut |_| {}).unwrap();
    let names: Vec<&str> = mesh.tags().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        ["domain", "hole_wall", "inner_line", "left", "right", "rim"]
    );
    let raw = read_raw(&p, "pinched.msh");
    let before = census(&raw, mesh.tags());
    let after = census(&mesh.levels()[0], mesh.tags());
    for ((name, b), (_, a)) in before.iter().zip(&after) {
        println!("{name}: cells, edges, vertices {b:?} as read, {a:?} loaded");
        // One more vertex in the mesh and on `hole_wall`, which marks the edges around it.
        let extra = i32::from(name == "mesh");
        assert_eq!(a, &[b[0], b[1], b[2] + extra], "{name}");
    }
    // Two owned vertices at (2, 1), and a vertex with at most two edges of the boundary on
    // each process.
    let dm = &mesh.levels()[0];
    let vertices = dm.depth_stratum(0).unwrap();
    let ghosts = dm.ghost_points().unwrap();
    let dim = dm.coordinate_dimension().unwrap();
    let coordinates = dm.local_coordinates().unwrap();
    let at_pinch = vertices
        .clone()
        .filter(|v| ghosts.binary_search(v).is_err())
        .filter(|&v| {
            let i = (v - vertices.start) as usize * dim;
            (coordinates[i] - 2.0).abs() < 1e-12 && (coordinates[i + 1] - 1.0).abs() < 1e-12
        })
        .count();
    assert_eq!(dm.comm().sum_int(at_pinch as i32).unwrap(), 2);
    let mut boundary_edges = std::collections::BTreeMap::new();
    for face in dm.boundary_faces().unwrap() {
        for v in dm.cone(face).unwrap() {
            *boundary_edges.entry(v).or_insert(0) += 1;
        }
    }
    assert!(
        boundary_edges.values().all(|&n| n <= 2),
        "{boundary_edges:?}"
    );
}

/// A mesh without a vertex where the boundary touches itself is loaded as read: the same numbers
/// of cells, edges and vertices, and of the points of each tag.
#[test]
fn mesh_without_pinched_vertex_is_unchanged() {
    let p = Petsc::init(&[]).unwrap();
    for file in ["unit_square.msh", "tissue_small.msh", "lobule_toy.msh"] {
        let mesh = Mesh::load(&p, &scene(file), 0, &mut |_| {}).unwrap();
        let raw = read_raw(&p, file);
        assert_eq!(
            census(&raw, mesh.tags()),
            census(&mesh.levels()[0], mesh.tags()),
            "{file}"
        );
    }
}

/// The vertices of cell `cell` of `dm` (its local coordinates, set up).
fn cell_vertices(dm: &Dm, cell: Point) -> Vec<[f64; 2]> {
    let vertices = dm.depth_stratum(0).unwrap();
    let dim = dm.coordinate_dimension().unwrap();
    let coordinates = dm.local_coordinates().unwrap();
    dm.closure(cell)
        .unwrap()
        .into_iter()
        .filter(|p| vertices.contains(p))
        .map(|v| {
            let i = (v - vertices.start) as usize * dim;
            [coordinates[i], coordinates[i + 1]]
        })
        .collect()
}

/// Whether `x` lies in the triangle `t`, up to `tolerance` (um) outside its edges.
fn in_triangle(x: [f64; 2], t: &[[f64; 2]], tolerance: f64) -> bool {
    let cross = |a: [f64; 2], b: [f64; 2], p: [f64; 2]| {
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        ((p[0] - a[0]) * ey - (p[1] - a[1]) * ex) / ex.hypot(ey)
    };
    let sides: Vec<f64> = (0..3).map(|i| cross(t[i], t[(i + 1) % 3], x)).collect();
    sides.iter().all(|&s| s <= tolerance) || sides.iter().all(|&s| s >= -tolerance)
}

/// The coarse cell of every cell of every level contains its centroid: the numbering of the
/// regular refinement, on the distributed mesh.
#[test]
fn coarse_cell_contains_fine_centroids() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("lobule_toy.msh"), 2, &mut |_| {}).unwrap();
    let coarse = &mesh.levels()[0];
    let coarse_cells = coarse.height_stratum(0).unwrap();
    for (level, dm) in mesh.levels().iter().enumerate() {
        let cells = dm.height_stratum(0).unwrap();
        assert_eq!(cells.len(), coarse_cells.len() << (2 * level));
        for cell in cells.clone() {
            let fine = cell_vertices(dm, cell);
            assert_eq!(fine.len(), 3);
            let centroid = [0, 1].map(|i| fine.iter().map(|v| v[i]).sum::<f64>() / 3.0);
            let parent = mesh.coarse_cell(level, (cell - cells.start) as usize);
            assert!(parent < coarse_cells.len());
            if level == 0 {
                assert_eq!(parent, (cell - cells.start) as usize);
            }
            let triangle = cell_vertices(coarse, coarse_cells.start + parent as Point);
            assert!(
                in_triangle(centroid, &triangle, 1e-9),
                "level {level} cell {cell}: centroid {centroid:?} outside its coarse cell \
                 {parent} {triangle:?}"
            );
        }
    }
}

/// The tests `parallel_on_*_processes` run on several processes: the paths a single process does
/// not take (the distributed mesh, its partition, reductions over processes, the readability check
/// of process 0).
const PARALLEL_TESTS: [&str; 23] = [
    "mpi_world_has_the_expected_size",
    "gathered_vertex_values_follow_canonical_order",
    "vertex_values_follow_the_canonical_mesh",
    "gathered_element_values_are_sorted_by_id",
    "polygons_scene_loads",
    "from_generated_matches_load_of_the_same_mesh",
    "lobule_scene_loads",
    "mesher_error_names_the_polygons_file",
    "coarse_cell_contains_fine_centroids",
    "pinched_vertex_is_split_per_fan",
    "mesh_without_pinched_vertex_is_unchanged",
    "local_bounds_cover_the_local_cells",
    "tissue_area",
    "refinement_quadruples_cells",
    "tags_are_the_physical_names",
    "tags_survive_refinement",
    "levels_are_coarse_first_and_linked",
    "missing_mesh_file_is_error",
    "malformed_mesh_file_is_error",
    "partition_is_compact",
    "partition_is_reproducible",
    "partition_reports_partitioner_and_imbalance",
    "ptscotch_is_used_when_built",
];

#[test]
fn mpi_world_has_the_expected_size() {
    let p = Petsc::init(&[]).unwrap();
    assert_eq!(p.comm().size(), test_support::ranks());
}

#[test]
fn parallel_on_2_processes() {
    compare_with_one_process(2);
    test_support::parallel(2, &PARALLEL_TESTS);
}

#[test]
fn parallel_on_3_processes() {
    compare_with_one_process(3);
    test_support::parallel(3, &PARALLEL_TESTS);
}

/// The `TaggedMesh` of `lobule_toy.msh` (read on process 0 alone, converted with
/// `TaggedMesh::from_dm`) through `Mesh::from_generated` gives the mesh `Mesh::load` gives: the
/// same cells, tags, area and points per tag, on every level.
#[test]
fn from_generated_matches_load_of_the_same_mesh() {
    let p = Petsc::init(&[]).unwrap();
    let tagged = (p.comm().rank() == 0).then(|| {
        let dm = p
            .with_option("-dm_plex_gmsh_use_regions", Some("true"), || {
                Dm::plex_from_file(&p.comm_self(), &fixture("lobule_toy.msh"), "mesh", true)
            })
            .unwrap();
        GeneratedMesh::Triangles(TaggedMesh::from_dm(&dm).unwrap())
    });
    for refinements in [0, 1] {
        let generated = Mesh::from_generated(&p, tagged.as_ref(), refinements).unwrap();
        let loaded = Mesh::load(&p, &scene("lobule_toy.msh"), refinements, &mut |_| {}).unwrap();
        assert_eq!(generated.tags(), loaded.tags());
        assert_eq!(generated.levels().len(), loaded.levels().len());
        for (g, l) in generated.levels().iter().zip(loaded.levels()) {
            assert_eq!(global_cells(g), global_cells(l));
            let (a, b) = (area(g), area(l));
            assert!(((a - b) / b).abs() < 1e-12, "{a} != {b}");
            assert_eq!(census(g, generated.tags()), census(l, loaded.tags()));
        }
    }
}

/// The lobule scene of the example studies (one lobule, rings 0) meshed on process 0 and
/// distributed: its tags, the area of the analytic geometry, and 4 times the coarse cells after
/// one refinement.
#[test]
fn lobule_scene_loads() {
    let p = Petsc::init(&[]).unwrap();
    let scene = Scene::load(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobules/scene.json"),
    )
    .unwrap();
    let mesh = Mesh::load(&p, &scene, 1, &mut |_| {}).unwrap();
    assert_eq!(
        mesh.tags(),
        [
            tag("central_wall", 1),
            tag("field_cut", 1),
            tag("portal_wall", 1),
            tag("tissue", 2)
        ]
    );
    let exact = 227072.43481658038;
    let a = area(mesh.finest());
    assert!(
        ((a - exact) / exact).abs() < 1e-3,
        "area {a}, exact {exact}"
    );
    let coarse = global_cells(&mesh.levels()[0]);
    assert_eq!(global_cells(mesh.finest()), 4 * coarse);
    // Process 0 meshed, and holds the mesh and its quality.
    assert_eq!(mesh.generated().is_some(), p.comm().rank() == 0);
    if let Some((generated, quality)) = mesh.generated() {
        let (GeneratedMesh::Triangles(tagged), MeshQuality::Triangles(quality)) =
            (generated, quality)
        else {
            panic!("a 2D scene meshed in {}D", generated.dimension());
        };
        assert_eq!(tagged.triangles.len() as i32, coarse);
        assert_eq!(quality.triangles, tagged.triangles.len());
        assert!(quality.min_angle_deg >= 20.0, "{quality:?}");
    }
}

/// The area of the owned cells of `dm` which the label `name` marks with `value`, over all
/// processes.
fn tag_area(dm: &Dm, name: &str, value: Point) -> f64 {
    let cells = dm.height_stratum(0).unwrap();
    let numbers = dm.cell_numbering().unwrap();
    let local: f64 = dm
        .stratum_points(name, value)
        .unwrap()
        .into_iter()
        .filter(|p| cells.contains(p) && numbers[(p - cells.start) as usize] >= 0)
        .map(|c| dm.cell_volume(c).unwrap())
        .sum();
    dm.comm().sum_real(local).unwrap()
}

/// A polygons scene the mesher meshes (two areas with an interface between them, a chain
/// dividing one area, a hole with a wall): every tag of the file on every level, the areas
/// exactly those of the polygons, and the chain inside an area kept.
#[test]
fn polygons_scene_loads() {
    let p = Petsc::init(&[]).unwrap();
    let contracts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/contracts");
    let scene = Scene::load(contracts.join("scene-polygons-two-areas.json")).unwrap();
    let mesh = Mesh::load(&p, &scene, 1, &mut |_| {}).unwrap();
    assert_eq!(
        mesh.tags(),
        [
            tag("border", 1),
            tag("divider", 1),
            tag("hole_wall", 1),
            tag("interface", 1),
            tag("lower", 2),
            tag("upper", 2)
        ]
    );
    for level in mesh.levels() {
        let total = area(level);
        assert!((total - 9600.0).abs() <= 1e-9 * 9600.0, "{total}");
        let upper = tag_area(level, "upper", 1);
        let lower = tag_area(level, "lower", 2);
        assert!((upper - 5000.0).abs() <= 1e-9 * 5000.0, "{upper}");
        assert!((lower - 4600.0).abs() <= 1e-9 * 4600.0, "{lower}");
    }
    let finest = mesh.finest();
    let edges = finest.depth_stratum(1).unwrap();
    let divider = finest.stratum_points("divider", 1).unwrap();
    // Some process has edges of the chain (each process only its own part of the mesh).
    let local = divider.iter().filter(|e| edges.contains(e)).count();
    assert!(finest.comm().sum_int(local as Point).unwrap() > 0);
    if let Some((generated, quality)) = mesh.generated() {
        let (GeneratedMesh::Triangles(tagged), MeshQuality::Triangles(quality)) =
            (generated, quality)
        else {
            panic!("a 2D scene meshed in {}D", generated.dimension());
        };
        assert_eq!(tagged.tags.len(), 6);
        assert!(quality.min_angle_deg >= 20.0, "{quality:?}");
    }
}

/// A polygons scene the mesher cannot mesh (a ring crossing itself): an error on every process
/// which names the polygons file and the crossing.
#[test]
fn mesher_error_names_the_polygons_file() {
    let p = Petsc::init(&[]).unwrap();
    let contracts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/contracts");
    let scene = Scene::load(contracts.join("scene-polygons-self-intersecting.json")).unwrap();
    let err = Mesh::load(&p, &scene, 0, &mut |_| {}).unwrap_err();
    let MeshError::Mesher { message } = &err else {
        panic!("{err:?}");
    };
    let file = std::path::absolute(contracts.join("polygons-self-intersecting.geojson")).unwrap();
    assert!(message.contains(&file.display().to_string()), "{message}");
    assert!(message.contains("cross at (50, 50) um"), "{message}");
    assert_eq!(err.to_string(), *message);
    assert!(err.is_collective());
}

/// Set in the runs of [`PARTITION_TESTS`] under `mpiexec`: the directory of the outcomes of one
/// process to compare with ([`compare_with_one_process`]).
const REFERENCE: &str = "VOXSTRATA_TEST_MESH_REFERENCE";

/// The tests which compare their outcome on several processes with the outcome on one: the
/// element ids and the canonical mesh are partition independent.
const PARTITION_TESTS: [&str; 3] = [
    "element_ids_are_partition_independent",
    "fine_element_ids_are_partition_independent",
    "canonical_mesh_is_partition_independent",
];

/// Writes the outcomes of [`PARTITION_TESTS`] on this process alone, then runs each of them on
/// `ranks` processes to compare (nothing inside a run under `mpiexec`).
fn compare_with_one_process(ranks: usize) {
    if std::env::var_os(test_support::MPI_RANKS).is_some() {
        return;
    }
    /// The directory of the outcomes, removed when the test ends, also when it fails.
    struct Reference(PathBuf);
    impl Drop for Reference {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let reference = Reference(
        Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("mesh-reference-{ranks}-{}", std::process::id())),
    );
    let dir = &reference.0;
    std::fs::create_dir_all(dir).unwrap();
    {
        let p = Petsc::init(&[]).unwrap();
        let outcomes = [
            element_outcomes(&p),
            fine_outcomes(&p),
            canonical_outcomes(&p),
        ];
        for (key, text) in outcomes.into_iter().flatten() {
            std::fs::write(dir.join(key), text.expect("one process")).unwrap();
        }
        // MPI is finalized before mpiexec starts.
    }
    test_support::parallel_with_env(
        ranks,
        &PARTITION_TESTS,
        &[(REFERENCE, dir.to_str().unwrap())],
    );
}

/// Compares `outcome` (on process 0) with the outcome `key` of one process, if this is a run of
/// [`compare_with_one_process`]: the same lines, the numbers in them equal up to `tolerance`
/// relative to their size (at least 1); exactly equal with a tolerance of 0.
fn compare(key: &str, outcome: Option<&str>, tolerance: f64) {
    let (Ok(dir), Some(outcome)) = (std::env::var(REFERENCE), outcome) else {
        return;
    };
    let reference = std::fs::read_to_string(Path::new(&dir).join(key)).unwrap();
    let (lines, reference_lines) = (outcome.lines().count(), reference.lines().count());
    assert_eq!(lines, reference_lines, "{key}: lines");
    for (i, (a, b)) in outcome.lines().zip(reference.lines()).enumerate() {
        if a == b {
            continue;
        }
        let close = tolerance > 0.0 && {
            let (x, y): (Vec<&str>, Vec<&str>) = (a.split(' ').collect(), b.split(' ').collect());
            x.len() == y.len()
                && x.iter().zip(&y).all(|(x, y)| {
                    x == y
                        || match (x.parse::<f64>(), y.parse::<f64>()) {
                            (Ok(x), Ok(y)) => (x - y).abs() <= tolerance * y.abs().max(1.0),
                            _ => false,
                        }
                })
        };
        assert!(
            close,
            "{key} line {i}: {a:?} on {} processes, {b:?} on one",
            test_support::ranks()
        );
    }
}

/// The meshes of [`PARTITION_TESTS`], refined twice: the gmsh fixture of a lobule, the lobule
/// scene of the example studies (meshed by the mesher), and a mesh whose pinched vertex is split.
fn partition_meshes(p: &Petsc) -> Vec<(&'static str, Mesh)> {
    vec![
        (
            "lobule_toy",
            Mesh::load(p, &scene("lobule_toy.msh"), 2, &mut |_| {}).unwrap(),
        ),
        (
            "lobule",
            Mesh::load(p, &lobule_scene(), 2, &mut |_| {}).unwrap(),
        ),
        (
            "pinched",
            Mesh::load(p, &scene("pinched.msh"), 2, &mut |_| {}).unwrap(),
        ),
    ]
}

/// The lobule scene of the example studies (one lobule, rings 0).
fn lobule_scene() -> Scene {
    Scene::load(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/studies/lobules/scene.json"),
    )
    .unwrap()
}

/// The id and the centroid of every cell of level `level` over all processes, on process 0 as
/// lines `id x y` sorted by id; `None` on the others. The ids are the element ids on level 0
/// ([`Mesh::element_ids`]), the fine element ids on the others; on every level, they are the
/// numbers from 0 of the cells of the level, each once.
fn ids_and_centroids(mesh: &Mesh, level: usize) -> Option<String> {
    let dm = &mesh.levels()[level];
    let cells = dm.height_stratum(0).unwrap();
    let mut bytes = Vec::new();
    for cell in cells.clone() {
        let c = (cell - cells.start) as usize;
        let id = mesh.fine_element_id(level, c);
        if level == 0 {
            assert_eq!(id, mesh.element_ids()[c]);
        } else {
            assert_eq!(
                id >> (2 * level),
                mesh.element_ids()[mesh.coarse_cell(level, c)]
            );
        }
        let vertices = cell_vertices(dm, cell);
        let centroid = [0, 1].map(|i| vertices.iter().map(|v| v[i]).sum::<f64>() / 3.0);
        bytes.extend(id.to_le_bytes());
        bytes.extend(centroid[0].to_le_bytes());
        bytes.extend(centroid[1].to_le_bytes());
    }
    assert_eq!(
        mesh.element_ids().len(),
        mesh.levels()[0].height_stratum(0).unwrap().len()
    );
    let n = global_cells(dm) as u64;
    let gathered = dm.comm().gather_bytes(0, &bytes).unwrap()?;
    let mut rows: Vec<(u64, f64, f64)> = gathered
        .concat()
        .as_chunks::<24>()
        .0
        .iter()
        .map(|r| {
            let word = |i: usize| <[u8; 8]>::try_from(&r[8 * i..8 * i + 8]).unwrap();
            (
                u64::from_le_bytes(word(0)),
                f64::from_le_bytes(word(1)),
                f64::from_le_bytes(word(2)),
            )
        })
        .collect();
    rows.sort_by_key(|r| r.0);
    let ids: Vec<u64> = rows.iter().map(|r| r.0).collect();
    assert!(
        ids.iter().copied().eq(0..n),
        "level {level}: the ids are not 0..{n}, each once"
    );
    Some(
        rows.iter()
            .map(|(id, x, y)| format!("{id} {x:?} {y:?}\n"))
            .collect(),
    )
}

/// The outcomes of [`element_ids_are_partition_independent`], keyed by mesh.
fn element_outcomes(p: &Petsc) -> Vec<(String, Option<String>)> {
    partition_meshes(p)
        .into_iter()
        .map(|(name, mesh)| {
            if p.comm().size() == 1 {
                // The numbers of the cells of the undistributed mesh.
                let n = mesh.levels()[0].height_stratum(0).unwrap().len() as u64;
                assert!(mesh.element_ids().iter().copied().eq(0..n), "{name}");
            }
            (format!("{name}-elements"), ids_and_centroids(&mesh, 0))
        })
        .collect()
}

/// Each coarse cell has the element id of its cell in the undistributed mesh, on any number of
/// processes: the ids are 0..n, each once over the processes, and the centroid of the cell of
/// each id is that on one process.
#[test]
fn element_ids_are_partition_independent() {
    let p = Petsc::init(&[]).unwrap();
    for (key, outcome) in element_outcomes(&p) {
        compare(&key, outcome.as_deref(), 1e-12);
    }
}

/// The outcomes of [`fine_element_ids_are_partition_independent`], keyed by mesh and level.
fn fine_outcomes(p: &Petsc) -> Vec<(String, Option<String>)> {
    let mut outcomes = Vec::new();
    for (name, mesh) in partition_meshes(p) {
        for level in [1, 2] {
            outcomes.push((
                format!("{name}-level-{level}"),
                ids_and_centroids(&mesh, level),
            ));
        }
    }
    outcomes
}

/// The fine element ids of the cells of levels 1 and 2 are partition independent as the element
/// ids are: the numbering of the regular refinement (children consecutive, in the order of their
/// parents, the same children of a parent on every process) on the distributed mesh.
#[test]
fn fine_element_ids_are_partition_independent() {
    let p = Petsc::init(&[]).unwrap();
    for (key, outcome) in fine_outcomes(&p) {
        compare(&key, outcome.as_deref(), 1e-12);
    }
}

/// `canonical` as text: every value of every array, the coordinates as the bits of the numbers.
fn canonical_text(canonical: &CanonicalMesh) -> String {
    let mut text = format!("vertices {}\n", canonical.vertex_count());
    for v in 0..canonical.vertex_count() {
        let bits: Vec<String> = (canonical.vertex(v).iter())
            .map(|x| format!("{:016x}", x.to_bits()))
            .collect();
        text.push_str(&format!("{}\n", bits.join(" ")));
    }
    text.push_str(&format!("cells {}\n", canonical.cell_count()));
    for (c, e) in canonical.element.iter().enumerate() {
        let corners: Vec<String> = canonical.cell(c).iter().map(u32::to_string).collect();
        text.push_str(&format!("{} {e}\n", corners.join(" ")));
    }
    for tag in &canonical.tags {
        text.push_str(&format!(
            "tag {} {} cells {} facets {}\n",
            tag.name,
            tag.dim,
            tag.cells.len(),
            tag.facets.len() / canonical.dimension
        ));
        for t in &tag.cells {
            text.push_str(&format!("{t}\n"));
        }
        for facet in tag.facets.chunks_exact(canonical.dimension) {
            let corners: Vec<String> = facet.iter().map(u32::to_string).collect();
            text.push_str(&format!("{}\n", corners.join(" ")));
        }
    }
    text
}

/// What the canonical mesh of a mesh holds, from the distributed mesh (collective).
struct Expected {
    /// The cells of the finest level and of the coarse level.
    cells: [usize; 2],
    area: f64,
    tags: Vec<Tag>,
    /// [`census`] of the finest level.
    census: Vec<(String, [i32; 3])>,
}

impl Expected {
    fn of(mesh: &Mesh) -> Expected {
        Expected {
            cells: [global_cells(mesh.finest()), global_cells(&mesh.levels()[0])]
                .map(|n| n as usize),
            area: area(mesh.finest()),
            tags: mesh.tags().to_vec(),
            census: census(mesh.finest(), mesh.tags()),
        }
    }
}

/// What holds for the canonical mesh on any number of processes: every cell of the finest level
/// once, counterclockwise, the coarse elements in order, the vertices numbered by first
/// appearance, the area that of the mesh, each tag on the triangles or the edges it marks.
fn check_canonical(name: &str, expected: &Expected, canonical: &CanonicalMesh) {
    assert_eq!(canonical.dimension, 2, "{name}");
    let n = canonical.cell_count();
    assert_eq!(n, expected.cells[0], "{name}");
    assert_eq!(canonical.element.len(), n, "{name}");
    assert!(
        canonical.element.is_sorted(),
        "{name}: the elements are not sorted"
    );
    assert_eq!(
        canonical.element.last().map(|&e| e as usize + 1),
        Some(expected.cells[1]),
        "{name}"
    );
    let mut next = 0;
    let mut area = 0.0;
    for t in canonical.cells.as_chunks::<3>().0 {
        for &v in t {
            assert!(v <= next, "{name}: vertex {v} appears before {next}");
            next = next.max(v + 1);
        }
        let [a, b, c] = t.map(|v| canonical.vertex(v as usize));
        let twice = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        assert!(
            twice > 0.0,
            "{name}: triangle {t:?} is not counterclockwise"
        );
        area += twice / 2.0;
    }
    assert_eq!(next as usize, canonical.vertex_count(), "{name}");
    let exact = expected.area;
    assert!(
        ((area - exact) / exact).abs() < 1e-12,
        "{name}: area {area}, {exact}"
    );
    let names: Vec<(&str, u8)> = canonical
        .tags
        .iter()
        .map(|t| (t.name.as_str(), t.dim))
        .collect();
    let tags: Vec<(&str, u8)> = expected
        .tags
        .iter()
        .map(|t| (t.name.as_str(), t.dim))
        .collect();
    assert_eq!(names, tags, "{name}");
    for tag in &canonical.tags {
        let [cells, edges, _] = expected
            .census
            .iter()
            .find(|(n, _)| *n == tag.name)
            .unwrap()
            .1;
        let pairs = tag.facets.as_chunks::<2>().0;
        assert!(
            tag.cells.is_sorted() && pairs.is_sorted(),
            "{name} {}",
            tag.name
        );
        match tag.dim {
            2 => assert_eq!((tag.cells.len(), pairs.len()), (cells as usize, 0)),
            1 => assert_eq!((tag.cells.len(), pairs.len()), (0, edges as usize)),
            _ => panic!("{name}: tag {} of dimension {}", tag.name, tag.dim),
        }
        assert!(pairs.iter().all(|[a, b]| a < b), "{name} {}", tag.name);
    }
}

/// The number of cells of level `level` over all processes.
fn mesh_cells(mesh: &Mesh, level: usize) -> u64 {
    global_cells(&mesh.levels()[level]) as u64
}

/// The outcomes of [`canonical_mesh_is_partition_independent`], keyed by mesh.
fn canonical_outcomes(p: &Petsc) -> Vec<(String, Option<String>)> {
    partition_meshes(p)
        .into_iter()
        .map(|(name, mesh)| {
            let expected = Expected::of(&mesh);
            let canonical = mesh.canonical().unwrap();
            assert_eq!(canonical.is_some(), p.comm().rank() == 0, "{name}");
            let text = canonical.map(|c| {
                check_canonical(name, &expected, &c);
                canonical_text(&c)
            });
            (format!("{name}-canonical"), text)
        })
        .collect()
}

/// The canonical finest mesh on process 0 is the same, bitwise, on any number of processes.
#[test]
fn canonical_mesh_is_partition_independent() {
    let p = Petsc::init(&[]).unwrap();
    for (key, outcome) in canonical_outcomes(&p) {
        compare(&key, outcome.as_deref(), 0.0);
    }
}

/// Values at the local vertices of the finest level, gathered on process 0, are in the order of
/// the vertices of the canonical mesh: `x + 2 y` at each local vertex gives `x + 2 y` at each
/// canonical vertex, exactly (also at the two copies of a split pinched vertex).
#[test]
fn gathered_vertex_values_follow_canonical_order() {
    let p = Petsc::init(&[]).unwrap();
    for (file, refinements) in [
        ("lobule_toy.msh", 1),
        ("pinched.msh", 1),
        ("unit_square.msh", 0),
    ] {
        let mesh = Mesh::load(&p, &scene(file), refinements, &mut |_| {}).unwrap();
        let canonical = mesh.canonical().unwrap();
        let dm = mesh.finest();
        let vertices = dm.depth_stratum(0).unwrap();
        let dim = dm.coordinate_dimension().unwrap();
        let coordinates = dm.local_coordinates().unwrap();
        let values: Vec<f64> = vertices
            .clone()
            .map(|v| {
                let i = (v - vertices.start) as usize * dim;
                coordinates[i] + 2.0 * coordinates[i + 1]
            })
            .collect();
        for _ in 0..2 {
            // Again: the order of the vertices is kept from the first gather.
            let gathered = mesh.gather_vertex_values(&values).unwrap();
            assert_eq!(gathered.is_some(), p.comm().rank() == 0);
            if let (Some(gathered), Some(canonical)) = (gathered, &canonical) {
                let expected: Vec<f64> = canonical
                    .vertices
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|[x, y]| x + 2.0 * y)
                    .collect();
                assert!(
                    gathered == expected,
                    "{file}: the values are not in canonical order"
                );
            }
        }
        // Not one value per local vertex: an error on every process.
        let short = if p.comm().rank() == p.comm().size() - 1 {
            &values[1..]
        } else {
            &values[..]
        };
        let e = mesh.gather_vertex_values(short).unwrap_err();
        assert!(e.to_string().contains("vertices"), "{e}");
    }
}

/// Rows of values per element, gathered on process 0, sorted by element id; a wrong number of
/// values on one process is an error on every process.
#[test]
fn gathered_element_values_are_sorted_by_id() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("lobule_toy.msh"), 0, &mut |_| {}).unwrap();
    let ids = mesh.element_ids();
    let values: Vec<f64> = ids
        .iter()
        .flat_map(|&id| [id as f64, -2.0 * id as f64])
        .collect();
    let gathered = mesh.gather_element_values(ids, &values, 2).unwrap();
    assert_eq!(gathered.is_some(), p.comm().rank() == 0);
    let n = mesh_cells(&mesh, 0);
    if let Some((ids, values)) = gathered {
        assert!(ids.iter().copied().eq(0..n));
        let expected: Vec<f64> = (0..n)
            .flat_map(|id| [id as f64, -2.0 * id as f64])
            .collect();
        assert_eq!(values, expected);
    }
    let short = if p.comm().rank() == p.comm().size() - 1 {
        &values[1..]
    } else {
        &values[..]
    };
    let e = mesh.gather_element_values(ids, short, 2).unwrap_err();
    assert!(e.to_string().contains("width 2"), "{e}");
    // A width of its own on the last process (on several): an error on every process.
    if p.comm().size() > 1 {
        let last = p.comm().rank() == p.comm().size() - 1;
        let narrow: Vec<f64> = ids.iter().map(|&id| id as f64).collect();
        let (values, width) = if last { (&narrow, 1) } else { (&values, 2) };
        let e = mesh.gather_element_values(ids, values, width).unwrap_err();
        assert!(e.is_collective(), "{e}");
        assert!(e.to_string().contains("widths from 1 to 2"), "{e}");
    }
}

/// Vertex values are gathered after the canonical mesh, which makes their order: before it, a
/// gather is an error on every process.
#[test]
fn vertex_values_follow_the_canonical_mesh() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = Mesh::load(&p, &scene("unit_square.msh"), 0, &mut |_| {}).unwrap();
    let values = vec![1.0; mesh.finest().depth_stratum(0).unwrap().len()];
    let e = mesh.gather_vertex_values(&values).unwrap_err();
    assert!(e.is_collective(), "{e}");
    assert!(e.to_string().contains("after Mesh::canonical"), "{e}");
    mesh.canonical().unwrap();
    let gathered = mesh.gather_vertex_values(&values).unwrap();
    assert_eq!(gathered.is_some(), p.comm().rank() == 0);
}
