//! Tests of the DMPlex queries, the options database and the reductions over a communicator.
//! nextest runs each test in its own process, so every test initializes PETSc once.

use std::path::Path;
use std::ptr::{null, null_mut};

use petsc::sys;
use petsc::{Comm, Dm, InsertMode, Petsc, Vector};

/// A box mesh of 2 x 2 quadrilaterals of [0, 2] x [0, 1], with the boundary label `marker`.
fn quad_box(comm: &Comm) -> Dm {
    box_mesh(comm, [2, 2], [2.0, 1.0])
}

/// A box mesh of `faces` quadrilaterals of [0, upper[0]] x [0, upper[1]], with the boundary label
/// `marker`.
fn box_mesh(comm: &Comm, faces: [sys::PetscInt; 2], upper: [f64; 2]) -> Dm {
    let mut dm: sys::DM = null_mut();
    let lower = [0.0, 0.0];
    // SAFETY: valid arguments; `dm` receives a new DM whose reference `Dm` takes.
    unsafe {
        assert_eq!(
            sys::DMPlexCreateBoxMesh(
                comm.as_raw(),
                2,
                false,
                faces.as_ptr(),
                lower.as_ptr(),
                upper.as_ptr(),
                null(),
                true,
                0,
                false,
                &mut dm
            ),
            0
        );
        Dm::from_raw(dm)
    }
}

#[test]
fn plex_strata_and_dimension() {
    let p = Petsc::init(&[]).unwrap();
    let dm = quad_box(&p.comm());
    assert_eq!(dm.dimension().unwrap(), 2);
    assert_eq!(dm.coordinate_dimension().unwrap(), 2);
    // Cells first, then vertices, then edges.
    assert_eq!(dm.height_stratum(0).unwrap(), 0..4);
    assert_eq!(dm.depth_stratum(0).unwrap(), 4..13);
    assert_eq!(dm.depth_stratum(1).unwrap(), 13..25);
    assert_eq!(dm.height_stratum(1).unwrap(), dm.depth_stratum(1).unwrap());
}

#[test]
fn cell_volumes_and_numbering() {
    let p = Petsc::init(&[]).unwrap();
    let dm = quad_box(&p.comm());
    for c in dm.height_stratum(0).unwrap() {
        assert!((dm.cell_volume(c).unwrap() - 0.5).abs() < 1e-14);
    }
    // One process owns every cell: the global numbers are 0..4.
    let mut numbers = dm.cell_numbering().unwrap();
    numbers.sort();
    assert_eq!(numbers, [0, 1, 2, 3]);
}

#[test]
fn cell_volume_of_a_vertex_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let dm = quad_box(&p.comm());
    let vertex = dm.depth_stratum(0).unwrap().start;
    assert!(dm.cell_volume(vertex).is_err());
}

#[test]
fn labels_and_strata() {
    let p = Petsc::init(&[]).unwrap();
    let dm = quad_box(&p.comm());
    let names = dm.label_names().unwrap();
    for name in ["depth", "marker", "Face Sets"] {
        assert!(names.iter().any(|n| n == name), "{name} in {names:?}");
    }
    assert!(dm.has_label("marker").unwrap());
    assert!(!dm.has_label("nothing").unwrap());
    assert_eq!(dm.label_values("marker").unwrap(), [1]);
    // The boundary: 8 edges and 8 vertices.
    let edges = dm.depth_stratum(1).unwrap();
    let points = dm.stratum_points("marker", 1).unwrap();
    assert_eq!(points.len(), 16);
    assert_eq!(points.iter().filter(|p| edges.contains(p)).count(), 8);
    // Absent labels and values have no points.
    assert!(dm.label_values("nothing").unwrap().is_empty());
    assert!(dm.stratum_points("nothing", 1).unwrap().is_empty());
    assert!(dm.stratum_points("marker", 7).unwrap().is_empty());
}

#[test]
fn label_name_with_nul_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let dm = quad_box(&p.comm());
    let e = dm.has_label("a\0b").unwrap_err();
    assert_eq!(e.code, sys::PETSC_ERR_ARG_WRONG);
}

#[test]
fn refine_quadruples_cells_and_keeps_labels() {
    let p = Petsc::init(&[]).unwrap();
    let coarse = quad_box(&p.comm());
    let mut fine = coarse.refine().unwrap();
    assert_eq!(fine.height_stratum(0).unwrap().len(), 16);
    // The boundary is twice as finely divided: 16 edges and 16 vertices.
    assert_eq!(fine.stratum_points("marker", 1).unwrap().len(), 32);
    assert!(fine.coarse_dm().unwrap().is_none());
    fine.set_coarse_dm(&coarse).unwrap();
    let c = fine.coarse_dm().unwrap().unwrap();
    assert_eq!(c.as_raw(), coarse.as_raw());
}

#[test]
fn distribute_on_one_process_is_none() {
    let p = Petsc::init(&[]).unwrap();
    let dm = quad_box(&p.comm());
    assert!(dm.distribute(0).unwrap().is_none());
    assert_eq!(dm.comm().size(), 1);
}

#[test]
fn plex_from_missing_file_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let e = Dm::plex_from_file(&p.comm(), Path::new("/nonexistent/mesh.msh"), "mesh", true)
        .unwrap_err();
    assert!(e.message.contains("/nonexistent/mesh.msh"), "{e}");
}

#[test]
fn plex_from_file_with_unknown_extension_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let e = Dm::plex_from_file(&p.comm(), Path::new("/nonexistent/mesh.xyz"), "mesh", true)
        .unwrap_err();
    assert!(e.message.contains("mesh.xyz"), "{e}");
}

#[test]
fn options_get_set_clear() {
    let p = Petsc::init(&["-from_init", "3"]).unwrap();
    assert_eq!(p.option("-from_init").unwrap().as_deref(), Some("3"));
    assert_eq!(p.option("-unset").unwrap(), None);
    p.set_option("-flag", None).unwrap();
    assert_eq!(p.option("-flag").unwrap().as_deref(), Some(""));
    p.set_option("-flag", Some("yes")).unwrap();
    assert_eq!(p.option("-flag").unwrap().as_deref(), Some("yes"));
    p.clear_option("-flag").unwrap();
    assert_eq!(p.option("-flag").unwrap(), None);
    assert_eq!(
        p.set_option("no_dash", None).unwrap_err().code,
        sys::PETSC_ERR_ARG_WRONG
    );
}

#[test]
fn with_option_restores_the_previous_state() {
    let p = Petsc::init(&["-kept", "1"]).unwrap();
    let seen = p
        .with_option("-kept", Some("2"), || p.option("-kept"))
        .unwrap();
    assert_eq!(seen.as_deref(), Some("2"));
    assert_eq!(p.option("-kept").unwrap().as_deref(), Some("1"));
    let seen = p.with_option("-new", None, || p.option("-new")).unwrap();
    assert_eq!(seen.as_deref(), Some(""));
    assert_eq!(p.option("-new").unwrap(), None);
    // Also when the body fails.
    let e = p
        .with_option("-new", Some("x"), || -> petsc::Result<()> {
            Err(Dm::plex_from_file(&p.comm(), Path::new("/x.msh"), "m", true).unwrap_err())
        })
        .unwrap_err();
    assert!(e.message.contains("/x.msh"), "{e}");
    assert_eq!(p.option("-new").unwrap(), None);
}

#[test]
fn reductions_over_one_process() {
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    assert_eq!(comm.sum_int(3).unwrap(), 3);
    assert_eq!(comm.max_int(-1).unwrap(), -1);
    assert_eq!(comm.sum_real(0.25).unwrap(), 0.25);
    let one = p.comm_self();
    assert_eq!((one.rank(), one.size()), (0, 1));
    assert_eq!(one.sum_int(5).unwrap(), 5);
}

#[test]
fn refined_cell_volumes_need_local_coordinates() {
    let p = Petsc::init(&[]).unwrap();
    let fine = quad_box(&p.comm()).refine().unwrap();
    let cells = fine.height_stratum(0).unwrap();
    // The refined DM has global coordinates only: a noncollective query cannot make local ones.
    let e = fine.cell_volume(cells.start).unwrap_err();
    assert_eq!(e.code, sys::PETSC_ERR_ARG_WRONGSTATE);
    fine.set_up_local_coordinates().unwrap();
    let total: f64 = cells.map(|c| fine.cell_volume(c).unwrap()).sum();
    assert!((total - 2.0).abs() < 1e-14);
}

#[test]
fn ghost_points_of_a_distributed_mesh() {
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let mut dm = quad_box(&comm);
    if let Some(distributed) = dm.distribute(0).unwrap() {
        dm = distributed;
    }
    let ghosts = dm.ghost_points().unwrap();
    assert!(ghosts.is_sorted());
    if comm.size() == 1 {
        assert!(ghosts.is_empty());
    }
    // Each point is owned by one process: 4 cells, 9 vertices and 12 edges in all.
    let owned = |range: std::ops::Range<sys::PetscInt>| {
        let ghost = ghosts.iter().filter(|g| range.contains(g)).count();
        comm.sum_int((range.len() - ghost) as sys::PetscInt)
            .unwrap()
    };
    assert_eq!(owned(dm.height_stratum(0).unwrap()), 4);
    assert_eq!(owned(dm.depth_stratum(0).unwrap()), 9);
    assert_eq!(owned(dm.depth_stratum(1).unwrap()), 12);
}

/// A DM with dofs on the edges holds a value per edge of the mesh, shared by the processes which
/// have it: 1 from each process for each of its edges sums to the number of processes which have
/// the edge, 1 for an edge of one process (12 edges in all, owned once).
#[test]
fn point_dofs_sum_over_the_processes() {
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let mut dm = quad_box(&comm);
    if let Some(distributed) = dm.distribute(0).unwrap() {
        dm = distributed;
    }
    let edges = dm.with_point_dofs(1, 2).unwrap();
    let edge_points = dm.depth_stratum(1).unwrap();
    let mut local = Vector::create_local(&edges).unwrap();
    assert_eq!(local.local_size().unwrap(), 2 * edge_points.len());
    local.set(1.0).unwrap();
    let mut global = Vector::create_global(&edges).unwrap();
    assert_eq!(global.size().unwrap(), 2 * 12);
    global.set(0.0).unwrap();
    edges
        .local_to_global(&local, InsertMode::Add, &mut global)
        .unwrap();
    edges.global_to_local(&global, &mut local).unwrap();
    // An edge of two processes (between their cells) has 2, the others 1; none more.
    let ghosts = dm.ghost_points().unwrap();
    local
        .with_array(|values| {
            for edge in edge_points {
                let range = edges.local_dofs(edge).unwrap();
                assert_eq!(range.len(), 2);
                for &v in &values[range] {
                    assert!(v == 1.0 || v == 2.0, "edge {edge}: {v}");
                    if ghosts.binary_search(&edge).is_ok() {
                        assert_eq!(v, 2.0, "ghost edge {edge}");
                    }
                }
            }
        })
        .unwrap();
    // The vertices have no dofs.
    let vertex = dm.depth_stratum(0).unwrap().start;
    assert!(edges.local_dofs(vertex).unwrap().is_empty());
}

/// `local_to_global_max` takes, for each entry of the global vector, the largest of the entries
/// of the local vectors of the processes which have its point: the rank plus one, on the edges
/// of a mesh, is the largest rank which has the edge.
#[test]
fn local_to_global_max_takes_the_largest() {
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let mut dm = quad_box(&comm);
    if let Some(distributed) = dm.distribute(0).unwrap() {
        dm = distributed;
    }
    let edges = dm.with_point_dofs(1, 1).unwrap();
    let rank = comm.rank() as f64;
    let mut local = Vector::create_local(&edges).unwrap();
    local.set(rank + 1.0).unwrap();
    let mut global = Vector::create_global(&edges).unwrap();
    global.set(-5.0).unwrap();
    edges.local_to_global_max(&local, &mut global).unwrap();
    // Every edge is on some process: no entry stays at the start value (-infinity).
    global
        .with_array(|g| assert!(g.iter().all(|&v| v >= 1.0), "{g:?}"))
        .unwrap();
    // The largest is at least this process's own, at each of its edges.
    edges.global_to_local(&global, &mut local).unwrap();
    local
        .with_array(|l| assert!(l.iter().all(|&v| v >= rank + 1.0), "{l:?}"))
        .unwrap();
    // On one process, the values themselves; the largest over the processes is the size.
    let largest = global
        .with_array(|g| g.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        .unwrap();
    assert_eq!(comm.max_real(largest).unwrap(), comm.size() as f64);
}

#[test]
fn boundary_faces_and_supports() {
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let mut dm = quad_box(&comm);
    if let Some(distributed) = dm.distribute(0).unwrap() {
        dm = distributed;
    }
    let cells = dm.height_stratum(0).unwrap();
    let edges = dm.depth_stratum(1).unwrap();
    let boundary = dm.boundary_faces().unwrap();
    assert!(boundary.is_sorted());
    // A boundary edge has one cell, a local one.
    for &edge in &boundary {
        assert!(edges.contains(&edge), "{edge}");
        let support = dm.support(edge).unwrap();
        assert_eq!(support.len(), 1, "edge {edge}: {support:?}");
        assert!(cells.contains(&support[0]));
    }
    // The 2 x 2 box has 8 boundary edges, each on one process; the edges between the parts of
    // processes are not among them.
    let count = comm.sum_int(boundary.len() as sys::PetscInt).unwrap();
    assert_eq!(count, 8);
    // A cell has no support in 2D.
    assert!(dm.support(cells.start).unwrap().is_empty());
}

#[test]
fn cones_of_cells_and_edges() {
    let p = Petsc::init(&[]).unwrap();
    let dm = quad_box(&p.comm());
    let edges = dm.depth_stratum(1).unwrap();
    let vertices = dm.depth_stratum(0).unwrap();
    for cell in dm.height_stratum(0).unwrap() {
        let cone = dm.cone(cell).unwrap();
        assert_eq!(cone.len(), 4, "{cone:?}");
        // The cone is the closure after the cell, in order.
        assert_eq!(cone, dm.closure(cell).unwrap()[1..5]);
        for edge in cone {
            assert!(edges.contains(&edge));
            let ends = dm.cone(edge).unwrap();
            assert_eq!(ends.len(), 2);
            assert!(ends.iter().all(|v| vertices.contains(v)), "{ends:?}");
        }
    }
    assert!(dm.cone(vertices.start).unwrap().is_empty());
}

/// The star of a point, the points whose closure holds it: on two triangles sharing an edge, of a
/// shared vertex the vertex, its three edges and both cells; of the shared edge the edge and both
/// cells; each starting with the point.
#[test]
fn star_is_the_points_around() {
    let p = Petsc::init(&[]).unwrap();
    let coordinates = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let dm =
        Dm::plex_from_cells(&p.comm(), "two", 2, 3, &[0, 1, 2, 1, 3, 2], 2, &coordinates).unwrap();
    let cells = dm.height_stratum(0).unwrap();
    let edges = dm.depth_stratum(1).unwrap();
    let vertices = dm.depth_stratum(0).unwrap();
    // Vertex 1 of the cell list, at (1, 0).
    let vertex = vertices.start + 1;
    let star = dm.star(vertex).unwrap();
    assert_eq!(star[0], vertex);
    let mut around = star[1..].to_vec();
    around.sort_unstable();
    let star_edges: Vec<_> = around
        .iter()
        .filter(|e| edges.contains(e))
        .copied()
        .collect();
    let star_cells: Vec<_> = around
        .iter()
        .filter(|c| cells.contains(c))
        .copied()
        .collect();
    assert_eq!(star_edges.len(), 3, "{star:?}");
    assert_eq!(star_cells, cells.clone().collect::<Vec<_>>(), "{star:?}");
    assert_eq!(around.len(), 5, "{star:?}");
    for &edge in &star_edges {
        assert!(dm.cone(edge).unwrap().contains(&vertex), "{edge}");
    }
    // The shared edge: the one of two cells.
    let shared = star_edges
        .iter()
        .copied()
        .find(|&e| dm.support(e).unwrap().len() == 2)
        .unwrap();
    let star = dm.star(shared).unwrap();
    assert_eq!(star[0], shared);
    let mut around = star[1..].to_vec();
    around.sort_unstable();
    assert_eq!(around, cells.collect::<Vec<_>>());
}

/// The overlap of one cell: every cell which shares a vertex with a cell of the process, each
/// cell a leaf of the cell it is on its process, whose data a broadcast brings.
#[test]
fn overlap_holds_the_cells_around_the_vertices_of_local_cells() {
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let mut dm = box_mesh(&comm, [4, 4], [4.0, 4.0]);
    if let Some(distributed) = dm.distribute(0).unwrap() {
        dm = distributed;
    }
    let Some((overlap, sf)) = dm.distribute_overlap(1).unwrap() else {
        assert_eq!(comm.size(), 1);
        return;
    };
    let cells = dm.height_stratum(0).unwrap();
    let chart = |dm: &Dm| {
        (0..3)
            .map(|d| dm.depth_stratum(d).unwrap().end)
            .max()
            .unwrap()
    };
    let (roots, graph) = sf.graph().unwrap();
    assert_eq!(roots, chart(&dm) as usize);
    // The global number of each cell, from the process of the cell.
    let numbering = dm.cell_numbering().unwrap();
    let mut root_data = vec![-1.0; roots];
    for (c, &g) in cells.clone().zip(&numbering) {
        root_data[c as usize] = g as f64;
    }
    let mut leaf_data = vec![f64::NAN; chart(&overlap) as usize];
    sf.bcast(&root_data, &mut leaf_data).unwrap();
    let overlap_cells = overlap.height_stratum(0).unwrap();
    let mut numbers: Vec<i64> = overlap_cells
        .clone()
        .map(|c| leaf_data[c as usize] as i64)
        .collect();
    assert!(numbers.iter().all(|&g| (0..16).contains(&g)), "{numbers:?}");
    numbers.sort_unstable();
    numbers.dedup();
    assert_eq!(numbers.len(), overlap_cells.len());
    // The cells of this process are leaves of themselves.
    let mine: Vec<sys::PetscInt> = graph
        .iter()
        .filter(|l| l.rank == comm.rank() && overlap_cells.contains(&l.leaf))
        .map(|l| {
            assert!(cells.contains(&l.root), "{l:?}");
            assert_eq!(leaf_data[l.leaf as usize], root_data[l.root as usize]);
            l.leaf
        })
        .collect();
    assert_eq!(mine.len(), cells.len());
    // Around each vertex of a cell of this process, all its cells: 4 inside, 2 on a side, 1 at
    // a corner.
    let coordinates = overlap.local_coordinates().unwrap();
    let vertices = overlap.depth_stratum(0).unwrap();
    for &cell in &mine {
        for point in overlap.closure(cell).unwrap() {
            if !vertices.contains(&point) {
                continue;
            }
            let i = 2 * (point - vertices.start) as usize;
            let inside = |x: f64| if x > 0.0 && x < 4.0 { 2 } else { 1 };
            let expected = inside(coordinates[i]) * inside(coordinates[i + 1]);
            let mut around = Vec::new();
            for edge in overlap.support(point).unwrap() {
                around.extend(overlap.support(edge).unwrap());
            }
            around.sort_unstable();
            around.dedup();
            assert_eq!(around.len(), expected, "vertex {point}: {around:?}");
        }
    }
}

/// A mesh from a cell list: cells first in the order given, then the vertices; interpolated,
/// with labels set on its points.
#[test]
fn plex_from_cells_and_labels() {
    let p = Petsc::init(&[]).unwrap();
    // The unit square as two triangles, counterclockwise.
    let cells = [0, 1, 2, 0, 2, 3];
    let coordinates = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let mut dm = Dm::plex_from_cells(&p.comm(), "square", 2, 3, &cells, 2, &coordinates).unwrap();
    assert_eq!(dm.height_stratum(0).unwrap(), 0..2);
    assert_eq!(dm.depth_stratum(0).unwrap(), 2..6);
    assert_eq!(dm.depth_stratum(1).unwrap().len(), 5);
    assert_eq!(dm.local_coordinates().unwrap(), coordinates);
    let total: f64 = (0..2).map(|c| dm.cell_volume(c).unwrap()).sum();
    assert!((total - 1.0).abs() < 1e-14);
    dm.create_label("empty").unwrap();
    assert!(dm.has_label("empty").unwrap());
    assert!(dm.label_values("empty").unwrap().is_empty());
    dm.set_label_value("corner", 2, 7).unwrap();
    assert_eq!(dm.label_values("corner").unwrap(), [7]);
    assert_eq!(dm.stratum_points("corner", 7).unwrap(), [2]);
    // A cell naming a vertex which is not there.
    let e = Dm::plex_from_cells(&p.comm(), "bad", 2, 3, &[0, 1, 4], 2, &coordinates).unwrap_err();
    assert_eq!(e.code, sys::PETSC_ERR_ARG_SIZ);
}

/// `check_geometry` accepts a tetrahedron in PETSc's order of its vertices (negatively oriented
/// by the right-hand rule, `(v1 - v0) . ((v2 - v0) x (v3 - v0)) < 0`) and refuses it inverted,
/// and refuses a degenerate one.
#[test]
fn check_geometry_refuses_inverted_cells() {
    let p = Petsc::init(&[]).unwrap();
    let coordinates = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let tetrahedron = |cells: &[petsc::Point], coordinates: &[f64]| {
        let dm = Dm::plex_from_cells(&p.comm_self(), "tet", 3, 4, cells, 3, coordinates).unwrap();
        dm.check_geometry()
    };
    tetrahedron(&[0, 2, 1, 3], &coordinates).unwrap();
    let e = tetrahedron(&[0, 1, 2, 3], &coordinates).unwrap_err();
    assert!(e.message.contains("is inverted"), "{e}");
    let mut flat = coordinates;
    flat[11] = 0.0;
    let e = tetrahedron(&[0, 2, 1, 3], &flat).unwrap_err();
    assert!(e.message.contains("is inverted"), "{e}");
    // The triangles of the unit square, counterclockwise: PETSc's order in 2D.
    let square = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let dm = Dm::plex_from_cells(
        &p.comm_self(),
        "square",
        2,
        3,
        &[0, 1, 2, 0, 2, 3],
        2,
        &square,
    )
    .unwrap();
    dm.check_geometry().unwrap();
}

#[test]
fn partitioner_type_is_set_and_read_from_options() {
    let p = Petsc::init(&[]).unwrap();
    let dm = quad_box(&p.comm());
    let partitioner = dm.partitioner().unwrap();
    partitioner.set_type("simple").unwrap();
    assert_eq!(partitioner.type_name().unwrap(), "simple");
    // Without the option, the type stays as set.
    partitioner.set_from_options().unwrap();
    assert_eq!(partitioner.type_name().unwrap(), "simple");
    p.with_option("-petscpartitioner_type", Some("gather"), || {
        partitioner.set_from_options()
    })
    .unwrap();
    assert_eq!(partitioner.type_name().unwrap(), "gather");
    // The DM hands out the same partitioner.
    assert_eq!(dm.partitioner().unwrap().type_name().unwrap(), "gather");
    let e = partitioner.set_type("no_such_partitioner").unwrap_err();
    assert!(e.message.contains("no_such_partitioner"), "{e}");
    assert_eq!(partitioner.type_name().unwrap(), "gather");
}

/// The native builds of PETSc have the graph partitioner PT-Scotch (scripts/deps/build-native.sh).
#[test]
fn has_external_package() {
    let p = Petsc::init(&[]).unwrap();
    assert!(p.has_external_package("ptscotch").unwrap());
    assert!(p.has_external_package("PTScotch").unwrap());
    assert!(!p.has_external_package("no_such_package").unwrap());
    let e = p.has_external_package("a\0b").unwrap_err();
    assert!(e.message.contains("NUL"), "{e}");
}

/// The global cell numbers and the local coordinates of a 24 x 24 box mesh distributed by
/// PT-Scotch, after a reset of its random generator.
fn ptscotch_partition(p: &Petsc) -> (Vec<sys::PetscInt>, Vec<f64>) {
    let mut dm = box_mesh(&p.comm(), [24, 24], [1.0, 1.0]);
    dm.partitioner().unwrap().set_type("ptscotch").unwrap();
    p.reset_partitioner_random();
    if let Some(distributed) = dm.distribute(0).unwrap() {
        dm = distributed;
    }
    (
        dm.cell_numbering().unwrap(),
        dm.local_coordinates().unwrap(),
    )
}

/// After a reset of PT-Scotch's random generator, distributing the same mesh again gives the same
/// partition.
#[test]
fn partitioner_random_reset_repeats_the_partition() {
    let p = Petsc::init(&[]).unwrap();
    let first = ptscotch_partition(&p);
    for _ in 0..2 {
        // Not assert_eq: the coordinates are long.
        assert!(
            ptscotch_partition(&p) == first,
            "process {}: the partition differs",
            p.comm().rank()
        );
    }
}

/// The tests `parallel_on_*_processes` run on several processes: points shared between them, and
/// partitions.
const PARALLEL_TESTS: [&str; 9] = [
    "mpi_world_has_the_expected_size",
    "barrier_waits_for_every_process",
    "broadcast_bytes_of_the_root",
    "ghost_points_of_a_distributed_mesh",
    "boundary_faces_and_supports",
    "overlap_holds_the_cells_around_the_vertices_of_local_cells",
    "partitioner_random_reset_repeats_the_partition",
    "point_dofs_sum_over_the_processes",
    "local_to_global_max_takes_the_largest",
];

#[test]
fn mpi_world_has_the_expected_size() {
    let p = Petsc::init(&[]).unwrap();
    assert_eq!(p.comm().size(), test_support::ranks());
}

#[test]
fn barrier_waits_for_every_process() {
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    // One file per number of processes: the runs on 2 and 3 processes may overlap.
    let file = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("barrier")
        .join(comm.size().to_string());
    if comm.rank() == 0 {
        if file.exists() {
            std::fs::remove_file(&file).unwrap();
        }
        // Late, after the others reached the barrier.
        std::thread::sleep(std::time::Duration::from_millis(200));
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, "").unwrap();
    }
    comm.barrier().unwrap();
    assert!(
        file.exists(),
        "process {} passed the barrier early",
        comm.rank()
    );
    comm.barrier().unwrap();
}

/// The bytes of the root replace those of every other process, whatever their length.
#[test]
fn broadcast_bytes_of_the_root() {
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let root = comm.size() - 1;
    let mut data = if comm.rank() == root {
        b"the message of the last process".to_vec()
    } else {
        vec![7; comm.rank() + 2]
    };
    comm.broadcast_bytes(root, &mut data).unwrap();
    assert_eq!(data, b"the message of the last process");
    // Nothing: the others' bytes are cleared.
    let mut data = if comm.rank() == root {
        Vec::new()
    } else {
        vec![1, 2, 3]
    };
    comm.broadcast_bytes(root, &mut data).unwrap();
    assert!(data.is_empty());
}

#[test]
fn parallel_on_2_processes() {
    test_support::parallel(2, &PARALLEL_TESTS);
}

#[test]
fn parallel_on_3_processes() {
    test_support::parallel(3, &PARALLEL_TESTS);
}
