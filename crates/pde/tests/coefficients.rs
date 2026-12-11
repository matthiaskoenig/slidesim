//! Tests of coefficients at the quadrature points of a discretization: tables over maps, and map
//! errors which name the map, the point and the area tag, on every process. nextest runs each
//! test in its own process, so every test initializes PETSc once. `parallel_on_2_processes` and
//! `parallel_on_3_processes` run some of them again under `mpiexec`.
//!
//! The maps are test Zarr arrays over `unit_square.msh` (see `common`), or vertex maps: the P1
//! fields of functions at the vertices of each level (the generated zonation of lobules).

mod common;

use common::{ORIGIN, PIXEL, PIXELS, Scratch, ceed, read_maps, unit_cube, unit_square};
use contracts::{Coefficient, MeshSource, Scene, Table};
use lobules::Lobules;
use maps::{MapRef, Maps, VertexMap};
use mesh::Mesh;
use pde::{Discretization, PdeError, coefficient_values};
use petsc::{Comm, Petsc};

fn table(map: &str, points: &[[f64; 2]]) -> Coefficient {
    Coefficient::Table(Table {
        map: map.to_string(),
        points: points.to_vec(),
    })
}

#[test]
fn table_over_map_at_points() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let disc = Discretization::new(&mesh, 1, &ceed(), 1).unwrap();
    let scratch = Scratch::new("table_over_map_at_points");
    let maps = read_maps(
        &[scratch.map("position", PIXELS, |[x, y]| x + 2.0 * y)],
        &mesh,
    );
    let c = table("position", &[[0.0, 1.0], [3.0, 4.0]]);
    let values = coefficient_values(&disc, &c, &maps).unwrap();
    assert_eq!(values.len(), disc.num_quadrature_points());
    assert!(!values.is_empty());
    let Ok(MapRef::Raster(map)) = maps.get("position") else {
        panic!("position is not a raster");
    };
    for (&v, &x) in values.iter().zip(disc.quadrature_points()) {
        assert_eq!(v, c.eval(map.sample([x[0], x[1]]).unwrap()), "at {x:?}");
        // x + 2 y in [0, 3]: the table is 1 + x + 2 y there.
        assert!(
            (v - (1.0 + x[0] + 2.0 * x[1])).abs() < 1e-12,
            "at {x:?}: {v}"
        );
    }
    // A constant needs no map.
    let constant = coefficient_values(&disc, &Coefficient::Constant(2.5), &Maps::default());
    let constant = constant.unwrap();
    assert_eq!(constant.len(), disc.num_quadrature_points());
    assert!(constant.iter().all(|&v| v == 2.5));
}

#[test]
fn values_beyond_table_hold_end_values() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let disc = Discretization::new(&mesh, 1, &ceed(), 1).unwrap();
    let scratch = Scratch::new("values_beyond_table_hold_end_values");
    let maps = read_maps(
        &[scratch.map("position", PIXELS, |[x, y]| x + 2.0 * y)],
        &mesh,
    );
    // x + 2 y runs over [0, 3]: below 0.5 and above 1 the end values hold.
    let c = table("position", &[[0.5, 1.0], [1.0, 2.0]]);
    let values = coefficient_values(&disc, &c, &maps).unwrap();
    let (mut below, mut above) = (0, 0);
    for (&v, &[x, y, _]) in values.iter().zip(disc.quadrature_points()) {
        let s = x + 2.0 * y;
        if s < 0.5 - 1e-9 {
            assert_eq!(v, 1.0, "at ({x}, {y})");
            below += 1;
        } else if s > 1.0 + 1e-9 {
            assert_eq!(v, 2.0, "at ({x}, {y})");
            above += 1;
        } else {
            assert!(
                (v - (1.0 + 2.0 * (s - 0.5))).abs() < 1e-12,
                "at ({x}, {y}): {v}"
            );
        }
    }
    let comm = p.comm();
    assert!(comm.sum_int(below).unwrap() > 0);
    assert!(comm.sum_int(above).unwrap() > 0);
}

/// The columns of a map over x in [-0.05, 0.5]: the left half of the unit square.
const LEFT_HALF: usize = 56;

/// The point a map error names: `(x, y)` after "point ".
fn named_point(message: &str) -> [f64; 2] {
    let start = message.find("point (").expect("a point") + "point (".len();
    let end = start + message[start..].find(')').unwrap();
    let xy: Vec<f64> = message[start..end]
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect();
    [xy[0], xy[1]]
}

#[test]
fn map_error_names_map_point_and_tag() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 0);
    let disc = Discretization::new(&mesh, 0, &ceed(), 1).unwrap();
    let scratch = Scratch::new("map_error_names_map_point_and_tag");
    let maps = read_maps(&[scratch.map("position", LEFT_HALF, |[x, _]| x)], &mesh);
    let e = coefficient_values(&disc, &table("position", &[[0.0, 1.0], [1.0, 2.0]]), &maps)
        .unwrap_err();
    let PdeError::Map { message } = &e else {
        panic!("expected a map error, got {e}");
    };
    println!("{message}");
    assert!(message.contains("'position'"), "{message}");
    assert!(message.contains("outside"), "{message}");
    assert!(message.contains("area tag 'domain'"), "{message}");
    // A point of the right half, where the map has no data.
    let [x, y] = named_point(message);
    assert!(
        x > 0.5 && (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y),
        "{message}"
    );
    // And how many points fail: those right of x = 0.5, at least one per cell there.
    assert!(message.contains("quadrature points"), "{message}");
    assert_eq!(e.to_string(), *message);
}

#[test]
fn no_value_pixel_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 0);
    let disc = Discretization::new(&mesh, 0, &ceed(), 1).unwrap();
    let scratch = Scratch::new("no_value_pixel_is_error");
    // NaN right of x = 0.5.
    let spec = scratch.map(
        "position",
        PIXELS,
        |[x, _]| if x > 0.5 { f64::NAN } else { x },
    );
    let maps = read_maps(&[spec], &mesh);
    let e = coefficient_values(&disc, &table("position", &[[0.0, 1.0], [1.0, 2.0]]), &maps)
        .unwrap_err();
    let PdeError::Map { message } = &e else {
        panic!("expected a map error, got {e}");
    };
    println!("{message}");
    assert!(message.contains("'position'"), "{message}");
    assert!(message.contains("no-value"), "{message}");
    assert!(message.contains("area tag 'domain'"), "{message}");
    let [x, _] = named_point(message);
    assert!(x > 0.49, "{message}");
}

/// The rows and columns of a map from the origin which covers the points of `disc` on process 0
/// and not all of the others: the left half of the unit square on one process; on several, the
/// unit square up to the largest x (or else y) of the points of process 0, if that is less than
/// 0.9. Collective.
fn shape_of_process_0(comm: &Comm, disc: &Discretization) -> [usize; 2] {
    if comm.size() == 1 {
        return [PIXELS, LEFT_HALF];
    }
    // The largest coordinates of the points of process 0, on every process.
    let largest = |axis: usize| {
        let local = disc
            .quadrature_points()
            .iter()
            .map(|x| x[axis])
            .fold(f64::NEG_INFINITY, f64::max);
        comm.sum_real(if comm.rank() == 0 { local } else { 0.0 })
            .unwrap()
    };
    // The pixels from the origin to the first centre at or beyond `end`.
    let pixels = |end: f64| ((end - ORIGIN) / PIXEL).ceil() as usize + 1;
    let [x, y] = [largest(0), largest(1)];
    if x < 0.9 {
        [PIXELS, pixels(x)]
    } else if y < 0.9 {
        [pixels(y), PIXELS]
    } else {
        panic!("the points of process 0 reach ({x}, {y})")
    }
}

/// The number of points of `disc` outside a map of `rows` and `cols` from the origin.
fn points_outside(disc: &Discretization, [rows, cols]: [usize; 2]) -> i32 {
    let end = |n: usize| ORIGIN + (n - 1) as f64 * PIXEL;
    disc.quadrature_points()
        .iter()
        .filter(|&&[x, y, _]| x > end(cols) || y > end(rows))
        .count() as i32
}

/// `x` is the same on every process of `comm`.
fn same_everywhere(comm: &Comm, x: i32) -> bool {
    comm.max_int(x).unwrap() == x && -comm.max_int(-x).unwrap() == x
}

#[test]
fn map_error_on_one_process_is_error_on_all() {
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let mesh = unit_square(&p, 1);
    let disc = Discretization::new(&mesh, 1, &ceed(), 1).unwrap();
    let scratch = Scratch::new("map_error_on_one_process_is_error_on_all");
    let [rows, cols] = shape_of_process_0(&comm, &disc);
    let maps = read_maps(
        &[scratch.map_of_shape("position", rows, cols, |[x, _]| x)],
        &mesh,
    );
    let failing = points_outside(&disc, [rows, cols]);
    println!(
        "process {} of {}: {failing} of {} points outside the map of {rows} x {cols} pixels",
        comm.rank(),
        comm.size(),
        disc.num_quadrature_points()
    );
    // Some processes have points outside the map, and process 0 has none: it learns of the
    // error from the others.
    assert!(comm.sum_int(failing).unwrap() > 0);
    if comm.size() > 1 && comm.rank() == 0 {
        assert_eq!(failing, 0);
    }
    let e = coefficient_values(&disc, &table("position", &[[0.0, 1.0], [1.0, 2.0]]), &maps)
        .unwrap_err();
    let PdeError::Map { message } = &e else {
        panic!("expected a map error, got {e}");
    };
    println!("{message}");
    assert!(message.contains("'position'"), "{message}");
    assert!(message.contains("area tag 'domain'"), "{message}");
    // The same message on every process, with the count of all of them.
    assert!(same_everywhere(&comm, message.len() as i32), "{message}");
    let checksum = message.bytes().map(i32::from).sum::<i32>();
    assert!(same_everywhere(&comm, checksum), "{message}");
    let total = comm.sum_int(failing).unwrap();
    assert!(
        message.contains(&format!("{total} quadrature points")),
        "{message}"
    );
}

/// The values of `f` at the nodes of `disc` (its vertices).
fn nodal(disc: &Discretization, f: impl Fn([f64; 3]) -> f64) -> Vec<f64> {
    disc.node_coordinates().iter().map(|&x| f(x)).collect()
}

/// The local dof indices (into `node_coordinates`) of the three vertices of each local cell of
/// `disc`, from its DM.
fn cell_vertices(disc: &Discretization) -> Vec<[usize; 3]> {
    let dm = disc.dm();
    let vertices = dm.depth_stratum(0).unwrap();
    dm.height_stratum(0)
        .unwrap()
        .map(|cell| {
            let nodes: Vec<usize> = dm
                .closure(cell)
                .unwrap()
                .into_iter()
                .filter(|v| vertices.contains(v))
                .map(|v| dm.local_dofs(v).unwrap().start)
                .collect();
            nodes.try_into().unwrap()
        })
        .collect()
}

/// The P1 field of an affine function is the function, at every quadrature point, and its
/// gradient the function's.
#[test]
fn p1_of_an_affine_function_is_exact() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let disc = Discretization::new(&mesh, 1, &ceed(), 1).unwrap();
    let f = |[x, y, _]: [f64; 3]| 0.25 + 0.5 * x - 0.75 * y;
    let nodal = nodal(&disc, f);
    let values = disc.p1_values(&nodal);
    let gradients = disc.p1_gradients(&nodal);
    let points = disc.quadrature_points();
    assert!(!points.is_empty());
    assert_eq!(
        (values.len(), gradients.len()),
        (points.len(), points.len())
    );
    for ((&v, g), &x) in values.iter().zip(&gradients).zip(points) {
        assert!((v - f(x)).abs() <= 1e-12, "at {x:?}: {v} against {}", f(x));
        assert!(
            (g[0] - 0.5).abs() <= 1e-12 && (g[1] + 0.75).abs() <= 1e-12,
            "at {x:?}: {g:?}"
        );
    }
}

/// The P1 field of `x y` is the linear interpolant of its vertex values in each cell (by the
/// barycentric coordinates of the point), its gradient the gradient of that linear function.
#[test]
fn p1_values_are_the_linear_interpolant() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let disc = Discretization::new(&mesh, 1, &ceed(), 1).unwrap();
    let f = |[x, y, _]: [f64; 3]| x * y;
    let nodal = nodal(&disc, f);
    let values = disc.p1_values(&nodal);
    let gradients = disc.p1_gradients(&nodal);
    let (points, nodes) = (disc.quadrature_points(), disc.node_coordinates());
    let cells = cell_vertices(&disc);
    let q = points.len() / cells.len();
    assert_eq!(q * cells.len(), points.len());
    for (e, &[a, b, c]) in cells.iter().enumerate() {
        let [va, vb, vc] = [nodes[a], nodes[b], nodes[c]];
        let det = (vb[0] - va[0]) * (vc[1] - va[1]) - (vc[0] - va[0]) * (vb[1] - va[1]);
        // The linear function of the vertex values: f(va) + g . (x - va).
        let (da, db, dc) = (nodal[a], nodal[b] - nodal[a], nodal[c] - nodal[a]);
        let g = [
            (db * (vc[1] - va[1]) - dc * (vb[1] - va[1])) / det,
            (dc * (vb[0] - va[0]) - db * (vc[0] - va[0])) / det,
        ];
        for k in e * q..(e + 1) * q {
            let x = points[k];
            let lb = ((x[0] - va[0]) * (vc[1] - va[1]) - (vc[0] - va[0]) * (x[1] - va[1])) / det;
            let lc = ((vb[0] - va[0]) * (x[1] - va[1]) - (x[0] - va[0]) * (vb[1] - va[1])) / det;
            let la = 1.0 - lb - lc;
            assert!(
                [la, lb, lc].iter().all(|&l| l > -1e-12),
                "point {x:?} outside its cell"
            );
            let expected = la * nodal[a] + lb * nodal[b] + lc * nodal[c];
            assert!(
                (values[k] - expected).abs() <= 1e-12,
                "at {x:?}: {} against {expected}",
                values[k]
            );
            let linear = da + g[0] * (x[0] - va[0]) + g[1] * (x[1] - va[1]);
            assert!((values[k] - linear).abs() <= 1e-12, "at {x:?}");
            for axis in 0..2 {
                assert!(
                    (gradients[k][axis] - g[axis]).abs() <= 1e-12,
                    "at {x:?}: {:?} against {g:?}",
                    gradients[k]
                );
            }
        }
    }
}

/// A table over a vertex map is the table of its P1 field at the quadrature points.
#[test]
fn table_of_a_vertex_map_reads_the_p1_field() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_square(&p, 1);
    let disc = Discretization::new(&mesh, 1, &ceed(), 1).unwrap();
    let mut maps = Maps::default();
    maps.insert_vertices(VertexMap::new("xy", |x| x[0] * x[1]));
    let c = table("xy", &[[0.0, 0.0], [1.0, 1.0]]);
    let values = coefficient_values(&disc, &c, &maps).unwrap();
    let expected = disc.p1_values(&nodal(&disc, |[x, y, _]| x * y));
    assert_eq!(values.len(), expected.len());
    for (v, e) in values.iter().zip(&expected) {
        assert_eq!(v.to_bits(), e.to_bits());
    }
}

/// The generated zonation of the lobule scene, as the P1 field of its exact values at the
/// vertices of each level, is in [0, 1] at every quadrature point, and its gradient finite.
#[test]
fn zonation_is_bounded_on_every_level() {
    let p = Petsc::init(&[]).unwrap();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies/lobules/scene.json");
    let scene = Scene::load(path).unwrap();
    let MeshSource::Lobules(spec) = &scene.mesh else {
        panic!("not lobules: {:?}", scene.mesh)
    };
    let lobules = Lobules::new(spec).unwrap();
    let mesh = Mesh::load(&p, &scene, 2, &mut |_| {}).unwrap();
    assert_eq!(mesh.levels().len(), 3);
    let ceed = ceed();
    for level in 0..mesh.levels().len() {
        let disc = Discretization::new(&mesh, level, &ceed, 1).unwrap();
        let nodal = nodal(&disc, |[x, y, _]| lobules.position([x, y]));
        let values = disc.p1_values(&nodal);
        let gradients = disc.p1_gradients(&nodal);
        assert_eq!(values.len(), disc.num_quadrature_points());
        assert!(!values.is_empty(), "level {level}");
        for ((&v, g), x) in values.iter().zip(&gradients).zip(disc.quadrature_points()) {
            assert!(
                v.is_finite() && (0.0..=1.0).contains(&v),
                "level {level} at {x:?}: {v}"
            );
            assert!(
                g.iter().all(|c| c.is_finite()),
                "level {level} at {x:?}: {g:?}"
            );
        }
    }
}

/// A raster is a 2D map: a table over one on tetrahedra is an error naming it, on every process.
#[test]
fn raster_map_on_tetrahedra_is_error() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_cube(&p, 2, 0);
    let disc = Discretization::new(&mesh, 0, &ceed(), 1).unwrap();
    let scratch = Scratch::new("raster_map_on_tetrahedra_is_error");
    let maps = read_maps(&[scratch.map("m", PIXELS, |[x, y]| x + y)], &mesh);
    let e = coefficient_values(&disc, &table("m", &[[0.0, 0.0], [1.0, 1.0]]), &maps).unwrap_err();
    let PdeError::Map { message } = &e else {
        panic!("not a map error: {e}");
    };
    for part in ["'m'", "raster", "3D"] {
        assert!(message.contains(part), "{message}");
    }
}

/// A vertex map on tetrahedra is its P1 field: exact for an affine function, with its gradient.
#[test]
fn vertex_map_on_tetrahedra_is_its_p1_field() {
    let p = Petsc::init(&[]).unwrap();
    let mesh = unit_cube(&p, 2, 1);
    let disc = Discretization::new(&mesh, 1, &ceed(), 1).unwrap();
    let f = |x: &[f64]| 0.5 * x[0] - 0.25 * x[1] + 2.0 * x[2];
    let mut maps = Maps::default();
    maps.insert_vertices(VertexMap::new("affine", f));
    let c = table("affine", &[[-10.0, -10.0], [10.0, 10.0]]);
    let values = coefficient_values(&disc, &c, &maps).unwrap();
    assert_eq!(values.len(), disc.num_quadrature_points());
    for (v, x) in values.iter().zip(disc.quadrature_points()) {
        assert!((v - f(x)).abs() < 1e-13, "at {x:?}: {v}");
    }
    let nodal: Vec<f64> = disc.node_coordinates().iter().map(|x| f(x)).collect();
    for g in disc.p1_gradients(&nodal) {
        let error = (0..3)
            .map(|i| (g[i] - [0.5, -0.25, 2.0][i]).abs())
            .fold(0.0, f64::max);
        assert!(error < 1e-13, "{g:?}");
    }
}

/// The tests `parallel_on_*_processes` run on several processes: tables at the points of each
/// process, and map errors found on some processes only.
const PARALLEL_TESTS: [&str; 9] = [
    "mpi_world_has_the_expected_size",
    "table_over_map_at_points",
    "values_beyond_table_hold_end_values",
    "map_error_names_map_point_and_tag",
    "no_value_pixel_is_error",
    "map_error_on_one_process_is_error_on_all",
    "p1_values_are_the_linear_interpolant",
    "table_of_a_vertex_map_reads_the_p1_field",
    "raster_map_on_tetrahedra_is_error",
];

#[test]
fn mpi_world_has_the_expected_size() {
    let p = Petsc::init(&[]).unwrap();
    assert_eq!(p.comm().size(), test_support::ranks());
}

#[test]
fn parallel_on_2_processes() {
    test_support::parallel(2, &PARALLEL_TESTS);
}

#[test]
fn parallel_on_3_processes() {
    test_support::parallel(3, &PARALLEL_TESTS);
}
