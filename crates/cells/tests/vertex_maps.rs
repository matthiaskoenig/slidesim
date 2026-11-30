//! Tests of the parameters of the cells from vertex maps (the generated zonation of lobules):
//! the mean over a cell's tissue of the P1 field of the map's values at the vertices. nextest
//! runs each test in its own process, so every test initializes PETSc once.

mod common;

use cells::CellSetup;
use common::{ceed, finest, linear_spec, mesh, parameter, table};
use contracts::Coefficient;
use maps::{Maps, VertexMap};
use petsc::Petsc;

/// A parameter of a table over the vertex map `2 + x` on the cells of the area `tissue` of
/// `two_areas.msh` (whole coarse elements): the P1 field of an affine map is the map, so each
/// cell's value is `2 + x` at the centroid of its tissue (the weighted quadrature mean, which
/// `CellSetup::centroids` is for a cell whose element is all tissue).
#[test]
fn cell_parameter_of_a_vertex_map_is_its_p1_mean() {
    common::c_cache();
    let p = Petsc::init(&[]).unwrap();
    let mesh = mesh(&p, "two_areas.msh", 1);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let mut maps = Maps::default();
    maps.insert_vertices(VertexMap::new("lin", |x| 2.0 + x[0]));
    let spec = linear_spec(vec![parameter(
        "k",
        table("lin", &[[0.0, 0.0], [1000.0, 1000.0]]),
    )]);
    let setup = CellSetup::new(&fine, &mesh, &spec, &maps, &Coefficient::Constant(0.2)).unwrap();
    let total = p
        .comm()
        .sum_int(setup.cells.len().try_into().unwrap())
        .unwrap();
    assert!(total > 0);
    for (i, parameters) in setup.parameters.iter().enumerate() {
        let k = parameters.iter().find(|(id, _)| id == "k").unwrap().1;
        let expected = 2.0 + setup.centroids[i][0];
        assert!(
            (k - expected).abs() <= 1e-12 * expected,
            "cell {}: {k} against {expected}",
            setup.cells[i]
        );
    }
}

/// A parameter over the vertex map `x y` on an unrefined mesh, where a cell is one element: the
/// weighted mean over the element of the P1 field of the values at the vertices, which is not
/// the mean of `x y` itself (the P1 field of a quadratic differs from it inside an element, so
/// a map evaluated at the quadrature points gives other values).
#[test]
fn cell_parameter_of_a_vertex_map_is_the_p1_mean_not_the_pointwise_one() {
    common::c_cache();
    let p = Petsc::init(&[]).unwrap();
    let mesh = mesh(&p, "two_areas.msh", 0);
    assert_eq!(mesh.levels().len(), 1);
    let ceed = ceed();
    let fine = finest(&mesh, &ceed);
    let xy = |x: [f64; 3]| x[0] * x[1];
    let mut maps = Maps::default();
    maps.insert_vertices(VertexMap::new("xy", move |x| xy([x[0], x[1], 0.0])));
    let spec = linear_spec(vec![parameter(
        "k",
        table("xy", &[[0.0, 0.0], [1000.0, 1000.0]]),
    )]);
    let setup = CellSetup::new(&fine, &mesh, &spec, &maps, &Coefficient::Constant(0.2)).unwrap();
    assert!(!setup.cells.is_empty());
    let nodal: Vec<f64> = fine.node_coordinates().iter().map(|&x| xy(x)).collect();
    let values = fine.p1_values(&nodal);
    let weights = fine.quadrature_weights();
    let points = fine.quadrature_points();
    let q = fine.num_quadrature_points() / fine.dm().height_stratum(0).unwrap().len();
    let mut differs = false;
    for (i, parameters) in setup.parameters.iter().enumerate() {
        let k = parameters.iter().find(|(id, _)| id == "k").unwrap().1;
        let range = setup.cells[i] * q..(setup.cells[i] + 1) * q;
        let total: f64 = weights[range.clone()].iter().sum();
        let p1: f64 = range.clone().map(|j| weights[j] * values[j]).sum::<f64>() / total;
        let exact: f64 = range.map(|j| weights[j] * xy(points[j])).sum::<f64>() / total;
        assert!(
            (k - p1).abs() <= 1e-12 * p1.abs().max(1.0),
            "cell {}: {k} against {p1}",
            setup.cells[i]
        );
        differs |= (p1 - exact).abs() > 1e-6 * exact.abs();
    }
    assert!(
        differs,
        "x y must tell the P1 field from the pointwise values"
    );
}
