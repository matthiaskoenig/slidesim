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
