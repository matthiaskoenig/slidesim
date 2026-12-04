use super::*;
use ceed::DEFAULT_RESOURCE;
use mesher::{GeneratedMesh, TetMesh};
use petsc::Petsc;

#[test]
fn shared_facets_keep_field_labels_and_constraints_independent() {
    let p = Petsc::init(&[]).unwrap();
    let cube = TetMesh::kuhn_box(
        [0.0; 3],
        [1.0; 3],
        [2; 3],
        "domain",
        ["left", "right", "bottom", "top", "front", "back"],
    );
    let generated = (p.comm().rank() == 0).then_some(GeneratedMesh::Tetrahedra(cube));
    let mesh = Mesh::from_generated(&p, generated.as_ref(), 0).unwrap();
    let ceed = Ceed::new(DEFAULT_RESOURCE).unwrap();
    let free = Discretization::new(&mesh, 0, &ceed, 1).unwrap();
    let left = Discretization::with_essential(&mesh, 0, &ceed, 1, &["left"]).unwrap();
    let left_again = Discretization::with_essential(&mesh, 0, &ceed, 1, &["left"]).unwrap();
    assert!(Rc::ptr_eq(&free.shared.geometry, &left.shared.geometry));
    assert_ne!(left.dm().as_raw(), left_again.dm().as_raw());
    assert!(Rc::ptr_eq(
        &left.shared.local_to_global,
        &left_again.shared.local_to_global
    ));
    let identical =
        free.shared.local_to_global.as_slice() == left.shared.local_to_global.as_slice();
    assert_eq!(
        identical,
        Rc::ptr_eq(&free.shared.local_to_global, &left.shared.local_to_global)
    );
    assert_eq!(p.comm().max_int(i32::from(!identical)).unwrap(), 1);

    // Label an exterior side after the geometry was cached. The field reads its live labels.
    let mut dm = free.dm().clone();
    dm.create_label("new_side").unwrap();
    for facet in free.boundary_facets().filter(|f| f.normal[0] > 0.0) {
        dm.set_label_value("new_side", facet.point, 1).unwrap();
    }
    let load = free.boundary_load(&[("new_side", 1.0)]).unwrap();
    let local = load
        .with_array(|values| values.iter().sum::<f64>())
        .unwrap();
    assert!((p.comm().sum_real(local).unwrap() - 1.0).abs() < 1e-13);

    let dm = mesh.levels()[0].as_raw();
    let mut coordinates = std::ptr::null_mut();
    // SAFETY: the live DM lends its local coordinates for this stretch along z.
    unsafe {
        assert_eq!(petsc::sys::DMGetCoordinatesLocal(dm, &mut coordinates), 0);
        assert_eq!(petsc::sys::VecStrideScale(coordinates, 2, 2.0), 0);
        assert_eq!(petsc::sys::DMSetCoordinatesLocal(dm, coordinates), 0);
    }
    let stretched = Discretization::new(&mesh, 0, &ceed, 1).unwrap();
    assert!(!Rc::ptr_eq(
        &free.shared.geometry,
        &stretched.shared.geometry
    ));
    let local_area = |d: &Discretization| d.boundary_facets().map(|f| f.normal[0].max(0.0)).sum();
    assert!((p.comm().sum_real(local_area(&free)).unwrap() - 1.0).abs() < 1e-13);
    assert!((p.comm().sum_real(local_area(&stretched)).unwrap() - 2.0).abs() < 1e-13);
}

#[test]
fn single_cell_facets_on_empty_ranks() {
    let p = Petsc::init(&[]).unwrap();
    let generated = (p.comm().rank() == 0).then(|| {
        GeneratedMesh::Tetrahedra(TetMesh {
            tags: vec![mesher::MeshTag {
                name: "domain".into(),
                dim: 3,
                value: 1,
            }],
            vertices: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            tetrahedra: vec![[0, 1, 2, 3]],
            tetrahedron_tags: vec![0],
            faces: vec![],
            face_tags: vec![],
            cell_fields: vec![],
        })
    });
    let mesh = Mesh::from_generated(&p, generated.as_ref(), 0).unwrap();
    let ceed = Ceed::new(DEFAULT_RESOURCE).unwrap();
    let disc = Discretization::new(&mesh, 0, &ceed, 1).unwrap();
    let second = Discretization::new(&mesh, 0, &ceed, 1).unwrap();
    assert!(Rc::ptr_eq(&disc.shared.geometry, &second.shared.geometry));
    let n = disc.boundary_facets().count();
    assert_eq!(
        n,
        if disc.num_quadrature_points() == 0 {
            0
        } else {
            4
        }
    );
    assert_eq!(p.comm().sum_real(n as f64).unwrap(), 4.0);
}

#[test]
fn facet_geometry_on_multiple_ranks() {
    for ranks in [2, 3] {
        test_support::parallel(
            ranks,
            &[
                "discretization::geometry_tests::shared_facets_keep_field_labels_and_constraints_independent",
                "discretization::geometry_tests::single_cell_facets_on_empty_ranks",
            ],
        );
    }
}
