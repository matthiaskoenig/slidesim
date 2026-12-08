use voxel::{Grid, VoxelError};

/// A box of 4 x 3 x 2 voxels of 100 um.
fn grid() -> Grid {
    Grid::new([[0.0, 0.0, 0.0], [400.0, 300.0, 200.0]], 100.0).unwrap()
}

#[test]
fn index_and_ijk_are_inverse_with_x_fastest() {
    let grid = grid();
    assert_eq!(grid.dims, [4, 3, 2]);
    assert_eq!(grid.len(), 24);
    let [i, j, k] = [1, 2, 1];
    assert_eq!(grid.index([i, j, k]), i + 4 * (j + 3 * k));
    assert_eq!(grid.index([1, 0, 0]), 1, "x is the fastest index");
    for index in 0..grid.len() {
        assert_eq!(grid.index(grid.ijk(index)), index);
    }
}

#[test]
fn centre_of_a_voxel_is_its_middle() {
    let grid = grid();
    assert_eq!(grid.centre_um([0, 0, 0]), [50.0, 50.0, 50.0]);
    assert_eq!(grid.centre_um([3, 2, 1]), [350.0, 250.0, 150.0]);
    assert_eq!(grid.voxel_volume_um3(), 1e6);
}

#[test]
fn bounds_not_a_multiple_of_the_voxel_size_are_refused() {
    let error = Grid::new([[0.0, 0.0, 0.0], [250.0, 300.0, 200.0]], 100.0).unwrap_err();
    let VoxelError::Grid(message) = error else {
        panic!("not a grid error: {error:?}")
    };
    assert!(message.contains("250"), "{message}");
    assert!(message.contains("100"), "{message}");
}

#[test]
fn a_point_on_the_upper_face_is_outside() {
    let grid = grid();
    assert_eq!(grid.voxel_of([400.0, 0.0, 0.0]), None);
    assert_eq!(grid.voxel_of([399.9, 0.0, 0.0]), Some([3, 0, 0]));
    // The lower faces belong to the box, and anything below them does not.
    assert_eq!(grid.voxel_of([0.0, 0.0, 0.0]), Some([0, 0, 0]));
    assert_eq!(grid.voxel_of([-0.1, 0.0, 0.0]), None);
    assert_eq!(grid.voxel_of([f64::NAN, 0.0, 0.0]), None);
}

#[test]
fn bounds_offset_from_the_origin_place_the_voxels_from_the_lower_corner() {
    let grid = Grid::new([[-200.0, 1000.0, 0.0], [200.0, 1300.0, 100.0]], 100.0).unwrap();
    assert_eq!(grid.dims, [4, 3, 1]);
    assert_eq!(grid.centre_um([0, 0, 0]), [-150.0, 1050.0, 50.0]);
    assert_eq!(grid.voxel_of([-150.0, 1050.0, 50.0]), Some([0, 0, 0]));
}

#[test]
fn a_voxel_size_that_is_not_positive_or_an_empty_box_is_refused() {
    for voxel_um in [0.0, -100.0, f64::NAN, f64::INFINITY] {
        let error = Grid::new([[0.0; 3], [400.0, 300.0, 200.0]], voxel_um).unwrap_err();
        assert!(
            matches!(error, VoxelError::Grid(_)),
            "{voxel_um}: {error:?}"
        );
    }
    let error = Grid::new([[0.0; 3], [400.0, 0.0, 200.0]], 100.0).unwrap_err();
    let VoxelError::Grid(message) = error else {
        panic!("not a grid error: {error:?}")
    };
    assert!(message.contains('y'), "{message}");
}

#[test]
fn grid_indices_pass_32_bits() {
    // 200000 x 200000 x 1 voxels of 20 um, 4e10 in all, and no array of them.
    let grid = Grid::new([[0.0, 0.0, 0.0], [4e6, 4e6, 20.0]], 20.0).unwrap();
    assert_eq!(grid.dims, [200_000, 200_000, 1]);
    assert_eq!(grid.len(), 40_000_000_000);
    let last = 40_000_000_000 - 1;
    assert!(last as u64 > u64::from(u32::MAX));
    assert_eq!(grid.ijk(last), [199_999, 199_999, 0]);
    assert_eq!(grid.index(grid.ijk(last)), last);
    // A voxel past 2^32 away from the corners.
    let ijk = [12_345, 30_000, 0];
    let index = grid.index(ijk);
    assert_eq!(index, 12_345 + 200_000 * 30_000);
    assert!(index as u64 > u64::from(u32::MAX));
    assert_eq!(grid.ijk(index), ijk);
}
