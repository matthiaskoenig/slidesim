//! What the test binaries of the 3D meshes share: the spec of the 3D lobules and the prism.

#![allow(dead_code)]

use contracts::LobuleSpec;
pub use lobules::testing::{dist3, spec3};

/// A slab of one lobule for the volume tests, of coarse sizes: R 100 um, `jitter` from `seed`,
/// H 20 um in one interval of the control heights (straight axes, tilted by the jitter), centre
/// 15 um, corner 12 um, wall 8 um, interior 16 um (the wall size 8 um at both kinds of vessel).
pub fn slab_spec(jitter: f64, seed: u64) -> LobuleSpec {
    let mut spec = spec3(100.0, 0, jitter, seed, 20.0, 300.0);
    spec.centre.radius_um = 15.0;
    spec.corner.radius_um = 12.0;
    spec.size.wall_um = 8.0;
    spec.size.interior_um = 16.0;
    spec
}

/// The straight lobule of the volume tests: [`slab_spec`] without jitter.
pub fn prism_spec() -> LobuleSpec {
    slab_spec(0.0, 0)
}

/// The mesh of [`prism_spec`] (the test `straight_lobule_is_a_prism`).
pub fn prism_mesh() -> mesher::TetMesh {
    let spec = prism_spec();
    let lobules = lobules::Lobules3d::new(&spec).unwrap();
    mesher::generate_volume(&mesher::lobule_volume_domain(&lobules, &spec), &mut |_| {})
        .unwrap()
        .0
}
