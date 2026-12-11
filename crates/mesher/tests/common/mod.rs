//! What the test binaries of the 3D meshes share: the spec of the 3D lobules and the prism.

#![allow(dead_code)]

use contracts::{AxialSpec, HoleSpec, LobuleSize, LobuleSpec, ZonationSpec};

/// 3D lobules of radius `radius` um, height `height` um and control heights `spacing` um apart:
/// centre `0.1 radius`, corner `0.08 radius`, wall 5, interior 20; the tags `area`, `centre`,
/// `corner` and `outer`.
pub fn spec3(
    radius: f64,
    rings: u32,
    jitter: f64,
    seed: u64,
    height: f64,
    spacing: f64,
) -> LobuleSpec {
    LobuleSpec {
        lobule_radius_um: radius,
        rings,
        jitter,
        seed,
        centre: HoleSpec {
            radius_um: 0.1 * radius,
            tag: "centre".to_string(),
        },
        corner: HoleSpec {
            radius_um: 0.08 * radius,
            tag: "corner".to_string(),
        },
        outer_tag: "outer".to_string(),
        area_tag: "area".to_string(),
        size: LobuleSize {
            wall_um: 5.0,
            interior_um: 20.0,
        },
        zonation: ZonationSpec {
            map: "zonation".to_string(),
        },
        axial: Some(AxialSpec {
            height_um: height,
            spacing_um: spacing,
        }),
    }
}

pub fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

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
