//! What the test binaries of the 3D lobules share: their spec and seeded points.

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

/// `n` points of the box `[lo, hi]`, uniform from SplitMix64 of `seed`.
pub fn points_in(box_: [[f64; 3]; 2], n: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut state = seed;
    let mut uniform = move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let [lo, hi] = box_;
    (0..n)
        .map(|_| std::array::from_fn(|i| lo[i] + (hi[i] - lo[i]) * uniform()))
        .collect()
}

pub fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// A slab of one lobule for the volume tests, of coarse sizes: R 100 um, `jitter` from `seed`,
/// H 20 um in one interval of the control heights (straight axes, tilted by the jitter), centre
/// 15 um, corner 12 um, wall 8 um, interior 16 um (h_w 7.85 and 6.28 um by the cap 2 pi r / 12).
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
    let lobules = mesher::Lobules3d::new(&spec).unwrap();
    mesher::generate_volume(&lobules.domain(&spec), &mut |_| {})
        .unwrap()
        .0
}
