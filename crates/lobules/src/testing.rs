//! What the tests of the lobules and of the mesher share (not for other code): the spec of 3D
//! lobules and the distance of two points.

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

/// The distance in um between the points `a` and `b`.
pub fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}
