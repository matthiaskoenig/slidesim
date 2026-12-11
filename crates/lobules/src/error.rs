//! Why a [`LobuleSpec`](contracts::LobuleSpec) or a set of points gives no lobules or no curve;
//! coordinates are in um.

/// Why a [`LobuleSpec`](contracts::LobuleSpec) gives no [`Lobules`](crate::Lobules) or
/// [`Lobules3d`](crate::Lobules3d), or points give no [`Curve`](crate::Curve).
#[derive(Debug, thiserror::Error)]
pub enum LobuleError {
    /// Two holes overlap or touch: the walls of tags `a` and `b`, the holes centred at `a_at`
    /// and `b_at`.
    #[error(
        "the holes of {a:?} at ({}, {}) um and of {b:?} at ({}, {}) um overlap",
        a_at[0], a_at[1], b_at[0], b_at[1]
    )]
    HolesOverlap {
        a: String,
        a_at: [f64; 2],
        b: String,
        b_at: [f64; 2],
    },
    /// A hole (the wall of tag `hole`, centred at `at`) reaches the outer border (tag `border`).
    #[error(
        "the hole of {hole:?} at ({}, {}) um reaches the outer border {border:?}",
        at[0], at[1]
    )]
    HoleReachesBorder {
        hole: String,
        at: [f64; 2],
        border: String,
    },
    /// The walls of two vessels of [`Lobules3d`](crate::Lobules3d) (of tags `a` and `b`) closer
    /// than `2 wall_um` (`required_um`): `clearance_um` apart at the nearest points `a_at` and
    /// `b_at` of their axes, whose z is the height. A `clearance_um` of at least `required_um` is
    /// a search which stopped at its limit of splits before it proved the clearance, which the
    /// message says.
    #[error(
        "the walls of {a:?} at ({}, {}, {}) um and {b:?} at ({}, {}, {}) um are {}",
        a_at[0], a_at[1], a_at[2], b_at[0], b_at[1], b_at[2],
        shortfall("apart", *clearance_um, *required_um)
    )]
    VesselsTooClose {
        a: String,
        a_at: [f64; 3],
        b: String,
        b_at: [f64; 3],
        clearance_um: f64,
        required_um: f64,
    },
    /// The axis of a vessel of [`Lobules3d`](crate::Lobules3d) (of tag `vessel`) bends more
    /// tightly than its tube allows: its radius of curvature `radius_um` at the point `at` (whose
    /// z is the height) is less than the tube's radius plus `2 wall_um` (`required_um`), so the
    /// tube's inner wall folds or comes closer than `2 wall_um` to its own centre of curvature. A
    /// `radius_um` of at least `required_um` is a search which stopped at its limit of splits
    /// before it proved the radius, which the message says.
    #[error(
        "the axis of {vessel:?} at ({}, {}, {}) um bends with a radius of curvature of {}",
        at[0], at[1], at[2], bend(*radius_um, *required_um)
    )]
    VesselBendsTooTightly {
        vessel: String,
        at: [f64; 3],
        radius_um: f64,
        required_um: f64,
    },
    /// The wall of a central vein or an interior portal tract of
    /// [`Lobules3d`](crate::Lobules3d) (of tag `vessel`) closer than `2 wall_um` (`required_um`)
    /// to the lateral border (tag `border`): `clearance_um` from it at the point `at` of its
    /// axis, whose z is the height. A `clearance_um` of at least `required_um` is a search which
    /// stopped at its limit of splits before it proved the clearance, which the message says.
    #[error(
        "the wall of {vessel:?} at ({}, {}, {}) um is {}",
        at[0], at[1], at[2],
        shortfall(&format!("from the lateral border {border:?}"), *clearance_um, *required_um)
    )]
    VesselReachesBorder {
        vessel: String,
        at: [f64; 3],
        border: String,
        clearance_um: f64,
        required_um: f64,
    },
    /// Points which give no [`Curve`](crate::Curve): fewer than 2, not finite, or two
    /// consecutive ones equal.
    #[error("curve: {0}")]
    InvalidCurve(String),
    /// A [`LobuleSpec`](contracts::LobuleSpec) which gives no lobules: a radius which is not
    /// finite and positive, a jitter out of range, tags which are not distinct, ...
    #[error("lobules: {0}")]
    InvalidLobules(String),
    /// A tag of the spec which cannot become a mesh label: a reserved name
    /// ([`contracts::RESERVED_TAGS`]) or an empty one.
    #[error("tag: {0}")]
    InvalidTag(String),
    /// The sizes of the spec give no size field: not `0 < wall_um <= interior_um`, or not finite.
    #[error("size field: {0}")]
    SizeField(String),
}

/// The end of the message of a clearance `clearance` (um) `relation` the other wall or border
/// against the `required` one: less than it, or (a search stopped at its limit of splits, see
/// [`Lobules3d::new`](crate::Lobules3d::new)) not proven to be at least it.
fn shortfall(relation: &str, clearance: f64, required: f64) -> String {
    if clearance < required {
        format!("{clearance:.2} um {relation}, less than 2 wall_um = {required:.2} um")
    } else {
        format!(
            "{clearance:.2} um {relation} at the closest points found, but the search stopped \
             at its limit of 2^20 splits before it proved the clearance of 2 wall_um = \
             {required:.2} um"
        )
    }
}

/// The end of the message of a radius of curvature `radius` (um) against the `required` one (see
/// [`shortfall`]).
fn bend(radius: f64, required: f64) -> String {
    if radius < required {
        format!("{radius:.2} um, less than its radius plus 2 wall_um = {required:.2} um")
    } else {
        format!(
            "{radius:.2} um at the tightest point found, but the search stopped at its limit of \
             2^20 splits before it proved a radius of at least its radius plus 2 wall_um = \
             {required:.2} um"
        )
    }
}
