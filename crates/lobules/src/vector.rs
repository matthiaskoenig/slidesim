//! The vectors of 3D points, shared by the curves and the tetrahedral meshes of the mesher: an
//! internal helper of the lobules and the mesher, not for other crates.

/// A point or a vector of 3D space, in um.
pub type P3 = [f64; 3];

/// The difference `a - b`.
pub fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The dot product of `a` and `b`.
pub fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The Euclidean norm of `a`.
pub fn norm(a: P3) -> f64 {
    dot(a, a).sqrt()
}

/// The cross product `a x b`.
pub fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
