//! The geometry of a P1 simplex (a triangle or a tetrahedron) from its vertices: the gradients of
//! its barycentric coordinates and of a P1 field on it, its measure and the outward normals of
//! its facets.
//!
//! By cofactor closed forms, the only place besides the QFunctions where the dimension decides
//! the formulas: the inverse of the Jacobian `J = [x_1 - x_0, ..., x_dim - x_0]` (the edges from
//! the first vertex as columns) is its adjugate over its determinant, as `SetupGeometry2D` and
//! `SetupGeometry3D` of `qfunctions/geometry.h` compute it; the normal of a facet is its rotated
//! edge in 2D and half the cross product of two of its edges in 3D. In 2D these are the formulas
//! of the triangles before the 3D code path, so the 2D values keep their bits.

/// A simplex of dimension `dim` (2 or 3) by its vertices.
///
/// Points and vectors are `[f64; 3]`; in 2D the third coordinate is not read and is zero in what
/// it gives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Simplex {
    dim: usize,
    /// The vertices, the first `dim + 1`.
    x: [[f64; 3]; 4],
    /// The adjugate of `J`, `adjugate[j][c] = det J (J^-1)_jc`: row `j` over `det J` is the
    /// gradient of the barycentric coordinate of vertex `j + 1`.
    adjugate: [[f64; 3]; 3],
    /// `det J`, positive for a positively oriented simplex.
    det: f64,
}

impl Simplex {
    /// The simplex of the `dim + 1` vertices `vertices` (`dim = vertices.len() - 1`). A
    /// degenerate simplex has gradients which are not finite.
    ///
    /// Panics unless there are 3 or 4 vertices.
    pub(crate) fn new(vertices: &[[f64; 3]]) -> Simplex {
        let dim = vertices.len() - 1;
        assert!(
            dim == 2 || dim == 3,
            "a simplex of {} vertices",
            vertices.len()
        );
        let mut x = [[0.0; 3]; 4];
        x[..=dim].copy_from_slice(vertices);
        // The edges from the first vertex, e[k][c] = (x_(k+1) - x_0)_c: column k of J.
        let edge = |k: usize| [0, 1, 2].map(|c| x[k + 1][c] - x[0][c]);
        let mut adjugate = [[0.0; 3]; 3];
        let det;
        if dim == 2 {
            let (e1, e2) = (edge(0), edge(1));
            det = e1[0] * e2[1] - e1[1] * e2[0];
            adjugate[0] = [e2[1], -e2[0], 0.0];
            adjugate[1] = [-e1[1], e1[0], 0.0];
        } else {
            // a_cj = J[c][j] = e_j[c], as in SetupGeometry3D.
            let e = [edge(0), edge(1), edge(2)];
            let a = |c: usize, j: usize| e[j][c];
            let (a00, a01, a02) = (a(0, 0), a(0, 1), a(0, 2));
            let (a10, a11, a12) = (a(1, 0), a(1, 1), a(1, 2));
            let (a20, a21, a22) = (a(2, 0), a(2, 1), a(2, 2));
            let c00 = a11 * a22 - a12 * a21;
            let c10 = a02 * a21 - a01 * a22;
            let c20 = a01 * a12 - a02 * a11;
            det = a00 * c00 + a10 * c10 + a20 * c20;
            adjugate[0] = [c00, c10, c20];
            adjugate[1] = [
                a12 * a20 - a10 * a22,
                a00 * a22 - a02 * a20,
                a02 * a10 - a00 * a12,
            ];
            adjugate[2] = [
                a10 * a21 - a11 * a20,
                a01 * a20 - a00 * a21,
                a00 * a11 - a01 * a10,
            ];
        }
        Simplex {
            dim,
            x,
            adjugate,
            det,
        }
    }

    /// The gradient of the barycentric coordinate of vertex `i` (the P1 function of the vertex),
    /// constant on the simplex.
    #[cfg_attr(not(test), expect(dead_code, reason = "for the flux on tetrahedra"))]
    pub(crate) fn gradient(&self, i: usize) -> [f64; 3] {
        if i > 0 {
            return self.adjugate[i - 1].map(|a| a / self.det);
        }
        // The coordinates add up to 1: the gradients to zero.
        let mut g = [0.0; 3];
        for row in &self.adjugate[..self.dim] {
            for (g, a) in g.iter_mut().zip(row) {
                *g -= a;
            }
        }
        g.map(|g| g / self.det)
    }

    /// The gradient of the P1 field of the values `values` at the vertices (one per vertex, in
    /// their order): `J^-T (u_1 - u_0, ..., u_dim - u_0)`, the adjugate applied before the
    /// division by the determinant.
    pub(crate) fn field_gradient(&self, values: &[f64]) -> [f64; 3] {
        let mut d = [0.0; 3];
        for (d, v) in d.iter_mut().zip(&values[1..=self.dim]) {
            *d = v - values[0];
        }
        let mut g = [0.0; 3];
        for (c, g) in g.iter_mut().enumerate().take(self.dim) {
            // From the first term on, not from 0: no sign of a zero changes.
            let sum = (1..self.dim).fold(self.adjugate[0][c] * d[0], |s, j| {
                s + self.adjugate[j][c] * d[j]
            });
            *g = sum / self.det;
        }
        g
    }

    /// The measure: the area of a triangle, the volume of a tetrahedron (`|det J| / dim!`).
    #[cfg_attr(not(test), expect(dead_code, reason = "for the flux on tetrahedra"))]
    pub(crate) fn measure(&self) -> f64 {
        let factorial = if self.dim == 3 { 6.0 } else { 2.0 };
        self.det.abs() / factorial
    }

    /// The outward normal of the facet opposite vertex `i`, of the measure of the facet (the
    /// length of an edge, the area of a triangle; `-dim * measure * gradient(i)`): from the other
    /// vertices `a, b (, c)` in their order, `b - a` turned by -90 degrees in 2D, `(b - a) x
    /// (c - a) / 2` in 3D, turned away from vertex `i`.
    pub(crate) fn facet_normal(&self, i: usize) -> [f64; 3] {
        let mut facet = (0..=self.dim).filter(|&k| k != i).map(|k| self.x[k]);
        let a = facet.next().expect("a facet has vertices");
        let b = facet.next().expect("a facet has vertices");
        let normal = if self.dim == 2 {
            [b[1] - a[1], a[0] - b[0], 0.0]
        } else {
            let c = facet
                .next()
                .expect("a facet of a tetrahedron has 3 vertices");
            let (u, v) = (
                [0, 1, 2].map(|k| b[k] - a[k]),
                [0, 1, 2].map(|k| c[k] - a[k]),
            );
            [
                0.5 * (u[1] * v[2] - u[2] * v[1]),
                0.5 * (u[2] * v[0] - u[0] * v[2]),
                0.5 * (u[0] * v[1] - u[1] * v[0]),
            ]
        };
        let away: f64 = (0..3).map(|k| normal[k] * (a[k] - self.x[i][k])).sum();
        if away < 0.0 {
            normal.map(|n| -n)
        } else {
            normal
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Simplex;

    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-14)
    }

    /// A right triangle: the gradients of its barycentric coordinates and of a linear field, its
    /// area, and its outward edge normals of the lengths of the edges.
    #[test]
    fn triangle_geometry() {
        let t = Simplex::new(&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        assert!((t.measure() - 1.0).abs() < 1e-15);
        assert!(close(t.gradient(0), [-0.5, -1.0, 0.0]));
        assert!(close(t.gradient(1), [0.5, 0.0, 0.0]));
        assert!(close(t.gradient(2), [0.0, 1.0, 0.0]));
        // 1 + 3 x - 2 y at the vertices.
        assert!(close(t.field_gradient(&[1.0, 7.0, -1.0]), [3.0, -2.0, 0.0]));
        // Opposite vertex 1, the edge x = 0 of length 1, outward -x.
        assert!(close(t.facet_normal(1), [-1.0, 0.0, 0.0]));
        assert!(close(t.facet_normal(2), [0.0, -2.0, 0.0]));
        assert!(close(t.facet_normal(0), [1.0, 2.0, 0.0]));
    }

    /// A tetrahedron of the order of its vertices negatively oriented: the measure positive, the
    /// gradients of a linear field exact, the normals outward, of the areas of the faces, and
    /// `-dim * measure * gradient(i)`.
    #[test]
    fn tetrahedron_geometry() {
        let corners = [
            [0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
        ];
        let t = Simplex::new(&corners);
        assert!((t.measure() - 1.0).abs() < 1e-15);
        assert!(close(t.gradient(1), [0.0, 1.0 / 3.0, 0.0]));
        assert!(close(t.gradient(2), [1.0, 0.0, 0.0]));
        assert!(close(t.gradient(3), [0.0, 0.0, 0.5]));
        assert!(close(t.gradient(0), [-1.0, -1.0 / 3.0, -0.5]));
        let f = |[x, y, z]: [f64; 3]| 1.0 + 2.0 * x + 3.0 * y + 4.0 * z;
        assert!(close(t.field_gradient(&corners.map(f)), [2.0, 3.0, 4.0]));
        // Opposite vertex 2, the face x = 0 of area 3, outward -x.
        assert!(close(t.facet_normal(2), [-3.0, 0.0, 0.0]));
        assert!(close(t.facet_normal(3), [0.0, 0.0, -1.5]));
        for i in 0..4 {
            let g = t.gradient(i).map(|g| -3.0 * t.measure() * g);
            assert!(close(t.facet_normal(i), g), "{i}");
        }
        // The normals of a closed surface add up to zero.
        let sum = (0..4).fold([0.0; 3], |s, i| {
            let n = t.facet_normal(i);
            [s[0] + n[0], s[1] + n[1], s[2] + n[2]]
        });
        assert!(close(sum, [0.0; 3]));
    }
}
