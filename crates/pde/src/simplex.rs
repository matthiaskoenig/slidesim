//! The geometry of a P1 simplex (a triangle or a tetrahedron) from its vertices: the gradients of
//! its barycentric coordinates, its measure and the outward normals of its facets.

/// A simplex of dimension `dim` (2 or 3) by its vertices, with the inverse of its Jacobian.
///
/// Points and vectors are `[f64; 3]`; in 2D the third coordinate is not read and is zero in what
/// it gives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Simplex {
    dim: usize,
    /// The inverse of `J = [x_1 - x_0, ..., x_dim - x_0]` (the edges from the first vertex as
    /// columns), row by row: row `i` is the gradient of the barycentric coordinate of vertex
    /// `i + 1`.
    inverse: [[f64; 3]; 3],
    /// `|det J|`.
    determinant: f64,
}

impl Simplex {
    /// The simplex of the `dim + 1` vertices `vertices` (`dim = vertices.len() - 1`). A
    /// degenerate simplex has gradients and normals which are not finite.
    ///
    /// Panics unless there are 3 or 4 vertices.
    pub(crate) fn new(vertices: &[[f64; 3]]) -> Simplex {
        let dim = vertices.len() - 1;
        assert!(
            dim == 2 || dim == 3,
            "a simplex of {} vertices",
            vertices.len()
        );
        // [J | I], reduced to [I | J^-1] by Gauss-Jordan elimination with partial pivoting.
        let mut a = [[0.0; 6]; 3];
        for (r, row) in a.iter_mut().enumerate().take(dim) {
            for c in 0..dim {
                row[c] = vertices[c + 1][r] - vertices[0][r];
            }
            row[dim + r] = 1.0;
        }
        let mut determinant = 1.0;
        for c in 0..dim {
            let pivot = (c..dim)
                .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
                .expect("a column has rows");
            if pivot != c {
                a.swap(pivot, c);
                determinant = -determinant;
            }
            let p = a[c][c];
            determinant *= p;
            for value in &mut a[c][..2 * dim] {
                *value /= p;
            }
            for r in (0..dim).filter(|&r| r != c) {
                let factor = a[r][c];
                if factor != 0.0 {
                    for k in 0..2 * dim {
                        a[r][k] -= factor * a[c][k];
                    }
                }
            }
        }
        let mut inverse = [[0.0; 3]; 3];
        for (row, reduced) in inverse.iter_mut().zip(&a).take(dim) {
            row[..dim].copy_from_slice(&reduced[dim..2 * dim]);
        }
        Simplex {
            dim,
            inverse,
            determinant: determinant.abs(),
        }
    }

    /// The gradient of the barycentric coordinate of vertex `i` (the P1 function of the vertex),
    /// constant on the simplex.
    pub(crate) fn gradient(&self, i: usize) -> [f64; 3] {
        if i > 0 {
            return self.inverse[i - 1];
        }
        // The coordinates add up to 1: the gradients to zero.
        let mut g = [0.0; 3];
        for row in &self.inverse[..self.dim] {
            for (g, r) in g.iter_mut().zip(row) {
                *g -= r;
            }
        }
        g
    }

    /// The measure: the area of a triangle, the volume of a tetrahedron (`|det J| / dim!`).
    pub(crate) fn measure(&self) -> f64 {
        let factorial = if self.dim == 3 { 6.0 } else { 2.0 };
        self.determinant / factorial
    }

    /// The outward normal of the facet opposite vertex `i`, of the measure of the facet (the
    /// length of an edge, the area of a triangle): `-dim * measure * gradient(i)`.
    pub(crate) fn facet_normal(&self, i: usize) -> [f64; 3] {
        let scale = -(self.dim as f64) * self.measure();
        self.gradient(i).map(|g| scale * g)
    }
}

#[cfg(test)]
mod tests {
    use super::Simplex;

    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-14)
    }

    /// A right triangle: the gradients of its barycentric coordinates, its area, and its outward
    /// edge normals of the lengths of the edges.
    #[test]
    fn triangle_geometry() {
        let t = Simplex::new(&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        assert!((t.measure() - 1.0).abs() < 1e-15);
        assert!(close(t.gradient(0), [-0.5, -1.0, 0.0]));
        assert!(close(t.gradient(1), [0.5, 0.0, 0.0]));
        assert!(close(t.gradient(2), [0.0, 1.0, 0.0]));
        // Opposite vertex 1, the edge x = 0 of length 1, outward -x.
        assert!(close(t.facet_normal(1), [-1.0, 0.0, 0.0]));
        assert!(close(t.facet_normal(2), [0.0, -2.0, 0.0]));
        assert!(close(t.facet_normal(0), [1.0, 2.0, 0.0]));
    }

    /// A tetrahedron of the order of its vertices clockwise (negative det J, a pivot swap): the
    /// measure positive, the normals outward, of the areas of the faces.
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
        // Opposite vertex 2, the face x = 0 of area 3, outward -x.
        assert!(close(t.facet_normal(2), [-3.0, 0.0, 0.0]));
        assert!(close(t.facet_normal(3), [0.0, 0.0, -1.5]));
        // The normals of a closed surface add up to zero.
        let sum = (0..4).fold([0.0; 3], |s, i| {
            let n = t.facet_normal(i);
            [s[0] + n[0], s[1] + n[1], s[2] + n[2]]
        });
        assert!(close(sum, [0.0; 3]));
    }
}
