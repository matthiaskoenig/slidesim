//! The porosity field: how much of each tetrahedron of the tissue mesh the lumina the mesh does
//! not carve take up.
//!
//! The radius cutoff leaves the thin vessels out of the geometry, and the tissue mesh then
//! occupies their space. The volume is small - 0.19 % of the block of set 10 at a cutoff of
//! 1300 um - but it is not nothing, and a transport solve with it counted as tissue has that
//! much too much tissue to fill. The field carries it instead: a solver scales the storage of
//! each element by its porosity and the mass balance is right where the geometry is not.

use rstar::AABB;

use crate::geometry::Vessels;

type P3 = [f64; 3];

/// Samples per axis of the regular grid a tetrahedron any unmeshed capsule can reach is sampled
/// on, so 64 samples in it.
///
/// The samples are the centres of the cells of a cube of this many cells per axis, mapped into
/// the tetrahedron by the fold below. The fold preserves volume, so the samples carry equal
/// weight, but it is not injective on a grid whose symmetry planes are the fold's own seams:
/// the 64 cell centres land on 40 distinct points of the tetrahedron, 24 of them twice. It is a
/// deterministic stratified sample all the same, the same on every run, with no random number
/// generator and so nothing to seed, and measured against exact plane cuts it is as accurate as
/// 64 random samples would be.
pub const SAMPLES_PER_AXIS: usize = 4;

/// The barycentric coordinates of the point of the unit tetrahedron that `(u, v, w)` of the unit
/// cube folds onto (Rocchini and Cignoni), which maps the cube onto it six to one and so takes a
/// uniform sample of the cube to a uniform sample of the tetrahedron.
fn fold(mut u: f64, mut v: f64, mut w: f64) -> [f64; 4] {
    if u + v > 1.0 {
        u = 1.0 - u;
        v = 1.0 - v;
    }
    if v + w > 1.0 {
        let t = w;
        w = 1.0 - u - v;
        v = 1.0 - t;
    } else if u + v + w > 1.0 {
        let t = w;
        w = u + v + w - 1.0;
        u = 1.0 - v - t;
    }
    [1.0 - u - v - w, u, v, w]
}

impl Vessels {
    /// The share of each tetrahedron of `tetrahedra` that is **not** inside a lumen the mesh
    /// leaves uncarved, in `[0, 1]`: 1 for a tetrahedron no dropped capsule can reach, which is
    /// almost all of them, and otherwise the share of [`SAMPLES_PER_AXIS`] cubed samples outside
    /// them.
    ///
    /// A sample counts against the tetrahedron only when it is inside a capsule the cutoff
    /// dropped **and** outside the lumen the mesh does carve, the walls and the beads: the part
    /// of a dropped twig that lies inside a wall or a bead is not lost, because the mesh has
    /// already taken that space out of the tissue. This is the same rule as
    /// [`Vessels::unmeshed_volume_um3`], so the two agree.
    ///
    /// Only the tetrahedra whose own box meets the box of some dropped capsule are sampled,
    /// which the index finds: on the example scene that is 34,163 of 649,771.
    pub fn porosity(&self, vertices: &[P3], tetrahedra: &[[u32; 4]]) -> Vec<f64> {
        let n = SAMPLES_PER_AXIS;
        let total = (n * n * n) as f64;
        let mut candidates: Vec<usize> = Vec::new();
        (tetrahedra.iter())
            .map(|cell| {
                let p = cell.map(|v| vertices[v as usize]);
                let mut lo = p[0];
                let mut hi = p[0];
                for point in &p[1..] {
                    for k in 0..3 {
                        lo[k] = lo[k].min(point[k]);
                        hi[k] = hi[k].max(point[k]);
                    }
                }
                candidates.clear();
                candidates.extend(
                    (self.dropped_boxes)
                        .locate_in_envelope_intersecting(AABB::from_corners(lo, hi))
                        .map(|found| found.data),
                );
                if candidates.is_empty() {
                    return 1.0;
                }
                let mut inside = 0usize;
                for i in 0..n {
                    for j in 0..n {
                        for k in 0..n {
                            let cube = [i, j, k].map(|c| (c as f64 + 0.5) / n as f64);
                            let bary = fold(cube[0], cube[1], cube[2]);
                            let x =
                                [0, 1, 2].map(|c| (0..4).map(|v| bary[v] * p[v][c]).sum::<f64>());
                            let lost = (candidates.iter())
                                .any(|&i| self.dropped[i].distance(x) <= 0.0)
                                && !self.contains(x);
                            inside += usize::from(lost);
                        }
                    }
                }
                1.0 - inside as f64 / total
            })
            .collect()
    }
}
