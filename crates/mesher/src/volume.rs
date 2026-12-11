//! The volume mesher: a domain given by level sets in a box to a tagged tetrahedral mesh.
//!
//! Mmg's level-set mode cuts the P1 interpolant of the level set on the mesh it is given, so that
//! mesh must already be as fine as the walls need. [`generate_volume`] therefore
//!
//! 1. builds a Kuhn grid of the box (each cell into six tetrahedra around its main diagonal, the
//!    same split in every cell): spacing `background_um` in x and y, one cell beyond `bounds` on
//!    each side, and in z `nz = max(1, ceil(Z / background_um))` layers of `Z / nz` from the
//!    bottom to the top of `bounds` (`Z` its height), so that the two planes are faces of the box;
//! 2. adapts it with `mmg3d` to the size field at its vertices;
//! 3. checks that a level set is negative at each vertex on the sides of the box (the bounds
//!    contain the domain), and cuts the level sets one after the other, each with one call
//!    of `mmg3dls` on the part the ones before kept (the tetrahedra of their positive side,
//!    [`MG_PLUS`]), with the level set and the size evaluated at its vertices, remeshing to the
//!    same size field;
//! 4. improves the elements of the result with `mmg3d` in its optimisation mode
//!    (`Mmg3d::optimize`: the edge lengths of the mesh as the size field, the surface kept within
//!    the same Hausdorff distance and its ridges kept), which removes most of the slivers the
//!    cuts leave at the walls; drops the vertices no longer used (the order of the others kept),
//!    and rotates each tetrahedron to its canonical order (see [`TetMesh`]); one which is not
//!    positively oriented is an error;
//! 5. tags each boundary face (a face of one tetrahedron) with the surface it lies on, measures
//!    the [`TetQuality`], and refuses a mesh of more than one piece (one cut off at a crease, or
//!    a part of the domain bounded by its walls alone, where a problem without a Dirichlet
//!    boundary has no unique solution).
//!
//! Cutting one level set after the other, rather than the smallest of them at once, keeps the
//! creases where two zero sets meet (a tube and the lateral border of the lobules): the later
//! cut meets the boundary the earlier one left, as a cut meets the planes of the box, instead of
//! Mmg chamfering the P1 interpolant of the minimum by O(h), which leaves faces off both surfaces,
//! slivers and pieces cut off there.
//!
//! The tagging: for every surface `s` (those of the box, then those of each level set in order),
//! `e_s = max over the three vertices of |d_s(v)| / tol_s` (evaluated only at the vertices in its
//! [`Surface::near`] box, outside which it is above 1); the surfaces with `e_s` at most 1 claim
//! the face, and of those of the lowest [`Surface::precedence`] it takes the one of the
//! smallest `e_s` (of equal ones the one of the smaller `|d_s(centroid)| / tol_s`, then the
//! first). The precedence settles the faces at a crease, whose vertices lie within the tolerance
//! of both surfaces there: a surface of a large tolerance (the lateral border of the lobules,
//! cut at the interior size) would otherwise claim faces of one of a small tolerance (a tube) by
//! their smaller relative distance. A face which no surface claims is
//! [`MesherError::UntaggedFace`].
//!
//! No step iterates a hash map or set, and Mmg runs on one thread: the same domain gives the same
//! mesh, bit for bit, on one target.

use std::time::Instant;

use contracts::LobuleSpec;
use lobules::{Curve, Lobules3d};
use rstar::RTree;
use rstar::primitives::{GeomWithData, Rectangle};

use crate::mmg::{MG_PLUS, Mmg3d, Mmg3dOptions};
use crate::tetra::{canonical_tetrahedron, centroid, tetrahedron_faces, volume6};
use crate::{MeshTag, MesherError, TetMesh, TetQuality};

type P3 = [f64; 3];

/// A surface of a [`VolumeDomain`] which the boundary faces on it get the tag of: `distance` a
/// signed distance to it (only its magnitude counts), `tol` (um) how far the vertices of a face
/// on it may lie from it, `precedence` which surface claims a face within the tolerance of
/// several (the lowest first; see the module), `near` a box outside which every point lies
/// farther than `tol` from it (`None`: no such box).
pub struct Surface<'a> {
    /// The index of its face tag in [`VolumeDomain::tags`].
    pub tag: u16,
    pub distance: Box<dyn Fn(P3) -> f64 + 'a>,
    pub tol: f64,
    /// How far the vertices of a face on it may lie from it where it is kinked, at least `tol`.
    ///
    /// A level set cuts a smooth surface to within a chord of the element size, which is what
    /// `tol` states. Where two surfaces of one level set meet, or one surface meets itself, the
    /// zero set has a crease, and Mmg places the cut there up to a fraction of an element from
    /// either smooth surface however fine the mesh is: the error does not shrink with `h^2 / r`,
    /// because the feature is sharp. A face no surface claims within its own `tol` is therefore
    /// offered again to the surfaces within their `crease_tol`, by the same precedence. Equal to
    /// `tol` for a surface with no crease on it, which is the only value that changes nothing.
    pub crease_tol: f64,
    pub precedence: u8,
    /// The lower and upper corners of a box which contains every point within `tol` of the
    /// surface, with a margin for the rounding of `distance` (for a tube of radius `r` around
    /// an axis the box of the axis widened by `r + 2 tol`). The tagging evaluates `distance`
    /// only at the vertices in it, so a box which leaves out such a point changes the tags.
    pub near: Option<[P3; 2]>,
}

/// A level set of a [`VolumeDomain`]: the function `value`, positive on the side the domain
/// keeps, and the surfaces which its zero set is made of, with their tags.
pub struct LevelSet<'a> {
    pub value: Box<dyn Fn(P3) -> f64 + 'a>,
    pub surfaces: Vec<Surface<'a>>,
    /// Mmg's Hausdorff distance (um) for this level set's own cut, and, as the smallest over the
    /// level sets, for the adaptation before them (for the lobules the smallest `tol / 2 =
    /// wall_um^2 / (8 r)` of the tubes, the same on both). It belongs to the level set and not to
    /// the domain because it follows the surface being cut: a domain whose level sets have radii
    /// a factor of 100 apart would otherwise have to take the finest everywhere, which costs the
    /// whole mesh for the benefit of one surface.
    pub hausdorff_um: f64,
}

/// A domain to mesh into tetrahedra, in um: the part of the box `bounds` where every level set
/// is positive, which lies inside the box in x and y (a level set is negative on its sides)
/// and is cut by its bottom and top planes; the element size `size`; the surfaces which bound it,
/// of which each boundary face gets the tag (see the module); and the parameters of the mesher.
pub struct VolumeDomain<'a> {
    pub tags: Vec<MeshTag>,
    /// The index of the volume tag of the tetrahedra in `tags`.
    pub volume_tag: u16,
    /// The lower and upper corners of the box.
    pub bounds: [P3; 2],
    /// The level sets, cut in this order.
    pub level_sets: Vec<LevelSet<'a>>,
    pub size: Box<dyn Fn(P3) -> f64 + 'a>,
    /// The surfaces of the box which bound the domain (for the lobules the planes `z = 0` and `z
    /// = H`).
    pub surfaces: Vec<Surface<'a>>,
    /// The spacing (um) of the background grid in x and y, and its largest spacing in z (for the
    /// lobules `interior_um`).
    pub background_um: f64,
}

/// `Err(MesherError::InvalidDomain)` with `message`.
fn invalid<T>(message: String) -> Result<T, MesherError> {
    Err(MesherError::InvalidDomain(message))
}

impl<'a> VolumeDomain<'a> {
    /// Every surface: those of the box, then those of each level set in order.
    pub(crate) fn all_surfaces(&self) -> impl Iterator<Item = &Surface<'a>> {
        (self.surfaces.iter()).chain(self.level_sets.iter().flat_map(|l| &l.surfaces))
    }

    /// Whether the parameters fit together: finite bounds with the lower corner below the upper
    /// one, a level set and a surface at least, positive spacing and Hausdorff distance,
    /// positive tolerances, and the tags of the right dimension.
    fn check(&self) -> Result<(), MesherError> {
        let [lo, hi] = self.bounds;
        if !(0..3).all(|i| lo[i].is_finite() && hi[i].is_finite() && lo[i] < hi[i]) {
            return invalid(format!("the bounds {:?} are no box", self.bounds));
        }
        if self.level_sets.is_empty() {
            return invalid("no level set".to_string());
        }
        if self.all_surfaces().next().is_none() {
            return invalid("no surface to tag the boundary faces with".to_string());
        }
        if !(self.background_um.is_finite() && self.background_um > 0.0) {
            return invalid(format!(
                "background_um must be finite and > 0, got {}",
                self.background_um
            ));
        }
        for (k, level_set) in self.level_sets.iter().enumerate() {
            let v = level_set.hausdorff_um;
            if !(v.is_finite() && v > 0.0) {
                return invalid(format!(
                    "the hausdorff_um of the level set {k} must be finite and > 0, got {v}"
                ));
            }
        }
        let dim = |t: u16| self.tags.get(usize::from(t)).map(|t| t.dim);
        if dim(self.volume_tag) != Some(3) {
            return invalid(format!(
                "the volume tag {} is no tag of dimension 3",
                self.volume_tag
            ));
        }
        for (i, s) in self.all_surfaces().enumerate() {
            if dim(s.tag) != Some(2) {
                return invalid(format!(
                    "the tag {} of surface {i} is no tag of dimension 2",
                    s.tag
                ));
            }
            if !(s.tol.is_finite() && s.tol > 0.0) {
                return invalid(format!(
                    "the tol of surface {i} must be finite and > 0, got {}",
                    s.tol
                ));
            }
            if !(s.crease_tol.is_finite() && s.crease_tol >= s.tol) {
                return invalid(format!(
                    "the crease_tol of surface {i} must be finite and at least its tol {}, got {}",
                    s.tol, s.crease_tol
                ));
            }
        }
        Ok(())
    }
}

/// The most vertices of the background grid: with its six tetrahedra per vertex about 1.2 GB,
/// before Mmg's copy of it. Mmg itself stops at half the physical memory (its default; in wasm32
/// at the memory the host allows) with an error ([`MesherError::Mmg`]), so a domain too fine for
/// the memory is an error, not the end of the process.
const MAX_BACKGROUND_POINTS: f64 = 1e7;

/// The Kuhn grid of the box of `domain` (see the module): its vertices and its positively
/// oriented tetrahedra.
fn background(domain: &VolumeDomain) -> Result<(Vec<P3>, Vec<[u32; 4]>), MesherError> {
    let [lo, hi] = domain.bounds;
    let s = domain.background_um;
    let cells = |i: usize| ((hi[i] - lo[i]) / s).ceil() + 2.0;
    let (nx, ny) = (cells(0), cells(1));
    let nz = ((hi[2] - lo[2]) / s).ceil().max(1.0);
    let points = (nx + 1.0) * (ny + 1.0) * (nz + 1.0);
    if points > MAX_BACKGROUND_POINTS {
        return invalid(format!(
            "a background grid of {nx} x {ny} x {nz} cells (spacing {s} um) has more than \
             {MAX_BACKGROUND_POINTS:e} vertices"
        ));
    }
    let (nx, ny, nz) = (nx as u32, ny as u32, nz as u32);
    let z = |k: u32| {
        if k == nz {
            hi[2]
        } else {
            lo[2] + f64::from(k) * (hi[2] - lo[2]) / f64::from(nz)
        }
    };
    Ok(kuhn([nx, ny, nz], |axis, i| match axis {
        2 => z(i),
        _ => lo[axis] - s + f64::from(i) * s,
    }))
}

/// The Kuhn grid of `cells` cells along x, y and z: the grid line `i` of axis `a` at
/// `coordinate(a, i)` (`i` up to `cells[a]`, ascending); each cell split into six tetrahedra
/// around its diagonal from its lowest corner to its highest (the same split in every cell, so
/// that the tetrahedra of neighbouring cells meet face to face). The vertices x fastest, then y,
/// then z; the tetrahedra positively oriented, cell by cell in the same order, each the path
/// from the lowest corner to the highest along the axes of one of the six orders.
pub(crate) fn kuhn(
    cells: [u32; 3],
    coordinate: impl Fn(usize, u32) -> f64,
) -> (Vec<P3>, Vec<[u32; 4]>) {
    let [nx, ny, nz] = cells;
    let size = |n: u32| n as usize;
    let mut vertices = Vec::with_capacity(size(nx + 1) * size(ny + 1) * size(nz + 1));
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                vertices.push([coordinate(0, i), coordinate(1, j), coordinate(2, k)]);
            }
        }
    }
    let id = |i: u32, j: u32, k: u32| i + (nx + 1) * (j + (ny + 1) * k);
    // The paths from the lowest corner to the highest one along the axes, one per tetrahedron.
    const AXES: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut tetrahedra = Vec::with_capacity(6 * size(nx) * size(ny) * size(nz));
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                for axes in AXES {
                    let mut corner = [i, j, k];
                    let mut t = [id(i, j, k); 4];
                    for (step, &axis) in axes.iter().enumerate() {
                        corner[axis] += 1;
                        t[step + 1] = id(corner[0], corner[1], corner[2]);
                    }
                    if volume6(t.map(|v| vertices[v as usize])) < 0.0 {
                        t.swap(2, 3);
                    }
                    tetrahedra.push(t);
                }
            }
        }
    }
    (vertices, tetrahedra)
}

/// [`MesherError::InvalidDomain`] unless every one of the four sides `x` and `y` of the
/// background grid (one cell outside `bounds` below, at least one above) has a vertex on it and a
/// level set is negative at each vertex on a side, so that the domain, where all are positive,
/// does not reach the sides. Mmg's planar remeshing keeps the vertices of a side on its plane.
///
/// It looks at the vertices only: two level sets which alternate in sign along a side edge can
/// leave both positive between its vertices, which shows later as a face on no surface
/// ([`MesherError::UntaggedFace`]).
fn check_sides(domain: &VolumeDomain, vertices: &[P3]) -> Result<(), MesherError> {
    let [lo, hi] = domain.bounds;
    let s = domain.background_um;
    let sides = |i: usize| {
        let n = ((hi[i] - lo[i]) / s).ceil() + 2.0;
        [lo[i] - s, lo[i] - s + n * s]
    };
    let (sx, sy) = (sides(0), sides(1));
    let near = |v: f64, at: f64| (v - at).abs() <= 1e-6 * s.max(1.0);
    // The sides x = sx[0], x = sx[1], y = sy[0], y = sy[1].
    let mut found = [false; 4];
    for v in vertices {
        let on = [
            near(v[0], sx[0]),
            near(v[0], sx[1]),
            near(v[1], sy[0]),
            near(v[1], sy[1]),
        ];
        if !on.iter().any(|&o| o) {
            continue;
        }
        (found.iter_mut().zip(on)).for_each(|(f, o)| *f |= o);
        let outside = (domain.level_sets.iter()).any(|l| (l.value)(*v) < 0.0);
        if !outside {
            return invalid(format!(
                "no level set is negative at ({}, {}, {}) um on a side of the background box: \
                 the bounds {:?} do not contain the domain",
                v[0], v[1], v[2], domain.bounds
            ));
        }
    }
    if let Some(side) = found.iter().position(|&f| !f) {
        let (axis, at) = [("x", sx[0]), ("x", sx[1]), ("y", sy[0]), ("y", sy[1])][side];
        return invalid(format!(
            "no vertex of the adapted background box lies on its side {axis} = {at} um"
        ));
    }
    Ok(())
}

/// The boundary faces of `tetrahedra` (those of one tetrahedron), sorted; a face of more than
/// two tetrahedra is [`MesherError::InvalidMesh`].
pub(crate) fn boundary_faces(
    vertices: &[P3],
    tetrahedra: &[[u32; 4]],
) -> Result<Vec<[u32; 3]>, MesherError> {
    let mut all: Vec<[u32; 3]> = tetrahedra
        .iter()
        .flat_map(|&t| tetrahedron_faces(t))
        .collect();
    all.sort_unstable();
    let mut boundary: Vec<[u32; 3]> = Vec::new();
    let mut i = 0;
    while i < all.len() {
        let mut j = i + 1;
        while j < all.len() && all[j] == all[i] {
            j += 1;
        }
        match j - i {
            1 => boundary.push(all[i]),
            2 => {}
            n => {
                let c = centroid(all[i].map(|v| vertices[v as usize]));
                return Err(MesherError::InvalidMesh(format!(
                    "the face {:?} at ({}, {}, {}) um belongs to {n} tetrahedra",
                    all[i], c[0], c[1], c[2]
                )));
            }
        }
        i = j;
    }
    Ok(boundary)
}

/// The boundary faces of `tetrahedra` with the reference 1 if they lie on a surface of the box
/// of `domain` (each vertex within its `tol`), else 2.
fn box_faces(
    domain: &VolumeDomain,
    vertices: &[P3],
    tetrahedra: &[[u32; 4]],
) -> Result<Vec<([u32; 3], i32)>, MesherError> {
    let on_box = |f: &[u32; 3]| {
        (domain.surfaces.iter())
            .any(|s| (f.iter()).all(|&v| (s.distance)(vertices[v as usize]).abs() <= s.tol))
    };
    Ok((boundary_faces(vertices, tetrahedra)?.into_iter())
        .map(|f| (f, if on_box(&f) { 1 } else { 2 }))
        .collect())
}

/// The tetrahedra of the positive side ([`MG_PLUS`]) of a cut, and their vertices renumbered in
/// their order (the others dropped).
pub(crate) fn positive(
    vertices: &[P3],
    tetrahedra: Vec<([u32; 4], i32)>,
) -> (Vec<P3>, Vec<[u32; 4]>) {
    let kept: Vec<[u32; 4]> = (tetrahedra.into_iter())
        .filter(|&(_, r)| r == MG_PLUS)
        .map(|(t, _)| t)
        .collect();
    let mut index = vec![u32::MAX; vertices.len()];
    for t in &kept {
        for &v in t {
            index[v as usize] = 0;
        }
    }
    let mut used = Vec::new();
    for (v, slot) in index.iter_mut().enumerate() {
        if *slot == 0 {
            *slot = used.len() as u32;
            used.push(vertices[v]);
        }
    }
    let kept = (kept.iter())
        .map(|t| t.map(|v| index[v as usize]))
        .collect();
    (used, kept)
}

/// The tetrahedral mesh of `domain` and its quality: see the module for the steps. `log` gets one
/// line after each step (the background box, the adaptation, each cut, the optimisation, the
/// tagging, the quality) with its counts and the seconds since the start, `meshing: adapted:
/// 1234 vertices, 5678 tetrahedra (12.3 s)`.
///
/// Errors: [`MesherError::InvalidDomain`] for parameters which do not fit (see
/// [`VolumeDomain`]), a background grid beyond `u32` indices, a level set which is not negative
/// on the sides of the box, or one which leaves nothing; [`MesherError::SizeField`] or
/// [`MesherError::InvalidMesh`] for a size or level-set value which is not finite (and
/// positive); [`MesherError::Mmg`] if Mmg fails (step `adapt`, `cut` or `optimize`);
/// [`MesherError::InvalidMesh`] for a tetrahedron of the result which is not positively
/// oriented, or a face of more than two tetrahedra; [`MesherError::UntaggedFace`] for a boundary
/// face which no surface claims; [`MesherError::Pieces`] for a mesh of more than one piece;
/// [`MesherError::InvalidTag`] for a tag which cannot become a DMPlex label.
pub fn generate_volume(
    domain: &VolumeDomain,
    log: &mut dyn FnMut(&str),
) -> Result<(TetMesh, TetQuality), MesherError> {
    let started = Instant::now();
    let mut step = |what: &str, counts: String| {
        log(&format!(
            "meshing: {what}: {counts} ({:.1} s)",
            started.elapsed().as_secs_f64()
        ));
    };
    let mesh_counts = |vertices: usize, tetrahedra: usize| {
        format!("{vertices} vertices, {tetrahedra} tetrahedra")
    };
    domain.check()?;
    // The adaptation runs before any cut, so it takes the finest of the level sets: whatever it
    // leaves too coarse, no later cut can recover.
    let adaptation = Mmg3dOptions::new(
        (domain.level_sets.iter())
            .map(|level_set| level_set.hausdorff_um)
            .fold(f64::INFINITY, f64::min),
    );
    let sizes =
        |vertices: &[P3]| -> Vec<f64> { vertices.iter().map(|&v| (domain.size)(v)).collect() };
    let (vertices, tetrahedra) = background(domain)?;
    step(
        "background box",
        mesh_counts(vertices.len(), tetrahedra.len()),
    );
    let mut mmg = Mmg3d::new(&vertices, &tetrahedra)?;
    mmg.set_sizes(&sizes(&vertices))?;
    let mut mmg = mmg.adapt(&adaptation)?;
    let (np, ne) = mmg.counts_now();
    step("adapted", mesh_counts(np, ne));
    check_sides(domain, &mmg.vertices())?;

    let mut k = 0;
    let (vertices, tetrahedra) = loop {
        let vertices = mmg.vertices();
        let level_set: Vec<f64> = (vertices.iter())
            .map(|&v| (domain.level_sets[k].value)(v))
            .collect();
        mmg.set_sizes(&sizes(&vertices))?;
        let cut = mmg.cut(
            &level_set,
            &Mmg3dOptions::new(domain.level_sets[k].hausdorff_um),
        )?;
        let (vertices, tetrahedra) = positive(&cut.vertices(), cut.tetrahedra());
        drop(cut);
        if tetrahedra.is_empty() {
            return invalid(format!("the level set {k} leaves nothing of the domain"));
        }
        step(
            &format!("cut {} of {}", k + 1, domain.level_sets.len()),
            mesh_counts(vertices.len(), tetrahedra.len()),
        );
        k += 1;
        if k == domain.level_sets.len() {
            break (vertices, tetrahedra);
        }
        mmg = Mmg3d::new(&vertices, &tetrahedra)?;
    };

    // The cuts leave slivers at the walls, which their remeshing does not remove: improve the
    // elements, the surface within the same Hausdorff distance (see `Mmg3d::optimize`); the
    // faces on the planes of the box get their own reference, so that their edge with the walls
    // stays where it is however flat the angle there (a tilted vessel meets a plane at a crease
    // Mmg's angle detection misses) and the planes stay exact. The tagging below measures the
    // faces against the surfaces again.
    let triangles = box_faces(domain, &vertices, &tetrahedra)?;
    let optimized =
        Mmg3d::with_triangles(&vertices, &tetrahedra, &triangles)?.optimize(&adaptation)?;
    let all = (optimized.tetrahedra().into_iter())
        .map(|(t, _)| (t, MG_PLUS))
        .collect();
    let (vertices, tetrahedra) = positive(&optimized.vertices(), all);
    drop(optimized);
    step("optimized", mesh_counts(vertices.len(), tetrahedra.len()));

    let mut tets = Vec::with_capacity(tetrahedra.len());
    for (i, t) in tetrahedra.into_iter().enumerate() {
        let t = canonical_tetrahedron(t);
        let p = t.map(|v| vertices[v as usize]);
        let volume = volume6(p);
        if volume.is_nan() || volume <= 0.0 {
            let c = centroid(p);
            return Err(MesherError::InvalidMesh(format!(
                "tetrahedron {i} at ({}, {}, {}) um is inverted",
                c[0], c[1], c[2]
            )));
        }
        tets.push(t);
    }

    let (faces, face_tags) = tag_faces(domain, &vertices, &tets)?;
    step(
        "tagged",
        format!(
            "{} boundary faces on {} surfaces",
            faces.len(),
            domain.all_surfaces().count()
        ),
    );
    let mesh = TetMesh {
        tags: domain.tags.clone(),
        vertices,
        tetrahedron_tags: vec![domain.volume_tag; tets.len()],
        tetrahedra: tets,
        faces,
        face_tags,
        cell_fields: Vec::new(),
    };
    let quality = mesh.quality(Some(domain))?;
    step(
        "quality",
        format!("{} tetrahedra measured", quality.tetrahedra),
    );
    if quality.components > 1 {
        // The first tetrahedron of the second piece.
        let pieces = mesh.pieces();
        let i = pieces.iter().position(|&p| p != 0).unwrap_or(0);
        let at = centroid(mesh.tetrahedra[i].map(|v| mesh.vertices[v as usize]));
        return Err(MesherError::Pieces {
            count: quality.components,
            at,
        });
    }
    Ok((mesh, quality))
}

/// The boundary faces of `tetrahedra` (those of one tetrahedron) with the tags of their surfaces
/// (see the module), sorted by tag and vertices.
///
/// A surface is evaluated only at the vertices of the boundary in its [`Surface::near`] box (an
/// R-tree of the boxes finds them), the surfaces without a box at every one: for the lobules
/// the planes and the border at each vertex and the few tubes whose axes pass nearby, so the
/// cost grows with the boundary vertices, not with them times the lobules. A surface outside
/// whose box a vertex lies is farther than `tol` from it, so it could not claim the faces there,
/// and the tags are those of evaluating every surface everywhere.
fn tag_faces(
    domain: &VolumeDomain,
    vertices: &[P3],
    tetrahedra: &[[u32; 4]],
) -> Result<(Vec<[u32; 3]>, Vec<u16>), MesherError> {
    let boundary = boundary_faces(vertices, tetrahedra)?;

    let surfaces: Vec<&Surface> = domain.all_surfaces().collect();
    let everywhere: Vec<usize> = (0..surfaces.len())
        .filter(|&s| surfaces[s].near.is_none())
        .collect();
    let boxes: RTree<GeomWithData<Rectangle<P3>, usize>> = RTree::bulk_load(
        (surfaces.iter().enumerate())
            .filter_map(|(s, surface)| {
                let [lo, hi] = surface.near?;
                Some(GeomWithData::new(Rectangle::from_corners(lo, hi), s))
            })
            .collect(),
    );

    // At each vertex of the boundary, by its rank among them, the surfaces within their crease
    // tolerance in the order of `surfaces`, with |d_s(v)| / tol_s and |d_s(v)| / crease_tol_s
    // (the second at most 1, the first at most 1 where the surface is smooth).
    let mut rank = vec![u32::MAX; vertices.len()];
    let mut on: Vec<u32> = boundary.iter().flatten().copied().collect();
    on.sort_unstable();
    on.dedup();
    for (r, &v) in on.iter().enumerate() {
        rank[v as usize] = r as u32;
    }
    let mut starts: Vec<usize> = Vec::with_capacity(on.len() + 1);
    let mut within: Vec<(usize, f64, f64)> = Vec::new();
    let mut candidates: Vec<usize> = Vec::new();
    for &v in &on {
        let x = vertices[v as usize];
        candidates.clear();
        candidates.extend_from_slice(&everywhere);
        candidates.extend(boxes.locate_all_at_point(x).map(|g| g.data));
        candidates.sort_unstable();
        starts.push(within.len());
        for &s in &candidates {
            let distance = (surfaces[s].distance)(x).abs();
            let creased = distance / surfaces[s].crease_tol;
            if creased <= 1.0 {
                within.push((s, distance / surfaces[s].tol, creased));
            }
        }
    }
    starts.push(within.len());
    let at = |r: usize| &within[starts[r]..starts[r + 1]];

    let mut tagged: Vec<(u16, [u32; 3])> = Vec::with_capacity(boundary.len());
    for f in boundary {
        let r = f.map(|v| rank[v as usize] as usize);
        // The surfaces within their crease tolerance at all three vertices, with e_s against the
        // tolerance and against the crease tolerance, in the order of `surfaces`.
        let claims: Vec<(usize, f64, f64)> = (at(r[0]).iter())
            .filter_map(|&(s, tight0, crease0)| {
                let other = |r: usize| {
                    let w = at(r);
                    let i = w.binary_search_by_key(&s, |&(s, _, _)| s).ok()?;
                    Some((w[i].1, w[i].2))
                };
                let (tight1, crease1) = other(r[1])?;
                let (tight2, crease2) = other(r[2])?;
                Some((
                    s,
                    tight0.max(tight1).max(tight2),
                    crease0.max(crease1).max(crease2),
                ))
            })
            .collect();
        let c = centroid(f.map(|v| vertices[v as usize]));
        // The smooth claims first: only a face no surface holds within its own tolerance falls
        // to the surfaces whose creases reach it.
        let smooth: Vec<(usize, f64)> = (claims.iter())
            .filter(|&&(_, tight, _)| tight <= 1.0)
            .map(|&(s, tight, _)| (s, tight))
            .collect();
        let creased = smooth.is_empty();
        let claims: Vec<(usize, f64)> = if creased {
            (claims.into_iter()).map(|(s, _, e)| (s, e)).collect()
        } else {
            smooth
        };
        // The claims of the lowest precedence.
        let Some(precedence) = claims.iter().map(|&(s, _)| surfaces[s].precedence).min() else {
            return Err(untagged(domain, &surfaces, f.map(|v| vertices[v as usize])));
        };
        let claims: Vec<(usize, f64)> = (claims.into_iter())
            .filter(|&(s, _)| surfaces[s].precedence == precedence)
            .collect();
        let best = claims
            .iter()
            .map(|&(_, e)| e)
            .min_by(f64::total_cmp)
            .expect("a claim of the lowest precedence");
        // Of equal ones the nearer at the centroid, then the first.
        let ties: Vec<usize> = (claims.into_iter())
            .filter(|&(_, e)| e == best)
            .map(|(s, _)| s)
            .collect();
        let surface = if ties.len() == 1 {
            ties[0]
        } else {
            let at: Vec<f64> = (ties.iter())
                .map(|&s| {
                    let scale = if creased {
                        surfaces[s].crease_tol
                    } else {
                        surfaces[s].tol
                    };
                    (surfaces[s].distance)(c).abs() / scale
                })
                .collect();
            ties[(0..ties.len())
                .min_by(|&a, &b| at[a].total_cmp(&at[b]))
                .unwrap()]
        };
        tagged.push((surfaces[surface].tag, f));
    }
    tagged.sort_unstable();
    Ok(tagged.into_iter().map(|(t, f)| (f, t)).unzip())
}

/// [`MesherError::UntaggedFace`] of the face with the vertices `face`: its centroid, and the
/// surface of the smallest `e_s` of the surfaces whose [`Surface::near`] box holds a vertex of
/// it (of equal ones the first). A surface whose box leaves the face out was never offered it,
/// so naming it would send the reader to a surface which could not have claimed it whatever its
/// tolerance; only if no box reaches the face at all are they all ranked.
fn untagged(domain: &VolumeDomain, surfaces: &[&Surface], face: [P3; 3]) -> MesherError {
    let off = |s: &Surface| {
        face.map(|x| (s.distance)(x).abs())
            .into_iter()
            .fold(0.0, f64::max)
    };
    let reaches = |s: &Surface| match s.near {
        None => true,
        Some([lo, hi]) => (face.iter()).any(|x| (0..3).all(|k| x[k] >= lo[k] && x[k] <= hi[k])),
    };
    let offered: Vec<usize> = (0..surfaces.len())
        .filter(|&s| reaches(surfaces[s]))
        .collect();
    let ranked = if offered.is_empty() {
        (0..surfaces.len()).collect()
    } else {
        offered
    };
    let (index, distance) = (ranked.into_iter().map(|s| (s, off(surfaces[s]))))
        .min_by(|&(a, da), &(b, db)| {
            (da / surfaces[a].crease_tol)
                .total_cmp(&(db / surfaces[b].crease_tol))
                .then(a.cmp(&b))
        })
        .expect("a domain has surfaces");
    let surface = surfaces[index];
    let edge_um = (0..3)
        .map(|k| {
            let (a, b) = (face[k], face[(k + 1) % 3]);
            ((0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>()).sqrt()
        })
        .fold(0.0, f64::max);
    let at = centroid(face);
    MesherError::UntaggedFace {
        at,
        surface: index,
        tag: domain.tags[usize::from(surface.tag)].name.clone(),
        distance,
        // The tolerance which failed is the crease one, which is the tol of a smooth surface.
        tol: surface.crease_tol,
        edge_um,
        size_um: (domain.size)(at),
    }
}

/// The volume domain of the tissue of `lobules` for [`generate_volume`], of the `spec` they were
/// made from: the tags `area_tag` (dimension 3), `centre.tag`, `corner.tag` and `outer_tag`
/// (dimension 2), value 1, sorted by name; the box [`Lobules3d::bounds`] with its planes `z = 0`
/// and `z = H` as surfaces (`outer_tag`, `tol` 1e-6 um, exact faces of the box);
/// [`Lobules3d::size`]; and two level sets, cut in this order:
///
/// 1. [`Lobules3d::border_distance`], its surface the lateral border (`outer_tag`, `tol =
///    min(interior_um^2 / R, wall_um)`: its P1 cut at the interior size, but at most the
///    size `wall_um` at the walls, see below);
/// 2. the vessel distance of [`Lobules3d::vessel_distance`], its surfaces every tube, central
///    veins then portal tracts (its tag, `|x - c(z*)| - r` of its vessel, `tol = wall_um^2 /
///    (4 r)`, and the box of its axis widened by `r + 2 tol` as its [`Surface::near`]).
///
/// The tolerance of a tube, `h^2 / (4 r)` at the wall size `h = wall_um`: twice the first-order
/// distance `h^2 / (8 r)` of a chord of length `h` from its circle (the P1 interpolation error on a
/// wall of radius `r` at the size `h`), which is to first order the distance of a chord of `sqrt(2)
/// h`, the longest edge of Mmg's nominal interval; the exact distance of a chord of `h`, `r -
/// sqrt(r^2 - h^2 / 4)`, is at most `h^2 / (4 r)` for every chord up to the diameter.
/// [`MAX_WALL_OVER_RADIUS`](lobules::MAX_WALL_OVER_RADIUS) keeps it at most `0.16 r` (`h <= 0.8
/// r`), where the tubes take no border face at the creases. It grows with `h^2`, so it follows a
/// larger `wall_um` without the 2D floor of 12 segments around a vessel (in 3D the wall size may
/// come near the radius: `wall_um` 20 is 0.8 r at portal tracts of 25 um). It is no proven bound:
/// the cut lies on the zero of the P1 interpolant on edges which Mmg makes up to about 1.7 times
/// the size, so a wall may go beyond it, which is an [`MesherError::UntaggedFace`] naming the tube
/// and its distance, not a wrong tag (seven lobules of 600 um at `wall_um` 20 and `interior_um`
/// 100: a central wall at 1.01 tol; the examples at `interior_um` 50: 0.58 to 0.66 tol for one
/// lobule, 0.92 for seven). It is not widened for that: a larger tolerance of the portal tracts
/// takes border faces at their creases with the lateral border into the tube (at `h^2 / (2 r)` the
/// wall deviation of the slab example rose from 0.29 of it on the same mesh to 1.00, faces off the
/// tube taken at the full tolerance).
///
/// The precedence of the tagging is the planes (0), the tubes (1), the border (2): a face at a
/// crease of a portal tract with the border lies within both tolerances and is the tube's.
/// The bound of the border's tolerance: the border is cut where the mesh has the size of the
/// walls next to a vessel, and a vertex of the cut lies off the bisector by at most the P1
/// error of the element it is in, less than its size; so near the vessels, where the faces of
/// the two surfaces meet, no face of the border lies farther than `wall_um` from it (a larger
/// `wall_um` widens the bound with the elements), and a face farther than that from the
/// bisector is no border face, whatever `interior_um` is. Away from the vessels the border
/// is cut at `interior_um`, where this argument does not hold: a face of a strongly curved
/// border (a large jitter) at a large `interior_um` could lie farther than `wall_um` from the
/// bisector, which is a [`MesherError::UntaggedFace`] naming the border and its distance
/// against the tolerance, never a wrong tag (the sweeps and the meshes at `interior_um` 100
/// have none).
///
/// The background spacing is `interior_um`, the Hausdorff distance the smaller `wall_um^2 /
/// (8 r)` of the two kinds of tubes (half the tolerance of the larger tube). The tissue is
/// where both level sets are positive, so the mesh is that of [`Lobules3d::level_set`], their
/// minimum.
pub fn lobule_volume_domain<'a>(lobules: &'a Lobules3d, spec: &LobuleSpec) -> VolumeDomain<'a> {
    let mut tags: Vec<MeshTag> = [
        (&spec.area_tag, 3),
        (&spec.centre.tag, 2),
        (&spec.corner.tag, 2),
        (&spec.outer_tag, 2),
    ]
    .map(|(name, dim)| MeshTag {
        name: name.clone(),
        value: 1,
        dim,
    })
    .to_vec();
    tags.sort_by(|a, b| (&a.name, a.value, a.dim).cmp(&(&b.name, b.value, b.dim)));
    let tag = |name: &str| tags.iter().position(|t| t.name == name).unwrap() as u16;
    let (area, centre, corner, outer) = (
        tag(&spec.area_tag),
        tag(&spec.centre.tag),
        tag(&spec.corner.tag),
        tag(&spec.outer_tag),
    );
    let height = lobules.heights()[lobules.heights().len() - 1];
    let (rc, rk) = (spec.centre.radius_um, spec.corner.radius_um);
    let h = spec.size.wall_um;
    let plane = |z: f64| Surface {
        tag: outer,
        distance: Box::new(move |x: P3| x[2] - z),
        tol: 1e-6,
        crease_tol: 1e-6,
        precedence: 0,
        near: None,
    };
    fn tube(axis: &Curve, tag: u16, r: f64, h: f64) -> Surface<'_> {
        let tol = h * h / (4.0 * r);
        // A point within tol of the wall is within r + tol of the axis, so in the box of the
        // axis widened by that; a margin of tol more for the rounding of the distance.
        let [lo, hi] = axis.bounds();
        let m = r + 2.0 * tol;
        Surface {
            tag,
            distance: Box::new(move |x: P3| axis.nearest(x).distance - r),
            tol,
            crease_tol: tol,
            precedence: 1,
            near: Some([lo.map(|c| c - m), hi.map(|c| c + m)]),
        }
    }
    let interior = spec.size.interior_um;
    let hausdorff_um = h * h / (8.0 * rc.max(rk));
    let border = LevelSet {
        value: Box::new(|x| lobules.border_distance(x)),
        hausdorff_um,
        surfaces: vec![Surface {
            tag: outer,
            distance: Box::new(|x| lobules.border_distance(x)),
            tol: (interior * interior / spec.lobule_radius_um).min(h),
            crease_tol: (interior * interior / spec.lobule_radius_um).min(h),
            precedence: 2,
            near: None,
        }],
    };
    let vessels = LevelSet {
        value: Box::new(|x| lobules.vessel_distance(x).0),
        hausdorff_um,
        surfaces: (lobules.centrals().iter().map(|a| tube(a, centre, rc, h)))
            .chain(lobules.portals().iter().map(|a| tube(a, corner, rk, h)))
            .collect(),
    };
    VolumeDomain {
        tags,
        volume_tag: area,
        bounds: lobules.bounds(),
        level_sets: vec![border, vessels],
        size: Box::new(|x| lobules.size(x)),
        surfaces: vec![plane(0.0), plane(height)],
        background_um: interior,
    }
}
