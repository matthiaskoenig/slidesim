//! Tagged polygons to a graded, adapted triangle mesh with the tags.
//!
//! [`triangulate`] builds a constrained Delaunay triangulation (`spade`) of the rings of the areas
//! and the edge chains of a [`Domain`], with the boundary already split to the [`Size`], and
//! keeps the triangles inside the areas; [`adapt`] remeshes it with Mmg through PETSc's
//! `DMAdaptMetric` to the isotropic metric `1 / h^2` of the size field, the boundary and the
//! interfaces frozen; [`generate`] does both, improves the elements which Mmg leaves near the
//! quality bounds, and measures the [`Quality`]. The result is a
//! [`TaggedMesh`]: vertices, triangles with one area tag each and the tagged edges, which
//! [`TaggedMesh::to_dm`] turns into a DMPlex with one label per tag.
//!
//! Everything but the adaptation is plain Rust with exact predicates, and no step (of the mesher or
//! of the parts of `spade` and `rstar` it calls) iterates a hash map or set, so the same input
//! gives the same mesh, bit for bit, on one target. Tag names are data: the mesher knows none.
//!
//! The geometry of the parametric ideal lobules lives in the crate `lobules`, free of PETSc;
//! [`lobule_domain`] and [`lobule_size`] give the domain and the size field of its 2D
//! [`Lobules`](lobules::Lobules), [`lobule_volume_domain`] the volume domain of its
//! [`Lobules3d`](lobules::Lobules3d).

mod adapt;
mod domain;
mod generated;
mod improve;
mod mmg;
mod quality;
mod size;
mod tagged;
mod tetra;
mod triangulate;
mod volume;

pub use adapt::adapt;
pub use domain::{Domain, MeshTag, lobule_domain};
pub use generated::{GeneratedMesh, MeshQuality, generated_to_dm};
pub use mmg::mmg_memory_limit;
pub use quality::Quality;
pub use size::{Size, lobule_size};
pub use tagged::TaggedMesh;
pub use tetra::{
    SegmentRow, TerminalReport, TerminalRow, TetMesh, TetQuality, VesselReport, tetrahedron_volume,
};
pub use triangulate::triangulate;
pub use volume::{LevelSet, Surface, VolumeDomain, generate_volume, lobule_volume_domain};

use lobules::LobuleError;
use petsc::Petsc;

/// Why a domain cannot be meshed; coordinates are in um.
#[derive(Debug, thiserror::Error)]
pub enum MesherError {
    /// A segment of the boundary of the domain (an area on one side only) without an edge tag;
    /// `at` is the midpoint of the segment between two input vertices.
    #[error(
        "an untagged boundary segment at ({}, {}) um (a gap between areas? borders shared by \
         areas must match exactly)",
        at[0], at[1]
    )]
    UntaggedBoundary { at: [f64; 2] },
    /// A part of the plane inside two areas (or inside one polygon twice); `at` lies inside it.
    #[error(
        "areas overlap at ({}, {}) um (borders shared by areas must match exactly)",
        at[0], at[1]
    )]
    Overlap { at: [f64; 2] },
    /// An edge chain of tag `tag` which is not on the boundary of an area, nor between two
    /// parts of the domain (it ends inside an area, or lies outside the domain); `at` is the
    /// midpoint of the segment between two input vertices.
    #[error("the edge {tag:?} at ({}, {}) um is not on a boundary of the areas", at[0], at[1])]
    EdgeOffBoundary { tag: String, at: [f64; 2] },
    /// A [`VolumeDomain`] which cannot be meshed: parameters which do not fit (see
    /// [`generate_volume`]), or bounds which do not contain the domain.
    #[error("volume domain: {0}")]
    InvalidDomain(String),
    /// A boundary face of [`generate_volume`] which no surface of the domain claims: for every
    /// surface, a vertex of it lies farther than `tol` from it; `at` is its centroid. The
    /// nearest surface relative to its tolerance is `surface` (its index among the surfaces of
    /// the box, then those of each level set in order) with the tag named `tag`: its vertices
    /// lie up to `distance` um from it, against its `tol` (um). Only a surface whose
    /// [`Surface::near`] box holds a vertex of the face is named, because the tagging offers it
    /// no other face. `edge_um` is the longest edge of the face and `size_um` the element size
    /// the domain asks for at its centroid: an overrun with `edge_um` far above `size_um` is
    /// Mmg failing to meet the size field, not a tolerance that is too tight.
    #[error(
        "a boundary face at ({}, {}, {}) um lies on no surface within its tolerance: the nearest \
         is surface {surface} ({tag}), {distance:.3} um off at a vertex against a tol of \
         {tol:.3} um ({:.2} tol); its longest edge is {edge_um:.3} um, against the size \
         {size_um:.3} um the domain asks for there",
        at[0], at[1], at[2], distance / tol
    )]
    UntaggedFace {
        at: [f64; 3],
        surface: usize,
        tag: String,
        distance: f64,
        tol: f64,
        edge_um: f64,
        size_um: f64,
    },
    /// A mesh of [`generate_volume`] in `count` pieces (tetrahedra joined through their faces),
    /// not one: a piece cut off at a crease, or a part of the domain which its walls alone bound;
    /// `at` is the centroid of the first tetrahedron which is not in the piece of the first one.
    #[error(
        "the volume mesh falls into {count} pieces, not one: the tetrahedron at ({}, {}, {}) um \
         is cut off from the first",
        at[0], at[1], at[2]
    )]
    Pieces { count: usize, at: [f64; 3] },
    /// A ring or chain crosses itself or another one at `at`.
    #[error(
        "rings or edges cross at ({}, {}) um (borders shared by areas must match exactly)",
        at[0], at[1]
    )]
    SelfIntersection { at: [f64; 2] },
    /// A triangle of a DMPlex with `count` area tags, not one ([`TaggedMesh::from_dm`]).
    #[error("triangle {triangle} has {count} area tags, not one")]
    AreaTags { triangle: usize, count: usize },
    /// A tetrahedron of a DMPlex with `count` volume tags, not one ([`TetMesh::from_dm`]).
    #[error("tetrahedron {tetrahedron} has {count} volume tags, not one")]
    VolumeTags { tetrahedron: usize, count: usize },
    /// The size field cannot be used: a wall which is no edge tag of the domain, or a size which
    /// is not finite and positive.
    #[error("size field: {0}")]
    SizeField(String),
    /// A tag which cannot become a DMPlex label: a reserved name
    /// ([`contracts::RESERVED_TAGS`]), an empty one, or a value beyond `i32`.
    #[error("tag: {0}")]
    InvalidTag(String),
    /// A [`TaggedMesh`] whose arrays do not fit together (indices out of range, tags of the wrong
    /// dimension, a tagged edge which is no edge of a triangle, ...).
    #[error("invalid mesh: {0}")]
    InvalidMesh(String),
    /// The input cannot be triangulated (degenerate rings, too many tags, ...).
    #[error("triangulation: {0}")]
    Triangulation(String),
    /// Mmg's 3D library failed in `step` (the remeshing, or a setter) with the return value
    /// `code`, on a mesh of `vertices` and `tetrahedra` (those it started from) with the
    /// smallest and largest size `sizes` (um) of its size field, if one was set; a remeshing
    /// which ends in `MMG5_LOWFAILURE` (a conform mesh, but not the one asked for) is a failure
    /// too. The usual cause is a mesh too fine for the memory: Mmg stops at half the physical
    /// memory, in wasm32 at the memory the host allows.
    #[error(
        "Mmg failed in {step} (code {code}) on {vertices} vertices and {tetrahedra} tetrahedra{}; \
         Mmg stops when it needs more than half the physical memory (in the browser build, more \
         than the memory of the page), so a mesh too fine fails this way: a coarser size field \
         (larger wall_um and interior_um) gives fewer elements",
        sizes.map_or(String::new(), |[min, max]| format!(", sizes {min:.3} to {max:.3} um"))
    )]
    Mmg {
        step: &'static str,
        code: i32,
        vertices: usize,
        tetrahedra: usize,
        sizes: Option<[f64; 2]>,
    },
    /// A [`LobuleSpec`](contracts::LobuleSpec) which gives no [`Lobules`](lobules::Lobules) or
    /// [`Lobules3d`](lobules::Lobules3d), with the geometry's message.
    #[error(transparent)]
    Lobules(#[from] LobuleError),
    #[error(transparent)]
    Petsc(#[from] petsc::Error),
}

/// [`triangulate`], [`adapt`] (on `PETSC_COMM_SELF`), a local improvement of the elements which
/// Mmg leaves near the quality bounds (smoothing, edge collapses and flips of free vertices and
/// edges, each applied only if it improves the worst of the elements it changes, so the worst
/// element never gets worse; the boundary, the interfaces and the tagged edges stay) and the
/// [`Quality`] of the result against `size`. Calls no collective on a larger communicator: run
/// it on one process.
///
/// Guaranteed for any input it accepts: every triangle has the area tag of the polygon it lies
/// in, the triangles of an area cover its polygons exactly (the boundary and the interfaces keep
/// their input vertices), and every tagged chain keeps its tags on every sub-edge and its length.
/// The quality (`min_angle_deg`, `min_sicn`, `edge_ratio` against `size`, which includes the caps
/// by the gap widths and the segment lengths) is measured and returned, not enforced. The tests
/// see a smallest angle of 20 degrees or more, a SICN of 0.4 or more and edge ratios within
/// [0.4, 2.0] when the input has
///
/// - a size field which the boundary splitting resolves (no jump over less than an element),
/// - gaps no narrower than `min / 1.6` (where the gap cap reaches its floor `min / 4`),
/// - input segments no shorter than `min / 4` (the cap by a segment's length, `1.5` times it,
///   stops at the floor `min / 4`), and
/// - no sharp corners of the boundary (the triangles at a corner of angle `t` have angles of at
///   most `t` there);
///
/// the lobules of any valid spec, polygonized circles and the pixel steps of masks with pixels of
/// `min / 4` or more are such inputs. These bounds rest on the local improvement lifting the
/// elements Mmg leaves below them to its margin (`GOOD` of `improve.rs`), which it does not
/// guarantee: the quality sweeps of the tests check it (`quality_sweep_heavy_*`, rings 1 to 4, in
/// a release step of `scripts/check.sh`).
/// Inputs with sharper corners, narrower gaps, shorter segments or steeper size fields may give
/// less, which the caller reads from the [`Quality`].
pub fn generate(
    petsc: &Petsc,
    domain: &Domain,
    size: &Size,
) -> Result<(TaggedMesh, Quality), MesherError> {
    let input = triangulate(domain, size)?;
    let mut mesh = adapt(petsc, &input, size)?;
    improve::improve(&mut mesh, size);
    let quality = mesh.quality(Some(size))?;
    Ok((mesh, quality))
}
