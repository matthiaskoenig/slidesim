//! The tagged tetrahedral mesh, its validation and its quality.

use lobules::vector::{P3, cross, dot, sub};
use petsc::{Comm, Dm, Point};
use serde::{Deserialize, Serialize};

use crate::tagged::{NAME, agree_on_tags, label_value, read_tags};
use crate::{MeshTag, MesherError, VolumeDomain};

/// A tetrahedral mesh with tags: `tetrahedra` positively oriented
/// (`(v1 - v0) . ((v2 - v0) x (v3 - v0)) > 0`; rotated to start at their smallest vertex, then at
/// the smallest of the other three, the orientation kept), each with the index of its volume tag
/// (`tetrahedron_tags`);
/// `faces` `[a, b, c]` with `a < b < c`, one entry per tagged face and tag, with the index of
/// the tag (`face_tags`), sorted by tag and vertices. Tags of `dim` 3 are volume tags, of `dim` 2
/// face tags. `cell_fields` carries one value per tetrahedron under a name of its own (the
/// vessel meshes put `porosity` there), written beside the tags as a cell array.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TetMesh {
    pub tags: Vec<MeshTag>,
    pub vertices: Vec<[f64; 3]>,
    pub tetrahedra: Vec<[u32; 4]>,
    pub tetrahedron_tags: Vec<u16>,
    pub faces: Vec<[u32; 3]>,
    pub face_tags: Vec<u16>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cell_fields: Vec<(String, Vec<f64>)>,
}

/// The quality of a tetrahedral mesh: the counts; the smallest and largest dihedral angle in
/// degrees, the centroid of the (first) tetrahedron of the smallest one (`None` without
/// tetrahedra), and the fraction of the dihedral angles (six per tetrahedron) of at least 15
/// degrees; the number of pieces of the mesh (tetrahedra connected through their faces); and,
/// against a [`VolumeDomain`], the largest `|d_s(v)| / tol_s` over the vertices of the tagged
/// faces (`wall_deviation`, each face against the surface of its tag it lies nearest to: at most
/// 1 for a mesh of [`generate_volume`](crate::generate_volume), which tags a face only within
/// the tolerance) and the smallest and largest ratio `l / size(midpoint)` over the edges
/// (`edge_ratio`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TetQuality {
    pub tetrahedra: usize,
    pub vertices: usize,
    pub min_dihedral_deg: f64,
    pub max_dihedral_deg: f64,
    pub min_dihedral_at: Option<[f64; 3]>,
    pub dihedral_15_share: f64,
    pub components: usize,
    pub wall_deviation: Option<f64>,
    pub edge_ratio: Option<[f64; 2]>,
    /// The vessel numbers, for a mesh whose domain has vessels in it; `None` for any other, so
    /// that the report of a mesh without vessels keeps its shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vessels: Option<VesselReport>,
}

/// What the vessels of a mesh cost and what they left out. The volumes are of the union of the
/// vessels, not the sum over them, which double counts every joint; `unmeshed_mm3` is the volume
/// of the vessels too thin to be meshed, which is reported rather than compensated.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct VesselReport {
    /// The volume of the whole carved void, in mm^3: the meshed vessel lumina and the terminal
    /// beads together.
    pub union_mm3: f64,
    /// How much of `union_mm3` is tissue the terminal beads take, in mm^3: the part of the void
    /// inside a bead and outside every vessel wall. A bead is a sphere the mesh carves so that
    /// the element size at a terminal follows a parameter rather than the thinnest vessel of the
    /// file, and what it takes beyond the vessel it stands on is tissue the mesh does not have.
    pub beads_mm3: f64,
    /// The volume of the union of the vessels dropped below the radius cutoff, in mm^3.
    pub unmeshed_mm3: f64,
    /// The number of vessel segments the radius cutoff dropped, those below it and those it cut
    /// off from their tree's root together.
    pub below_cutoff: usize,
    /// How many of `below_cutoff` are at or above the cutoff themselves, and went only because
    /// the root no longer reaches them through vessels which are.
    pub unreachable: usize,
    /// The terminals of each tree that has them, in the order of the trees.
    pub terminals: Vec<TerminalReport>,
    /// One row per segment of every tree, for the vessel file a mesh writes beside itself. Left
    /// out of the serialized quality, which would otherwise carry 80,004 rows for a set of
    /// 10000.
    #[serde(skip)]
    pub segments: Vec<SegmentRow>,
    /// One row per terminal of the mesh, in the order of the terminal table. Left out of the
    /// serialized quality, which would otherwise carry a row per terminal of a set of 10000;
    /// `voxstrata mesh` writes them to a `terminals.json` of their own.
    #[serde(skip)]
    pub rows: Vec<TerminalRow>,
}

/// One segment of one tree, as the files state it, for a viewer to draw beside the mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentRow {
    /// The letter of the tree, the biliary one among them.
    pub tree: String,
    /// The segment's first node, in um.
    pub a_um: [f64; 3],
    /// The segment's second node, in um.
    pub b_um: [f64; 3],
    /// The segment's radius, in um.
    pub radius_um: f64,
    /// Whether the mesh carved this segment out, or the radius cutoff left it in place for the
    /// porosity field to account for.
    pub meshed: bool,
    /// The pressure in Pa at `a_um` and at `b_um`, where the tree's graph states one. An end
    /// the graph says nothing about has none.
    pub pressure_pa: [Option<f64>; 2],
}

/// One terminal of a vessel mesh, as the file has it and as the mesh has it.
///
/// The bead is not the terminal: it is a sphere of a radius the scene chooses, so that the
/// element size the mesh needs at a terminal does not follow the thinnest vessel of the file.
/// Its area is therefore not the terminal's own area, and both are given here. A solver which
/// prescribes a condition at a terminal scales the transfer by `disc_area_mm2 / bead_area_mm2`,
/// the way a well index corrects a reservoir cell for a wellbore it cannot resolve.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TerminalRow {
    /// The letter of the tree.
    pub tree: String,
    /// The terminal node in um, where the file puts it.
    pub at_um: [f64; 3],
    /// The radius in um of the segment the terminal ends, which is the true terminal radius.
    pub radius_um: f64,
    /// The true exchange area in mm^2, `pi r^2`.
    pub disc_area_mm2: f64,
    /// The radius in um of the bead the mesh carves in its place, absent where the scene asks
    /// for point terminals and nothing is carved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bead_radius_um: Option<f64>,
    /// The area in mm^2 of the faces of the mesh this bead carries, absent where no bead is
    /// carved. Zero for a bead another lumen swallows, which is a boundary condition the run
    /// does not have.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bead_area_mm2: Option<f64>,
    /// Whether the radius cutoff dropped the segment this terminal ends.
    pub unmeshed_branch: bool,
    /// Whether the terminal lies inside the block. A terminal outside it is kept in the table
    /// and counted, but there is no tissue there: a study has no cell to put its condition in,
    /// and only `mesh.clip` lets a mesh be made at all with one.
    pub inside_block: bool,
    /// The pressure in Pa the tree's graph states at this terminal. A set that states none
    /// leaves it out, and a study then has to supply its own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pressure_pa: Option<f64>,
    /// The flow in um^3/s through this terminal, as the terminal table states it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flow_um3_per_s: Option<f64>,
}

/// The terminals of one tree: how many there are, and how many of them carry no boundary face of
/// their own, which is a boundary condition the run does not have. A swallowed terminal is one
/// with no tissue where its condition belongs - with beads, one another lumen covers; with
/// points, one whose own point is inside a lumen the mesh carved - and a clipped one is one
/// which reaches outside the block.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TerminalReport {
    /// The letter of the tree.
    pub tree: String,
    /// How many terminals the tree's own table lists, which is how many beads it has: the
    /// radius cutoff neither moves nor removes a terminal.
    pub listed: usize,
    /// How many of them end a segment the radius cutoff dropped, so that the bead stands in the
    /// tissue with no lumen of its own leading to it.
    pub unmeshed_branch: usize,
    /// How many of them carry a face of the mesh, which is how many of them are a boundary
    /// condition the run actually has. A terminal is missing from this count when another lumen
    /// swallows it, when the block clips it away, or when a terminal at the same point that the
    /// terminal table lists earlier took every face of the sphere they share.
    pub with_face: usize,
    /// How many of them have no tissue where their condition belongs: with beads, how many a
    /// lumen other than their own covers; with points, how many sit inside a lumen the mesh
    /// carved out, where there is no cell to be a source in.
    pub swallowed: usize,
    /// How many of them reach outside the block.
    pub clipped: usize,
    /// How many of them share their point with another tree's terminal, so that a face between
    /// the two discs may take either tag and either tree's pressure.
    pub coincident: usize,
}

/// Six times the signed volume of the tetrahedron `p`: `(p1 - p0) . ((p2 - p0) x (p3 - p0))`.
pub(crate) fn volume6(p: [P3; 4]) -> f64 {
    dot(sub(p[1], p[0]), cross(sub(p[2], p[0]), sub(p[3], p[0])))
}

/// The volume of the tetrahedron `p`, in the cube of the unit its coordinates are in.
pub fn tetrahedron_volume(p: [P3; 4]) -> f64 {
    volume6(p).abs() / 6.0
}

/// `t` by an even permutation (which keeps the orientation) to start at its smallest vertex,
/// then at the smallest of the other three.
pub(crate) fn canonical_tetrahedron(t: [u32; 4]) -> [u32; 4] {
    let k = (0..4).min_by_key(|&k| t[k]).unwrap();
    // The double transpositions which bring position k to the front.
    let [a, b, c, d] = match k {
        0 => t,
        1 => [t[1], t[0], t[3], t[2]],
        2 => [t[2], t[3], t[0], t[1]],
        _ => [t[3], t[2], t[1], t[0]],
    };
    // A rotation of the other three is a 3-cycle.
    let rest = [b, c, d];
    let j = (0..3).min_by_key(|&j| rest[j]).unwrap();
    [a, rest[j], rest[(j + 1) % 3], rest[(j + 2) % 3]]
}

/// The four faces of `t`, each with ascending vertices.
pub(crate) fn tetrahedron_faces(t: [u32; 4]) -> [[u32; 3]; 4] {
    [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]].map(|f| {
        let mut face = f.map(|i| t[i]);
        face.sort_unstable();
        face
    })
}

/// The centroid of `points`.
pub(crate) fn centroid<const N: usize>(points: [P3; N]) -> P3 {
    let mut c = [0.0; 3];
    for p in points {
        for i in 0..3 {
            c[i] += p[i];
        }
    }
    c.map(|v| v / N as f64)
}

/// The six dihedral angles of the tetrahedron `p` in radians, in `[0, pi]`: at each edge the
/// angle between the two faces through it, measured inside.
fn dihedral_angles(p: [P3; 4]) -> [f64; 6] {
    const EDGES: [[usize; 4]; 6] = [
        [0, 1, 2, 3],
        [0, 2, 1, 3],
        [0, 3, 1, 2],
        [1, 2, 0, 3],
        [1, 3, 0, 2],
        [2, 3, 0, 1],
    ];
    EDGES.map(|[a, b, c, d]| {
        let e = sub(p[b], p[a]);
        let ee = dot(e, e);
        // The directions to the other two vertices, perpendicular to the edge.
        let normal = |q: P3| {
            let u = sub(q, p[a]);
            let s = dot(u, e) / ee;
            [u[0] - s * e[0], u[1] - s * e[1], u[2] - s * e[2]]
        };
        let (u, w) = (normal(p[c]), normal(p[d]));
        let x = cross(u, w);
        dot(x, x).sqrt().atan2(dot(u, w))
    })
}

/// The faces (the points of height 1) of the 3D DMPlex `dm`, each with its vertices (indices of
/// the vertex stratum, ascending), in the order of the points.
fn face_vertices(dm: &Dm) -> Result<Vec<([u32; 3], Point)>, petsc::Error> {
    let verts = dm.depth_stratum(0)?;
    let faces = dm.height_stratum(1)?;
    let mut out = Vec::with_capacity(faces.len());
    for p in faces {
        let v: Vec<u32> = (dm.closure(p)?.into_iter())
            .filter(|q| verts.contains(q))
            .map(|q| (q - verts.start) as u32)
            .collect();
        let &[a, b, c] = v.as_slice() else {
            return Err(petsc::Error {
                code: petsc::sys::PETSC_ERR_ARG_WRONG,
                message: format!("face {p} has {} vertices, not 3", v.len()),
            });
        };
        let mut f = [a, b, c];
        f.sort_unstable();
        out.push((f, p));
    }
    Ok(out)
}

/// The root of `i` in the union-find `parent`, the path halved on the way.
fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let up = parent[parent[i as usize] as usize];
        parent[i as usize] = up;
        i = up;
    }
    i
}

impl TetMesh {
    /// The box from `lo` to `hi` (um) of `cells` cells along x, y and z, each split into six
    /// tetrahedra around its diagonal from its lowest corner to its highest (the Kuhn grid of the
    /// mesher, as the background of [`crate::generate_volume`]): the tetrahedra tagged
    /// `volume_tag` (value 1), the faces on the six sides `face_tags` in the order x = lo, x = hi,
    /// y = lo, y = hi, z = lo, z = hi (values 11 to 16). The grid lines are evenly spaced, the
    /// last at `hi` exactly. For tests and small examples on tetrahedra.
    ///
    /// Panics unless every count of `cells` is positive and `lo < hi` on every axis.
    pub fn kuhn_box(
        lo: [f64; 3],
        hi: [f64; 3],
        cells: [u32; 3],
        volume_tag: &str,
        face_tags: [&str; 6],
    ) -> TetMesh {
        assert!(
            (0..3).all(|a| cells[a] > 0 && lo[a] < hi[a]),
            "a box from {lo:?} to {hi:?} of {cells:?} cells"
        );
        let (vertices, tetrahedra) = crate::volume::kuhn(cells, |axis, i| {
            if i == cells[axis] {
                hi[axis]
            } else {
                lo[axis] + (hi[axis] - lo[axis]) * f64::from(i) / f64::from(cells[axis])
            }
        });
        let tetrahedra: Vec<[u32; 4]> = tetrahedra.into_iter().map(canonical_tetrahedron).collect();
        // The grid line of vertex `v` along each axis (x fastest).
        let line = |v: u32| {
            let (nx, ny) = (cells[0] + 1, cells[1] + 1);
            [v % nx, v / nx % ny, v / (nx * ny)]
        };
        // A face of a tetrahedron on a side has its three vertices on the side's grid line.
        let mut faces: Vec<(u16, [u32; 3])> = Vec::new();
        for t in &tetrahedra {
            for face in tetrahedron_faces(*t) {
                let lines = face.map(line);
                for (side, axis) in (0..6).map(|side| (side, side / 2)) {
                    let at = if side % 2 == 0 { 0 } else { cells[axis] };
                    if lines.iter().all(|l| l[axis] == at) {
                        faces.push((side as u16 + 1, face));
                    }
                }
            }
        }
        faces.sort_unstable();
        let tag = |name: &str, value: i32, dim: u8| MeshTag {
            name: name.to_string(),
            value,
            dim,
        };
        let mut tags = vec![tag(volume_tag, 1, 3)];
        tags.extend((0..6).map(|side| tag(face_tags[side], 11 + side as i32, 2)));
        TetMesh {
            tags,
            vertices,
            tetrahedron_tags: vec![0; tetrahedra.len()],
            tetrahedra,
            face_tags: faces.iter().map(|&(tag, _)| tag).collect(),
            faces: faces.into_iter().map(|(_, face)| face).collect(),
            cell_fields: Vec::new(),
        }
    }

    /// Whether the arrays fit together as the type states: tags of valid names (not reserved)
    /// and dimensions 2 or 3, at most 65536; finite vertices; one volume tag per tetrahedron and
    /// one face tag per face; tetrahedra of four distinct vertices, positively oriented and in
    /// their canonical rotation; faces `[a, b, c]` with `a < b < c`, each a face of a
    /// tetrahedron, sorted by tag and vertices without repeats. Errors:
    /// [`MesherError::InvalidTag`] or [`MesherError::InvalidMesh`].
    pub fn validate(&self) -> Result<(), MesherError> {
        let bad = |m: String| Err(MesherError::InvalidMesh(m));
        if self.tags.len() > usize::from(u16::MAX) + 1 {
            return bad(format!("{} tags, at most 65536", self.tags.len()));
        }
        for t in &self.tags {
            contracts::check_tag_name(&t.name).map_err(MesherError::InvalidTag)?;
            if t.dim != 2 && t.dim != 3 {
                return bad(format!("the tag {:?} has the dimension {}", t.name, t.dim));
            }
        }
        if let Some(v) = (self.vertices.iter()).find(|v| !v.iter().all(|c| c.is_finite())) {
            return bad(format!("the vertex {v:?} is not finite"));
        }
        if self.tetrahedron_tags.len() != self.tetrahedra.len() {
            return bad(format!(
                "{} tetrahedron tags for {} tetrahedra",
                self.tetrahedron_tags.len(),
                self.tetrahedra.len()
            ));
        }
        if self.face_tags.len() != self.faces.len() {
            return bad(format!(
                "{} face tags for {} faces",
                self.face_tags.len(),
                self.faces.len()
            ));
        }
        let n = self.vertices.len() as u64;
        let dim = |t: u16| self.tags.get(t as usize).map(|t| t.dim);
        let mut sides = Vec::with_capacity(4 * self.tetrahedra.len());
        for (i, (t, &tag)) in (self.tetrahedra.iter().zip(&self.tetrahedron_tags)).enumerate() {
            if t.iter().any(|&v| u64::from(v) >= n) {
                return bad(format!(
                    "tetrahedron {i} {t:?} names a vertex which is not there"
                ));
            }
            if (0..4).any(|a| (a + 1..4).any(|b| t[a] == t[b])) {
                return bad(format!("tetrahedron {i} {t:?} repeats a vertex"));
            }
            if dim(tag) != Some(3) {
                return bad(format!(
                    "tetrahedron {i} has the tag {tag}, which is no volume tag"
                ));
            }
            let volume = volume6(t.map(|v| self.vertices[v as usize]));
            if volume.is_nan() || volume <= 0.0 {
                return bad(format!(
                    "tetrahedron {i} {t:?} is not positively oriented (6 V = {volume})"
                ));
            }
            if canonical_tetrahedron(*t) != *t {
                return bad(format!(
                    "tetrahedron {i} {t:?} is not in its canonical rotation"
                ));
            }
            sides.extend(tetrahedron_faces(*t));
        }
        sides.sort_unstable();
        let mut previous: Option<(u16, [u32; 3])> = None;
        for (f, &tag) in self.faces.iter().zip(&self.face_tags) {
            if previous.is_some_and(|p| p >= (tag, *f)) {
                return bad(format!(
                    "the face {f:?} of the tag {tag} is out of order or repeated (the faces are \
                     sorted by tag and vertices)"
                ));
            }
            previous = Some((tag, *f));
            if f[0] >= f[1] || f[1] >= f[2] || u64::from(f[2]) >= n {
                return bad(format!(
                    "the face {f:?} names a vertex which is not there, or is not ordered"
                ));
            }
            if dim(tag) != Some(2) {
                return bad(format!(
                    "the face {f:?} has the tag {tag}, which is no face tag"
                ));
            }
            if sides.binary_search(f).is_err() {
                return bad(format!("the tagged face {f:?} is no face of a tetrahedron"));
            }
        }
        Ok(())
    }

    /// The quality of the mesh; with a domain, also the wall deviation against its surfaces and
    /// the edge ratios against its size field (without one, a mesh read from a file, both are
    /// `None`). Errors unless the mesh is valid ([`TetMesh::validate`]).
    pub fn quality(&self, domain: Option<&VolumeDomain>) -> Result<TetQuality, MesherError> {
        self.validate()?;
        let x = |v: u32| self.vertices[v as usize];
        let (mut min, mut max, mut at_least_15) = (f64::INFINITY, 0.0f64, 0usize);
        let mut min_at = None;
        let limit = 15f64.to_radians();
        for t in &self.tetrahedra {
            let p = t.map(x);
            for angle in dihedral_angles(p) {
                if angle < min {
                    min = angle;
                    min_at = Some(centroid(p));
                }
                max = max.max(angle);
                at_least_15 += usize::from(angle >= limit);
            }
        }

        let pieces = self.pieces();
        let components = (pieces.iter().enumerate())
            .filter(|&(i, &p)| p as usize == i)
            .count();

        let wall_deviation = domain.map(|domain| self.wall_deviation(domain));
        let edge_ratio = domain.map(|domain| {
            let mut edges: Vec<[u32; 2]> = Vec::with_capacity(6 * self.tetrahedra.len());
            for t in &self.tetrahedra {
                for a in 0..4 {
                    for b in a + 1..4 {
                        edges.push([t[a].min(t[b]), t[a].max(t[b])]);
                    }
                }
            }
            edges.sort_unstable();
            edges.dedup();
            edges
                .iter()
                .fold([f64::INFINITY, 0.0], |[lo, hi], &[a, b]| {
                    let (p, q) = (x(a), x(b));
                    let d = sub(q, p);
                    let ratio = dot(d, d).sqrt() / (domain.size)(centroid([p, q]));
                    [lo.min(ratio), hi.max(ratio)]
                })
        });
        let angles = 6 * self.tetrahedra.len();
        Ok(TetQuality {
            tetrahedra: self.tetrahedra.len(),
            vertices: self.vertices.len(),
            min_dihedral_deg: min.to_degrees(),
            max_dihedral_deg: max.to_degrees(),
            min_dihedral_at: min_at,
            dihedral_15_share: at_least_15 as f64 / angles as f64,
            components,
            wall_deviation,
            edge_ratio,
            vessels: None,
        })
    }

    /// The mesh as a DMPlex on `comm`, held by process 0 (the meshes of the other processes are
    /// ignored, and may be empty), as [`TaggedMesh::to_dm`](crate::TaggedMesh::to_dm) makes one:
    /// the cells and vertices in the order of the arrays, one label per tag on every process,
    /// named after it, with its value on the tetrahedra (volume tags) or the faces (the points of
    /// height 1; face tags) of the tag. A cell's vertices are in PETSc's order, a tetrahedron of
    /// positive Jacobian determinant ([`Dm::check_geometry`]): the vertices 1 and 2 of the
    /// positively oriented tetrahedron swapped. Process 0 validates its mesh
    /// ([`TetMesh::validate`]) and sends the outcome and its tags to the others, so every process
    /// gets the same labels, or the same error. Collective.
    pub fn to_dm(&self, comm: &Comm) -> petsc::Result<Dm> {
        let root = comm.rank() == 0;
        let tags = agree_on_tags(comm, || self.validate().map(|()| self.tags.as_slice()))?;
        let (cells, coordinates): (Vec<Point>, Vec<f64>) = if root {
            (
                (self.tetrahedra.iter())
                    .flat_map(|t| [t[0], t[2], t[1], t[3]].map(|v| v as Point))
                    .collect(),
                self.vertices.iter().flatten().copied().collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut dm = Dm::plex_from_cells(comm, NAME, 3, 4, &cells, 3, &coordinates)?;
        for tag in &tags {
            dm.create_label(&tag.name)?;
        }
        if root {
            let cells = dm.height_stratum(0)?;
            for (i, &t) in self.tetrahedron_tags.iter().enumerate() {
                let tag = &tags[t as usize];
                dm.set_label_value(&tag.name, cells.start + i as Point, label_value(tag.value))?;
            }
            let mut faces = face_vertices(&dm)?;
            faces.sort_unstable();
            for (f, &t) in self.faces.iter().zip(&self.face_tags) {
                let tag = &tags[t as usize];
                // Validated: every tagged face is a face of a tetrahedron.
                let k = (faces.binary_search_by(|(v, _)| v.cmp(f)))
                    .expect("a tagged face is a face of a tetrahedron");
                dm.set_label_value(&tag.name, faces[k].1, label_value(tag.value))?;
            }
        }
        Ok(dm)
    }

    /// The mesh of the local points of a serial 3D DMPlex of tetrahedra (as
    /// [`TaggedMesh::from_dm`](crate::TaggedMesh::from_dm) reads a 2D one): the vertices in the
    /// order of the DMPlex, the tetrahedra in the order of its cells, positively oriented and
    /// canonical; one tag per label (but PETSc's own, [`contracts::RESERVED_TAGS`]), value and
    /// dimension (3 on cells, 2 on faces, both if the value marks both), sorted by name, value
    /// and dimension; the faces sorted by tag and vertices.
    ///
    /// Errors: [`MesherError::InvalidMesh`] for a DMPlex which is not three dimensional or has a
    /// cell which is no tetrahedron; [`MesherError::VolumeTags`] for a tetrahedron without
    /// exactly one volume tag; [`MesherError::InvalidTag`] for a label value beyond `i32`.
    pub fn from_dm(dm: &Dm) -> Result<TetMesh, MesherError> {
        let bad = |m: String| MesherError::InvalidMesh(m);
        if dm.dimension()? != 3 || dm.coordinate_dimension()? != 3 {
            return Err(bad("the DMPlex is not three dimensional".to_string()));
        }
        let (cells, faces, verts) = (
            dm.height_stratum(0)?,
            dm.height_stratum(1)?,
            dm.depth_stratum(0)?,
        );
        let xyz = dm.local_coordinates()?;
        if xyz.len() != 3 * verts.len() {
            return Err(bad(format!(
                "{} coordinates for {} vertices",
                xyz.len(),
                verts.len()
            )));
        }
        let vertices: Vec<P3> = xyz.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        let mut tetrahedra = Vec::with_capacity(cells.len());
        for c in cells.clone() {
            let v: Vec<u32> = (dm.closure(c)?.into_iter())
                .filter(|p| verts.contains(p))
                .map(|p| (p - verts.start) as u32)
                .collect();
            let &[a, b, d, e] = v.as_slice() else {
                return Err(bad(format!("cell {c} has {} vertices, not 4", v.len())));
            };
            let t = if volume6([a, b, d, e].map(|v| vertices[v as usize])) < 0.0 {
                [a, b, e, d]
            } else {
                [a, b, d, e]
            };
            tetrahedra.push(canonical_tetrahedron(t));
        }
        let mut face_of: Vec<[u32; 3]> = vec![[0; 3]; faces.len()];
        for (f, p) in face_vertices(dm)? {
            face_of[(p - faces.start) as usize] = f;
        }
        let classify = |p: Point| {
            if cells.contains(&p) {
                Some(3)
            } else {
                faces.contains(&p).then_some(2)
            }
        };
        let found = read_tags(dm, classify)?;
        let mut volume_tags: Vec<Vec<u16>> = vec![Vec::new(); tetrahedra.len()];
        let mut tagged: Vec<(u16, [u32; 3])> = Vec::new();
        for (i, (tag, points)) in found.iter().enumerate() {
            for &p in points {
                if tag.dim == 3 {
                    volume_tags[(p - cells.start) as usize].push(i as u16);
                } else {
                    tagged.push((i as u16, face_of[(p - faces.start) as usize]));
                }
            }
        }
        let tetrahedron_tags = (volume_tags.iter().enumerate())
            .map(|(tetrahedron, t)| match t.as_slice() {
                [tag] => Ok(*tag),
                _ => Err(MesherError::VolumeTags {
                    tetrahedron,
                    count: t.len(),
                }),
            })
            .collect::<Result<_, _>>()?;
        tagged.sort_unstable();
        Ok(TetMesh {
            tags: found.into_iter().map(|(tag, _)| tag).collect(),
            vertices,
            tetrahedra,
            tetrahedron_tags,
            face_tags: tagged.iter().map(|f| f.0).collect(),
            faces: tagged.into_iter().map(|f| f.1).collect(),
            cell_fields: Vec::new(),
        })
    }

    /// The piece of each tetrahedron (tetrahedra joined through the faces they share): the index
    /// of the first tetrahedron of its piece.
    pub(crate) fn pieces(&self) -> Vec<u32> {
        let mut faces: Vec<([u32; 3], u32)> = Vec::with_capacity(4 * self.tetrahedra.len());
        for (i, &t) in self.tetrahedra.iter().enumerate() {
            faces.extend(tetrahedron_faces(t).map(|f| (f, i as u32)));
        }
        faces.sort_unstable();
        let mut parent: Vec<u32> = (0..self.tetrahedra.len() as u32).collect();
        for w in faces.windows(2) {
            if w[0].0 == w[1].0 {
                let (a, b) = (root(&mut parent, w[0].1), root(&mut parent, w[1].1));
                parent[a.max(b) as usize] = a.min(b);
            }
        }
        (0..parent.len() as u32)
            .map(|i| root(&mut parent, i))
            .collect()
    }

    /// The largest `max_v |d_s(v)| / crease_tol_s` over the tagged faces, each against the
    /// surface of its tag for which it is smallest (see [`TetQuality`]); infinite for a face of a
    /// tag which no surface has. The crease tolerance is the one a face has to meet, and it is
    /// the tolerance itself on a surface with no crease.
    fn wall_deviation(&self, domain: &VolumeDomain) -> f64 {
        let mut worst = 0.0f64;
        for (f, &tag) in self.faces.iter().zip(&self.face_tags) {
            let points = f.map(|v| self.vertices[v as usize]);
            let deviation = (domain.all_surfaces())
                .filter(|s| s.tag == tag)
                .map(|s| {
                    (points.iter())
                        .map(|&p| (s.distance)(p).abs() / s.crease_tol)
                        .fold(0.0, f64::max)
                })
                .fold(f64::INFINITY, f64::min);
            worst = worst.max(deviation);
        }
        worst
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_tetrahedra_keep_the_orientation() {
        let p = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let x = |t: [u32; 4]| t.map(|v| p[v as usize]);
        // Every ordering of the vertices: the canonical one starts at 0, then at the smallest of
        // the rest, and has the orientation of the input.
        let mut seen = Vec::new();
        for a in 0..4u32 {
            for b in 0..4 {
                for c in 0..4 {
                    for d in 0..4 {
                        let t = [a, b, c, d];
                        if (0..4).any(|i| (i + 1..4).any(|j| t[i] == t[j])) {
                            continue;
                        }
                        let k = canonical_tetrahedron(t);
                        assert_eq!((k[0], k[1]), (0, 1), "{t:?} -> {k:?}");
                        assert_eq!(volume6(x(k)).signum(), volume6(x(t)).signum());
                        seen.push(k);
                    }
                }
            }
        }
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen, vec![[0, 1, 2, 3], [0, 1, 3, 2]]);
    }

    #[test]
    fn dihedral_angles_of_known_tetrahedra() {
        // The regular tetrahedron: acos(1/3) at every edge.
        let s = 1.0 / 2f64.sqrt();
        let regular = [
            [1.0, 0.0, -s],
            [-1.0, 0.0, -s],
            [0.0, 1.0, s],
            [0.0, -1.0, s],
        ];
        for a in dihedral_angles(regular) {
            assert!((a - (1.0f64 / 3.0).acos()).abs() <= 1e-12, "{a}");
        }
        // The corner of a cube: 90 degrees between the faces of the axes, acos(1 / sqrt(3))
        // between the slanted face and each of them.
        let corner = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let angles = dihedral_angles(corner).map(f64::to_degrees);
        let slanted = (1.0 / 3f64.sqrt()).acos().to_degrees();
        let expected = [90.0, 90.0, 90.0, slanted, slanted, slanted];
        for (a, e) in angles.iter().zip(expected) {
            assert!((a - e).abs() <= 1e-9, "{angles:?}");
        }
    }
}
