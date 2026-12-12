//! A mesh of the mesher of either dimension, and its quality: what a run, `voxstrata mesh` and the
//! browser build pass on without looking at the dimension.

use std::fmt;

use petsc::{Comm, Dm};
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::{MeshTag, Quality, TaggedMesh, TetMesh, TetQuality};

/// A generated mesh: triangles in 2D ([`TaggedMesh`]), tetrahedra in 3D ([`TetMesh`]). As JSON
/// it is the mesh itself (untagged): a `TaggedMesh` (its `triangles`) or a `TetMesh` (its
/// `tetrahedra`), so the 2D `mesh.json` of `voxstrata mesh` reads as before.
///
/// It is read in one pass by the key `triangles` or `tetrahedra` (rather than by trying each
/// variant on a buffered copy of the document, as serde's untagged enums do): an error names the
/// field and, from JSON, its position, and a large mesh is not held twice. A field of the other
/// dimension, an unknown or repeated field, and a vertex of the other dimension are errors.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum GeneratedMesh {
    Triangles(TaggedMesh),
    Tetrahedra(TetMesh),
}

/// The quality of a [`GeneratedMesh`], as JSON the quality itself (untagged).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum MeshQuality {
    Triangles(Quality),
    Tetrahedra(TetQuality),
}

impl GeneratedMesh {
    /// The topological dimension: 2 for triangles, 3 for tetrahedra.
    pub fn dimension(&self) -> usize {
        match self {
            GeneratedMesh::Triangles(_) => 2,
            GeneratedMesh::Tetrahedra(_) => 3,
        }
    }
}

/// The fields of a [`TaggedMesh`] and of a [`TetMesh`].
#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum Field {
    Tags,
    Vertices,
    Triangles,
    TriangleTags,
    Edges,
    EdgeTags,
    Tetrahedra,
    TetrahedronTags,
    Faces,
    FaceTags,
    CellFields,
}

/// The vertices of a mesh of either dimension: of the first one's dimension, `None` if there are
/// none.
enum Vertices {
    None,
    Two(Vec<[f64; 2]>),
    Three(Vec<[f64; 3]>),
}

/// A vertex of 2 or 3 coordinates.
enum Vertex {
    Two([f64; 2]),
    Three([f64; 3]),
}

impl<'de> Deserialize<'de> for Vertex {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Vertex, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Vertex;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a vertex of 2 or 3 coordinates")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vertex, A::Error> {
                let mut x = [0.0; 3];
                for (i, xi) in x.iter_mut().take(2).enumerate() {
                    *xi = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                }
                let Some(z) = seq.next_element()? else {
                    return Ok(Vertex::Two([x[0], x[1]]));
                };
                x[2] = z;
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(4, &self));
                }
                Ok(Vertex::Three(x))
            }
        }
        d.deserialize_seq(V)
    }
}

impl<'de> Deserialize<'de> for Vertices {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Vertices, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Vertices;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an array of vertices of 2 or 3 coordinates")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vertices, A::Error> {
                let mut vertices = Vertices::None;
                let mut i = 0;
                while let Some(v) = seq.next_element::<Vertex>()? {
                    match (&mut vertices, v) {
                        (Vertices::None, Vertex::Two(v)) => vertices = Vertices::Two(vec![v]),
                        (Vertices::None, Vertex::Three(v)) => vertices = Vertices::Three(vec![v]),
                        (Vertices::Two(all), Vertex::Two(v)) => all.push(v),
                        (Vertices::Three(all), Vertex::Three(v)) => all.push(v),
                        (_, v) => {
                            let n = if matches!(v, Vertex::Two(_)) { 2 } else { 3 };
                            return Err(de::Error::custom(format!(
                                "vertex {i} has {n} coordinates, vertex 0 has {}",
                                5 - n
                            )));
                        }
                    }
                    i += 1;
                }
                Ok(vertices)
            }
        }
        d.deserialize_seq(V)
    }
}

impl<'de> Deserialize<'de> for GeneratedMesh {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<GeneratedMesh, D::Error> {
        d.deserialize_map(MeshVisitor)
    }
}

struct MeshVisitor;

/// The field `value` of `name`, read once.
fn once<'de, A: MapAccess<'de>, T: Deserialize<'de>>(
    map: &mut A,
    value: &mut Option<T>,
    name: &'static str,
) -> Result<(), A::Error> {
    if value.is_some() {
        return Err(de::Error::duplicate_field(name));
    }
    *value = Some(map.next_value()?);
    Ok(())
}

impl<'de> Visitor<'de> for MeshVisitor {
    type Value = GeneratedMesh;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a mesh of triangles or of tetrahedra")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<GeneratedMesh, A::Error> {
        let mut tags: Option<Vec<MeshTag>> = None;
        let mut vertices: Option<Vertices> = None;
        let mut triangles: Option<Vec<[u32; 3]>> = None;
        let mut triangle_tags: Option<Vec<u16>> = None;
        let mut edges: Option<Vec<[u32; 2]>> = None;
        let mut edge_tags: Option<Vec<u16>> = None;
        let mut tetrahedra: Option<Vec<[u32; 4]>> = None;
        let mut tetrahedron_tags: Option<Vec<u16>> = None;
        let mut faces: Option<Vec<[u32; 3]>> = None;
        let mut face_tags: Option<Vec<u16>> = None;
        let mut cell_fields: Option<Vec<(String, Vec<f64>)>> = None;
        while let Some(field) = map.next_key::<Field>()? {
            match field {
                Field::Tags => once(&mut map, &mut tags, "tags")?,
                Field::Vertices => once(&mut map, &mut vertices, "vertices")?,
                Field::Triangles => once(&mut map, &mut triangles, "triangles")?,
                Field::TriangleTags => once(&mut map, &mut triangle_tags, "triangle_tags")?,
                Field::Edges => once(&mut map, &mut edges, "edges")?,
                Field::EdgeTags => once(&mut map, &mut edge_tags, "edge_tags")?,
                Field::Tetrahedra => once(&mut map, &mut tetrahedra, "tetrahedra")?,
                Field::TetrahedronTags => {
                    once(&mut map, &mut tetrahedron_tags, "tetrahedron_tags")?
                }
                Field::Faces => once(&mut map, &mut faces, "faces")?,
                Field::FaceTags => once(&mut map, &mut face_tags, "face_tags")?,
                Field::CellFields => once(&mut map, &mut cell_fields, "cell_fields")?,
            }
        }
        fn need<T, E: de::Error>(value: Option<T>, name: &'static str) -> Result<T, E> {
            value.ok_or_else(|| de::Error::missing_field(name))
        }
        /// An error if one of `names` (with whether it is present) is present, in a mesh of the
        /// dimension `dim`, which does not have these fields.
        fn foreign<E: de::Error, const N: usize>(
            names: [(&str, bool); N],
            dim: usize,
        ) -> Result<(), E> {
            match names.iter().find(|(_, present)| *present) {
                Some((name, _)) => Err(E::custom(format!(
                    "the field `{name}` in a mesh of dimension {dim}"
                ))),
                None => Ok(()),
            }
        }
        let tags = need(tags, "tags")?;
        let vertices = need(vertices, "vertices")?;
        match (triangles, tetrahedra) {
            (Some(triangles), None) => {
                foreign::<A::Error, _>(
                    [
                        ("tetrahedron_tags", tetrahedron_tags.is_some()),
                        ("faces", faces.is_some()),
                        ("face_tags", face_tags.is_some()),
                    ],
                    2,
                )?;
                foreign::<A::Error, _>([("cell_fields", cell_fields.is_some())], 2)?;
                let vertices = match vertices {
                    Vertices::None => Vec::new(),
                    Vertices::Two(v) => v,
                    Vertices::Three(_) => {
                        return Err(de::Error::custom(
                            "vertices of 3 coordinates in a mesh of triangles",
                        ));
                    }
                };
                Ok(GeneratedMesh::Triangles(TaggedMesh {
                    tags,
                    vertices,
                    triangles,
                    triangle_tags: need(triangle_tags, "triangle_tags")?,
                    edges: need(edges, "edges")?,
                    edge_tags: need(edge_tags, "edge_tags")?,
                }))
            }
            (None, Some(tetrahedra)) => {
                foreign::<A::Error, _>(
                    [
                        ("triangle_tags", triangle_tags.is_some()),
                        ("edges", edges.is_some()),
                        ("edge_tags", edge_tags.is_some()),
                    ],
                    3,
                )?;
                let vertices = match vertices {
                    Vertices::None => Vec::new(),
                    Vertices::Three(v) => v,
                    Vertices::Two(_) => {
                        return Err(de::Error::custom(
                            "vertices of 2 coordinates in a mesh of tetrahedra",
                        ));
                    }
                };
                Ok(GeneratedMesh::Tetrahedra(TetMesh {
                    tags,
                    vertices,
                    tetrahedra,
                    tetrahedron_tags: need(tetrahedron_tags, "tetrahedron_tags")?,
                    faces: need(faces, "faces")?,
                    face_tags: need(face_tags, "face_tags")?,
                    cell_fields: cell_fields.unwrap_or_default(),
                }))
            }
            (Some(_), Some(_)) => Err(de::Error::custom(
                "a mesh has triangles or tetrahedra, not both",
            )),
            (None, None) => Err(de::Error::custom(
                "a mesh has `triangles` (2D) or `tetrahedra` (3D)",
            )),
        }
    }
}

/// The mesh `mesh` of process 0 as a DMPlex on `comm` ([`TaggedMesh::to_dm`] or
/// [`TetMesh::to_dm`]): process 0 sends its dimension to the others, which build the DMPlex of
/// an empty mesh of it (their `mesh` is ignored, and may be `None`). Collective.
///
/// Panics if process 0 has no mesh.
pub fn generated_to_dm(mesh: Option<&GeneratedMesh>, comm: &Comm) -> petsc::Result<Dm> {
    let root = comm.rank() == 0;
    assert!(
        !root || mesh.is_some(),
        "process 0 holds the mesh of generated_to_dm"
    );
    let mut dimension = Vec::new();
    if let Some(mesh) = mesh.filter(|_| root) {
        dimension.push(mesh.dimension() as u8);
    }
    comm.broadcast_bytes(0, &mut dimension)?;
    match (mesh.filter(|_| root), dimension.as_slice()) {
        (Some(GeneratedMesh::Triangles(m)), _) => m.to_dm(comm),
        (Some(GeneratedMesh::Tetrahedra(m)), _) => m.to_dm(comm),
        (None, [2]) => empty_triangles().to_dm(comm),
        (None, [3]) => empty_tetrahedra().to_dm(comm),
        (None, d) => Err(petsc::Error {
            code: petsc::sys::PETSC_ERR_ARG_WRONG,
            message: format!("process 0 sent the dimension {d:?}, not 2 or 3"),
        }),
    }
}

fn empty_triangles() -> TaggedMesh {
    TaggedMesh {
        tags: Vec::new(),
        vertices: Vec::new(),
        triangles: Vec::new(),
        triangle_tags: Vec::new(),
        edges: Vec::new(),
        edge_tags: Vec::new(),
    }
}

fn empty_tetrahedra() -> TetMesh {
    TetMesh {
        tags: Vec::new(),
        vertices: Vec::new(),
        tetrahedra: Vec::new(),
        tetrahedron_tags: Vec::new(),
        faces: Vec::new(),
        face_tags: Vec::new(),
        cell_fields: Vec::new(),
    }
}
