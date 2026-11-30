//! A mesh of the mesher of either dimension, and its quality: what a run, `slidesim mesh` and the
//! browser build pass on without looking at the dimension.

use petsc::{Comm, Dm};
use serde::{Deserialize, Serialize};

use crate::{Quality, TaggedMesh, TetMesh, TetQuality};

/// A generated mesh: triangles in 2D ([`TaggedMesh`]), tetrahedra in 3D ([`TetMesh`]). As JSON
/// it is the mesh itself (untagged): a `TaggedMesh` (its `triangles`) or a `TetMesh` (its
/// `tetrahedra`), so the 2D `mesh.json` of `slidesim mesh` reads as before.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    }
}
