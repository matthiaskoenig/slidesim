//! `slidesim mesh`: the mesh of a scene, to look at and to reuse.
//!
//! Makes the mesh of a `scene/1` on one process ([`mesh::mesh_serial`]: a gmsh file read and
//! converted, or the polygons or lobules meshed; 2D or 3D, as the scene) and writes into the
//! output directory:
//!
//! - `mesh.json`: the [`GeneratedMesh`] as JSON, the coarse mesh a run makes of the scene: in 2D
//!   a [`mesher::TaggedMesh`] (`tags`, `vertices`, `triangles`, `triangle_tags`, `edges`,
//!   `edge_tags`), in 3D a [`mesher::TetMesh`] (`tags`, `vertices`, `tetrahedra`,
//!   `tetrahedron_tags`, `faces`, `face_tags`);
//! - `mesh.vtu`: the mesh for ParaView, one cell array per tag of the cells (the area tags in
//!   2D, the volume tags in 3D), named after it, with the value of the tag in its cells and NaN
//!   elsewhere;
//! - `quality.json`: its [`mesher::MeshQuality`]: in 2D the [`mesher::Quality`] (the numbers of
//!   triangles and vertices, the smallest angle in degrees, the smallest and mean SICN), in 3D
//!   the [`mesher::TetQuality`] (the numbers of tetrahedra and vertices, the smallest and
//!   largest dihedral angle in degrees and where the smallest is, the share of the dihedral
//!   angles of at least 15 degrees, the number of pieces, and for a generated mesh the wall
//!   deviation against the tolerance); for a generated mesh the smallest and largest ratio of an
//!   edge length to the size field.
//!
//! The quality is printed in one line ([`quality_line`]), as a run prints it for a generated
//! mesh.

use std::path::Path;

use anyhow::{Context, Result};
use contracts::Scene;
use mesh::Mesh;
use mesher::GeneratedMesh;
use petsc::Petsc;
use simulation::quality_line;
use simulation::vtu::CellWriter;

/// Writes the mesh of the scene `scene_path` into the directory `out` (created if missing; see
/// the module documentation) and prints its quality. On one process.
pub(crate) fn mesh(petsc: &Petsc, scene_path: &Path, out: &Path) -> Result<()> {
    let scene = Scene::load(scene_path).context("cannot load the scene")?;
    let (generated, quality) = mesh::mesh_serial(petsc, &scene).context("cannot make the mesh")?;
    std::fs::create_dir_all(out)
        .with_context(|| format!("cannot create the output directory {}", out.display()))?;
    let write = |name: &str, text: String| {
        let path = out.join(name);
        std::fs::write(&path, text).with_context(|| format!("cannot write {}", path.display()))
    };
    write("mesh.json", serde_json::to_string(&generated)? + "\n")?;
    write(
        "quality.json",
        serde_json::to_string_pretty(&quality)? + "\n",
    )?;
    let path = out.join("mesh.vtu");
    write_cells(petsc, &generated, &path)
        .with_context(|| format!("cannot write {}", path.display()))?;
    println!("{}", quality_line(&quality));
    Ok(())
}

/// Writes `generated` as the VTU file `path`: the coarse mesh a run makes of it, one cell array
/// per tag of its cells (of the dimension of the mesh) with the value of the tag in its cells,
/// NaN elsewhere.
fn write_cells(petsc: &Petsc, generated: &GeneratedMesh, path: &Path) -> Result<()> {
    let mesh = Mesh::from_generated(petsc, Some(generated), 0)?;
    let coarse = &mesh.levels()[0];
    let dim = generated.dimension();
    let names: Vec<String> = mesh
        .tags()
        .iter()
        .filter(|t| usize::from(t.dim) == dim)
        .map(|t| t.name.clone())
        .collect();
    let cells = coarse.height_stratum(0)?;
    let mut table = vec![f64::NAN; cells.len() * names.len()];
    for (k, name) in names.iter().enumerate() {
        for value in coarse.label_values(name)? {
            for p in coarse.stratum_points(name, value)? {
                if cells.contains(&p) {
                    table[(p - cells.start) as usize * names.len() + k] = value as f64;
                }
            }
        }
    }
    let local: Vec<usize> = (0..cells.len()).collect();
    CellWriter::new(coarse, names)?.write(&local, &table, path)
}
