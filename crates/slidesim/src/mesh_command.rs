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
//! - `cells.vtu`: the cells for ParaView with their cell fields (the vessel meshes put
//!   `porosity` there), written only when the mesh carries one; `mesh.vtu` holds the same cells
//!   with their tags but no field of its own;
//! - `faces.vtu`: the tagged boundary entities for ParaView, on the points of the mesh (z = 0 in
//!   2D): the tagged edges in 2D (VTK_LINE), the tagged faces in 3D (VTK_TRIANGLE), one cell per
//!   entry of `edges` or `faces` (an entity of two tags is two cells), and one cell array per
//!   edge or face tag, named after it, with the value of the tag in its cells and NaN elsewhere;
//!   ASCII ([`faces_vtu`]);
//! - `quality.json`: its [`mesher::MeshQuality`]: in 2D the [`mesher::Quality`] (the numbers of
//!   triangles and vertices, the smallest angle in degrees, the smallest and mean SICN), in 3D
//!   the [`mesher::TetQuality`] (the numbers of tetrahedra and vertices, the smallest and
//!   largest dihedral angle in degrees and where the smallest is, the share of the dihedral
//!   angles of at least 15 degrees, the number of pieces, and for a generated mesh the wall
//!   deviation against the tolerance, and for a mesh of vessel trees the [`mesher::VesselReport`]);
//!   for a generated mesh the smallest and largest ratio of an edge length to the size field;
//! - `terminals.json`: for a mesh of vessel trees, one [`mesher::TerminalRow`] per terminal:
//!   where it is, the radius and area of the terminal itself, the radius and the meshed face
//!   area of the bead which stands in for it, and whether the radius cutoff dropped its branch.
//!
//! The quality is printed in one line ([`quality_line`]), as a run prints it for a generated
//! mesh; before it, for 3D lobules, one line per step of the mesher as it ends (see
//! [`mesher::generate_volume`]), as a run prints them too.

use std::fmt::Write;
use std::path::Path;

use anyhow::{Context, Result};
use contracts::Scene;
use mesh::Mesh;
use mesher::{GeneratedMesh, MeshQuality, MeshTag};
use petsc::Petsc;
use simulation::quality_line;
use simulation::vtu::CellWriter;

/// Writes the mesh of the scene `scene_path` into the directory `out` (created if missing; see
/// the module documentation) and prints its quality. On one process.
pub(crate) fn mesh(petsc: &Petsc, scene_path: &Path, out: &Path) -> Result<()> {
    let scene = Scene::load(scene_path).context("cannot load the scene")?;
    let (generated, quality) = mesh::mesh_serial(petsc, &scene, &mut |line| println!("{line}"))
        .context("cannot make the mesh")?;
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
    write("faces.vtu", faces_vtu(&generated))?;
    if let Some(text) = cells_vtu(&generated) {
        write("cells.vtu", text)?;
    }
    if let MeshQuality::Tetrahedra(tet) = &quality
        && let Some(vessels) = &tet.vessels
    {
        write(
            "terminals.json",
            serde_json::to_string_pretty(&vessels.rows)? + "\n",
        )?;
    }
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

/// The tagged boundary entities of `generated` as an ASCII VTU file (see the module
/// documentation): the tagged edges of a 2D mesh as lines (VTK type 3), the tagged faces of a 3D
/// mesh as triangles (VTK type 5), on all points of the mesh.
/// The cells of `generated` with their cell fields as an ASCII VTU file, or `None` when the
/// mesh carries no cell field. `mesh.vtu` holds the same cells with their tags, but it goes
/// through PETSc and carries no field of its own; this file is written straight from the mesh,
/// so a cell array here is in the order the mesh states.
fn cells_vtu(generated: &GeneratedMesh) -> Option<String> {
    match generated {
        GeneratedMesh::Triangles(_) => None,
        GeneratedMesh::Tetrahedra(m) if m.cell_fields.is_empty() => None,
        GeneratedMesh::Tetrahedra(m) => Some(unstructured_grid(
            &m.tags,
            3,
            &m.vertices,
            &m.tetrahedra,
            &m.tetrahedron_tags,
            10,
            &m.cell_fields,
        )),
    }
}

fn faces_vtu(generated: &GeneratedMesh) -> String {
    match generated {
        GeneratedMesh::Triangles(m) => unstructured_grid(
            &m.tags,
            1,
            &(m.vertices.iter())
                .map(|&[x, y]| [x, y, 0.0])
                .collect::<Vec<_>>(),
            &m.edges,
            &m.edge_tags,
            3,
            &[],
        ),
        GeneratedMesh::Tetrahedra(m) => {
            unstructured_grid(&m.tags, 2, &m.vertices, &m.faces, &m.face_tags, 5, &[])
        }
    }
}

/// An ASCII VTU file of the cells `cells` (of the VTK type `vtk_type`) on the points `points`,
/// with one Float64 cell array per tag of `tags` of the dimension `dim`, named after it (the
/// value of the tag in the cells whose index in `cell_tags` is its own, NaN in the others), and
/// one more per entry of `fields`, which holds one value per cell.
fn unstructured_grid<const N: usize>(
    tags: &[MeshTag],
    dim: u8,
    points: &[[f64; 3]],
    cells: &[[u32; N]],
    cell_tags: &[u16],
    vtk_type: u8,
    fields: &[(String, Vec<f64>)],
) -> String {
    let mut s = String::new();
    // Writing into a String does not fail.
    let mut w = |text: std::fmt::Arguments| s.write_fmt(text).unwrap();
    w(format_args!(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" \
         byte_order=\"LittleEndian\">\n<UnstructuredGrid>\n<Piece NumberOfPoints=\"{}\" \
         NumberOfCells=\"{}\">\n",
        points.len(),
        cells.len()
    ));
    w(format_args!(
        "<Points>\n<DataArray type=\"Float64\" Name=\"Position\" NumberOfComponents=\"3\" \
         format=\"ascii\">\n"
    ));
    for [x, y, z] in points {
        w(format_args!("{x} {y} {z}\n"));
    }
    w(format_args!("</DataArray>\n</Points>\n<Cells>\n"));
    w(format_args!(
        "<DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n"
    ));
    for cell in cells {
        let line: Vec<String> = cell.iter().map(u32::to_string).collect();
        w(format_args!("{}\n", line.join(" ")));
    }
    w(format_args!(
        "</DataArray>\n<DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n"
    ));
    for k in 1..=cells.len() {
        w(format_args!("{}\n", k * N));
    }
    w(format_args!(
        "</DataArray>\n<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n"
    ));
    for _ in cells {
        w(format_args!("{vtk_type}\n"));
    }
    w(format_args!("</DataArray>\n</Cells>\n<CellData>\n"));
    for (k, tag) in tags.iter().enumerate().filter(|(_, t)| t.dim == dim) {
        w(format_args!(
            "<DataArray type=\"Float64\" Name=\"{}\" format=\"ascii\">\n",
            xml_attribute(&tag.name)
        ));
        for &t in cell_tags {
            if usize::from(t) == k {
                w(format_args!("{}\n", tag.value));
            } else {
                w(format_args!("NaN\n"));
            }
        }
        w(format_args!("</DataArray>\n"));
    }
    for (name, values) in fields {
        w(format_args!(
            "<DataArray type=\"Float64\" Name=\"{}\" format=\"ascii\">\n",
            xml_attribute(name)
        ));
        for value in values {
            w(format_args!("{value}\n"));
        }
        w(format_args!("</DataArray>\n"));
    }
    w(format_args!(
        "</CellData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n"
    ));
    s
}

/// `text` as the value of an XML attribute in double quotes.
fn xml_attribute(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
