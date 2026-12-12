//! What several test binaries of `pde` share: the unit square and the unit cube meshes, the
//! libCEED context, test maps over the unit square (and at the vertices of 3D meshes), and the
//! studies of `testdata/studies` with their meshes and maps. Each binary uses some of it.
//!
//! The maps are test Zarr arrays over `unit_square.msh` with pixels of [`PIXEL`] um, the centre
//! of pixel (row 0, col 0) at ([`ORIGIN`], [`ORIGIN`]): [`PIXELS`] pixels cover [-0.05, 1.05] in
//! each direction. Every process writes its own copy into a directory of its own.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use ceed::{Ceed, DEFAULT_RESOURCE};
use contracts::{LengthUnit, MapSpec, MeshSource, SCENE_VERSION, Scene, Study, Units};
use maps::Maps;
use mesh::Mesh;
use petsc::Petsc;

/// The pixel size of the maps, in um.
pub const PIXEL: f64 = 0.01;
/// The centre of pixel (row 0, col 0), in x and in y.
pub const ORIGIN: f64 = -0.05;
/// The pixels which cover [-0.05, 1.05].
pub const PIXELS: usize = 111;

pub fn fixture(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/meshes")
        .join(file)
}

/// `unit_square.msh` (the square [0, 1] x [0, 1] um, area `domain`, edges `left`, `right`,
/// `top`, `bottom`), refined `refinements` times.
pub fn unit_square(p: &Petsc, refinements: u32) -> Mesh {
    fixture_mesh(p, "unit_square.msh", refinements)
}

/// The sides of [`unit_cube`]: x = 0, x = 1, y = 0, y = 1, z = 0, z = 1.
pub const CUBE_SIDES: [&str; 6] = ["left", "right", "bottom", "top", "front", "back"];

/// The unit cube [0, 1]^3 um of `cells`^3 cubes of six Kuhn tetrahedra each
/// ([`mesher::TetMesh::kuhn_box`]: volume `domain`, sides [`CUBE_SIDES`]), made on process 0 and
/// refined `refinements` times.
pub fn unit_cube(p: &Petsc, cells: u32, refinements: u32) -> Mesh {
    let generated = (p.comm().rank() == 0).then(|| {
        mesher::GeneratedMesh::Tetrahedra(mesher::TetMesh::kuhn_box(
            [0.0; 3], [1.0; 3], [cells; 3], "domain", CUBE_SIDES,
        ))
    });
    Mesh::from_generated(p, generated.as_ref(), refinements).unwrap()
}

/// The nominal mesh size of [`unit_cube`] of `cells`^3 cubes refined `refinements` times: the edge
/// of its cubes, `1 / (cells 2^refinements)` um.
pub fn unit_cube_size(cells: u32, refinements: u32) -> f64 {
    1.0 / f64::from(cells << refinements)
}

/// The Kuhn tetrahedra (six per cube, as [`mesher::TetMesh::kuhn_box`]) of the unit cubes
/// `cubes` (`[i, j, k]` the cube `[i, i + 1] x [j, j + 1] x [k, k + 1]` um), with their volume
/// tagged `domain` and each face of their boundary tagged `tag_of_face(centre, normal)` (its
/// centre, and its outward unit normal); made on process 0 by [`Mesh::from_generated`], not
/// refined. Cubes which touch only along an edge or at a vertex are one mesh there, without a
/// facet between them.
pub fn kuhn_cubes_tagged(
    p: &Petsc,
    cubes: &[[u32; 3]],
    tag_of_face: impl Fn([f64; 3], [f64; 3]) -> &'static str,
) -> Mesh {
    let generated = (p.comm().rank() == 0).then(|| {
        let mut size = [1; 3];
        for cube in cubes {
            for a in 0..3 {
                size[a] = size[a].max(cube[a] + 1);
            }
        }
        let sides = ["x0", "x1", "y0", "y1", "z0", "z1"];
        let grid = mesher::TetMesh::kuhn_box([0.0; 3], size.map(f64::from), size, "domain", sides);
        // The six tetrahedra of cube [i, j, k] of the grid, cube by cube with i fastest.
        let mut tetrahedra: Vec<[u32; 4]> = Vec::new();
        for &[i, j, k] in cubes {
            let first = 6 * (i + size[0] * (j + size[1] * k)) as usize;
            tetrahedra.extend_from_slice(&grid.tetrahedra[first..first + 6]);
        }
        // The vertices in use, numbered in their order, which keeps the tetrahedra canonical.
        let mut used: Vec<u32> = tetrahedra.iter().flatten().copied().collect();
        used.sort_unstable();
        used.dedup();
        let number = |v: u32| used.binary_search(&v).unwrap() as u32;
        let tetrahedra: Vec<[u32; 4]> = tetrahedra.iter().map(|t| t.map(number)).collect();
        let vertices: Vec<[f64; 3]> = used.iter().map(|&v| grid.vertices[v as usize]).collect();
        // The faces of one tetrahedron: the boundary, with the vertex opposite each.
        let mut faces: std::collections::BTreeMap<[u32; 3], (usize, u32)> = Default::default();
        for t in &tetrahedra {
            for o in 0..4 {
                let mut face = [0, 1, 2, 3].map(|i| t[i]);
                face.swap(o, 3);
                let mut face = [face[0], face[1], face[2]];
                face.sort_unstable();
                faces.entry(face).or_insert((0, t[o])).0 += 1;
            }
        }
        let mut names: Vec<&'static str> = Vec::new();
        let mut tagged: Vec<(u16, [u32; 3])> = Vec::new();
        for (face, (count, opposite)) in faces {
            if count != 1 {
                continue;
            }
            let x = face.map(|v| vertices[v as usize]);
            let d = |k: usize| [0, 1, 2].map(|c| x[k][c] - x[0][c]);
            let (u, v) = (d(1), d(2));
            let normal = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            // Turned away from the opposite vertex, of unit length.
            let away: f64 = (0..3)
                .map(|c| normal[c] * (x[0][c] - vertices[opposite as usize][c]))
                .sum();
            let length = normal.iter().map(|n| n * n).sum::<f64>().sqrt();
            let normal = normal.map(|n| n / length * away.signum());
            let centre = [0, 1, 2].map(|c| (x[0][c] + x[1][c] + x[2][c]) / 3.0);
            let name = tag_of_face(centre, normal);
            let index = names.iter().position(|&n| n == name).unwrap_or_else(|| {
                names.push(name);
                names.len() - 1
            });
            tagged.push((index as u16 + 1, face));
        }
        tagged.sort_unstable();
        let mut tags = vec![mesher::MeshTag {
            name: "domain".to_string(),
            value: 1,
            dim: 3,
        }];
        tags.extend(names.iter().enumerate().map(|(i, name)| mesher::MeshTag {
            name: name.to_string(),
            value: 11 + i as i32,
            dim: 2,
        }));
        mesher::GeneratedMesh::Tetrahedra(mesher::TetMesh {
            tags,
            vertices,
            tetrahedron_tags: vec![0; tetrahedra.len()],
            tetrahedra,
            face_tags: tagged.iter().map(|&(tag, _)| tag).collect(),
            faces: tagged.into_iter().map(|(_, face)| face).collect(),
            cell_fields: Vec::new(),
        })
    });
    Mesh::from_generated(p, generated.as_ref(), 0).unwrap()
}

/// The mesh `file` of `testdata/meshes`, refined `refinements` times.
pub fn fixture_mesh(p: &Petsc, file: &str, refinements: u32) -> Mesh {
    let scene = Scene {
        version: SCENE_VERSION.to_string(),
        dimension: 2,
        units: Units {
            length: LengthUnit::Um,
        },
        mesh: MeshSource::Gmsh {
            path: fixture(file),
        },
        maps: Vec::new(),
        slide: None,
    };
    Mesh::load(p, &scene, refinements, &mut |_| {}).unwrap()
}

pub fn ceed() -> Ceed {
    Ceed::new(DEFAULT_RESOURCE).unwrap()
}

/// A directory of this process for the maps of a test, removed when dropped.
pub struct Scratch(PathBuf);

impl Scratch {
    pub fn new(test: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("voxstrata-pde-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    /// The file `file` of the directory.
    pub fn path(&self, file: &str) -> PathBuf {
        self.0.join(file)
    }

    /// The map `id` of `f` at the pixel centres, `PIXELS` rows (y) and `cols` columns (x) from
    /// the origin.
    pub fn map(&self, id: &str, cols: usize, f: impl Fn([f64; 2]) -> f64) -> MapSpec {
        self.map_of_shape(id, PIXELS, cols, f)
    }

    /// The map `id` of `f` at the pixel centres, `rows` rows (y) and `cols` columns (x) from
    /// the origin.
    pub fn map_of_shape(
        &self,
        id: &str,
        rows: usize,
        cols: usize,
        f: impl Fn([f64; 2]) -> f64,
    ) -> MapSpec {
        self.map_on_grid(id, [rows, cols], PIXEL, [ORIGIN, ORIGIN], f)
    }

    /// The map `id` of `f` at the pixel centres of `rows` rows (y) and `cols` columns (x) of
    /// `pixel` um, the centre of pixel (row 0, col 0) at `origin` (`[x, y]`, um).
    pub fn map_on_grid(
        &self,
        id: &str,
        [rows, cols]: [usize; 2],
        pixel: f64,
        origin: [f64; 2],
        f: impl Fn([f64; 2]) -> f64,
    ) -> MapSpec {
        let values: Vec<f64> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (r, c)))
            .map(|(r, c)| f([origin[0] + c as f64 * pixel, origin[1] + r as f64 * pixel]))
            .collect();
        let path = self.0.join(format!("{id}.zarr"));
        let mut spec = maps::write_test_map(&path, &values, rows, cols, pixel, origin);
        spec.id = id.to_string();
        spec
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The map `id` of `f` for the cells of `mesh` on this process: on a 2D mesh the test raster
/// over the unit square in `scratch` (of `[x, y, 0]`), on a 3D mesh a map at the vertices.
pub fn map_of(scratch: &Scratch, mesh: &Mesh, id: &str, f: fn([f64; 3]) -> f64) -> Maps {
    if mesh.dimension() == 3 {
        let mut maps = Maps::default();
        maps.insert_vertices(maps::VertexMap::new(id, move |x| f([x[0], x[1], x[2]])));
        return maps;
    }
    read_maps(&[scratch.map(id, PIXELS, |[x, y]| f([x, y, 0.0]))], mesh)
}

/// The maps `specs`, read for the cells of this process.
pub fn read_maps(specs: &[MapSpec], mesh: &Mesh) -> Maps {
    let ids: Vec<&str> = specs.iter().map(|s| s.id.as_str()).collect();
    Maps::read(
        specs,
        &ids,
        mesh.local_bounds().expect("cells on every process"),
    )
    .unwrap()
}

/// The study `path` of `testdata/studies` with its mesh (refined as the study says) and its
/// zonation map `zonation` for the cells of this process: the raster of the scene in 2D, the
/// position between the walls of [`lobules::Lobules3d`] at the vertices for 3D lobules (as
/// `voxstrata run` computes it, under the id of their spec).
pub fn study(p: &Petsc, path: &str) -> (Study, Mesh, Maps) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/studies")
        .join(path);
    let study = Study::load(&path).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let mesh = Mesh::load(p, &scene, study.mesh.refinements, &mut |_| {}).unwrap();
    let maps = match &scene.mesh {
        MeshSource::Lobules(spec) if scene.dimension == 3 => {
            let lobules = lobules::Lobules3d::new(spec).unwrap();
            let mut maps = Maps::default();
            maps.insert_vertices(maps::VertexMap::new(&spec.zonation.map, move |x| {
                lobules.position([x[0], x[1], x[2]])
            }));
            maps
        }
        _ => Maps::read(&scene.maps, &["zonation"], mesh.local_bounds().unwrap()).unwrap(),
    };
    (study, mesh, maps)
}

/// The threads of the test: 1, unless it runs on more ([`test_support::on_threads`]).
pub fn parallel() -> parallel::Parallel {
    parallel::Parallel::new(test_support::threads()).unwrap()
}
