//! What several test binaries of `pde` share: the unit square and the unit cube meshes, the
//! libCEED context, and test maps over the unit square. Each binary uses some of it.
//!
//! The maps are test Zarr arrays over `unit_square.msh` with pixels of [`PIXEL`] um, the centre
//! of pixel (row 0, col 0) at ([`ORIGIN`], [`ORIGIN`]): [`PIXELS`] pixels cover [-0.05, 1.05] in
//! each direction. Every process writes its own copy into a directory of its own.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use ceed::{Ceed, DEFAULT_RESOURCE};
use contracts::{LengthUnit, MapSpec, MeshSource, SCENE_VERSION, Scene, Units};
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
        let dir = std::env::temp_dir().join(format!("slidesim-pde-{test}-{}", std::process::id()));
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

/// The threads of the test: 1, unless it runs on more ([`test_support::on_threads`]).
pub fn parallel() -> parallel::Parallel {
    parallel::Parallel::new(test_support::threads()).unwrap()
}
