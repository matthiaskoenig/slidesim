//! Meshes as distributed DMPlex, with named tags and a uniform refinement hierarchy.
//!
//! [`Mesh::load`] makes the mesh of a [`Scene`]: it reads a gmsh file into a DMPlex whose labels
//! carry the gmsh physical names (`-dm_plex_gmsh_use_regions`), or, for the `polygons` and
//! `lobules` sources, process 0 meshes the tagged polygons or the lobules (2D or 3D) with the
//! [`mesher`] and turns the [`GeneratedMesh`] (triangles or tetrahedra) into a DMPlex with one
//! label per tag ([`Mesh::from_generated`]).
//! The rest is the same for every source ([`Mesh::from_dm`]): it splits each vertex where the
//! boundary of a 2D mesh touches itself into one vertex per fan of its cells (see
//! [`Mesh::load`]), distributes the mesh over the processes
//! (`DMPlexDistribute`, no overlap) and refines it uniformly (`DMRefine`). The graph partitioner
//! PT-Scotch decides which process owns which cell, if PETSc has it (see [`PARTITIONER`]). The
//! levels, coarse first, are linked for multigrid (`DMSetCoarseDM`). The labels of the physical
//! names (or of the tags of the mesher) are the mesh's [`Tag`]s; they survive distribution and
//! refinement, so every level has them.
//!
//! The numbering of the points of a distributed mesh depends on the partition. What does not:
//! the element ids ([`Mesh::element_ids`], the number of each coarse cell in the undistributed
//! mesh, carried through the distribution) and the fine element ids of the refined cells
//! ([`Mesh::fine_element_id`]). On them rests the canonical finest mesh on process 0
//! ([`Mesh::canonical`], the same for any number of processes) and the gathers of values into
//! its order ([`Mesh::gather_vertex_values`], [`Mesh::gather_element_values`]).
//!
//! A tag is data from the mesh file or the scene: this crate knows no tag names.

use std::cell::OnceCell;
use std::cmp::max;
use std::ops::Range;
use std::path::{Path, PathBuf};

use contracts::{ContractError, MeshSource, Polygons, Scene};
use lobules::{LobuleError, Lobules, Lobules3d};
use mesher::{Domain, GeneratedMesh, MeshQuality, Size, TaggedMesh, TetMesh, generated_to_dm};
use petsc::{Comm, Dm, Petsc, Point};

mod canonical;
mod split;

pub use canonical::{CanonicalMesh, CanonicalTag, ElementRows};

/// The name of the DM of a mesh.
const NAME: &str = "mesh";

/// The PETSc option which names the labels of a gmsh mesh after its physical names.
const USE_REGIONS: &str = "-dm_plex_gmsh_use_regions";

/// The partitioner which distributes the mesh, if PETSc has it: PT-Scotch keeps the cells of a
/// process together, so few faces are shared between processes (a small edge cut, little
/// communication). Without it, PETSc's `simple` partitioner splits the cells by their number in
/// the file, which scatters them. The option `-petscpartitioner_type` selects another.
///
/// A PT-Scotch partition is reproducible: the same mesh file on the same number of processes gives
/// the same partition, in every run and every time in a run. That takes PT-Scotch built without
/// threads (`THREADS=OFF`, whose routines may depend on the scheduling) and with its
/// deterministic algorithms with a fixed random seed (`SCOTCH_DETERMINISTIC=FULL`), as
/// `scripts/deps/build-native.sh` builds it, and its random generator reset before each
/// partitioning ([`Petsc::reset_partitioner_random`]). The environment variables
/// `SCOTCH_DETERMINISTIC=0` or `SCOTCH_RANDOM_FIXED_SEED=0` would undo the build options.
pub const PARTITIONER: &str = "ptscotch";

/// The partitioner without [`PARTITIONER`].
const FALLBACK_PARTITIONER: &str = "simple";

/// A named part of the mesh: a gmsh physical group, or a tag of the mesher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tag {
    /// The physical name, which is also the name of the DMPlex label.
    pub name: String,
    /// The topological dimension of the points it marks: 2 for areas and 1 for edges in 2D, 3
    /// for volumes and 2 for faces in 3D.
    pub dim: u8,
}

#[derive(Debug, thiserror::Error)]
pub enum MeshError {
    #[error("mesh file not found: {}", .path.display())]
    NotFound { path: PathBuf },
    #[error("cannot read mesh {}: {source}", .path.display())]
    Read { path: PathBuf, source: petsc::Error },
    #[error("mesh {} has dimension {mesh}, but the scene has dimension {scene}", .path.display())]
    Dimension {
        path: PathBuf,
        mesh: usize,
        scene: u8,
    },
    #[error("mesh has no tag '{name}'; available: {}", .available.join(", "))]
    UnknownTag {
        name: String,
        available: Vec<String>,
    },
    /// The source of the scene cannot be meshed: the polygons file cannot be read, or the
    /// mesher rejects the polygons or the lobules (the message names the file, if there is one,
    /// and where in um), or a gmsh mesh read on one process cannot be converted, or the scene
    /// has polygons in 3D.
    #[error("{message}")]
    Mesher { message: String },
    /// A gather onto process 0 ([`Mesh::canonical`], [`Mesh::gather_vertex_values`],
    /// [`Mesh::gather_element_values`]) failed: its arguments do not fit the mesh on some
    /// process, or PETSc failed on one (the message of the lowest such process). The same on
    /// every process.
    #[error("gather onto process 0: {0}")]
    Gather(String),
    /// The distribution of the mesh over the processes lost cells: a cell of the distributed
    /// mesh comes from no cell of the coarse one. The same on every process.
    #[error("cannot distribute the mesh: {0}")]
    Distribute(String),
    #[error(transparent)]
    Petsc(#[from] petsc::Error),
}

impl MeshError {
    /// Whether every process has this error, with the same message, at the same point (of
    /// [`Mesh::load`], [`Mesh::from_generated`] or a gather of the mesh): [`MeshError::NotFound`]
    /// and [`MeshError::Mesher`] (process 0 finds them and tells the others),
    /// [`MeshError::Dimension`] (every process reads the dimension of the same mesh),
    /// [`MeshError::Gather`] and [`MeshError::Distribute`] (the processes agree on them). After
    /// such an error no process waits for another, so a caller may end each process alone. A
    /// PETSc error, or one of reading (the collective read may fail on one process only), may be
    /// on some processes only.
    pub fn is_collective(&self) -> bool {
        matches!(
            self,
            MeshError::NotFound { .. }
                | MeshError::Dimension { .. }
                | MeshError::Mesher { .. }
                | MeshError::Gather(_)
                | MeshError::Distribute(_)
        )
    }
}

/// A distributed mesh and its uniform refinements.
#[derive(Debug)]
pub struct Mesh {
    /// Coarse first; never empty.
    levels: Vec<Dm>,
    /// Sorted by name.
    tags: Vec<Tag>,
    /// See [`Mesh::local_bounds`].
    bounds: Option<[[f64; 2]; 2]>,
    /// The topological dimension.
    dim: usize,
    /// See [`Mesh::generated`].
    generated: Option<(GeneratedMesh, MeshQuality)>,
    /// See [`Mesh::element_ids`].
    element_ids: Vec<u64>,
    /// The order of [`Mesh::gather_vertex_values`], made with the first canonical mesh.
    vertex_order: OnceCell<canonical::VertexOrder>,
    /// See [`Mesh::partitioner`].
    partitioner: String,
}

/// How a mesh is split over the processes ([`Mesh::partition`]): the partitioner, and over the
/// processes the fewest and the most vertices of the finest level a process owns (essential ones
/// included, where the rows of a field leave them out) and the size of its halo: the vertices it
/// exchanges with other processes in a scatter of a vector (to and from its local vector), those
/// it has as ghosts and receives, and those it owns and sends, once to each process which has
/// them as ghosts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partition {
    /// See [`Mesh::partitioner`].
    pub partitioner: String,
    /// `[fewest, most]` owned vertices of the finest level of a process.
    pub owned_vertices: [usize; 2],
    /// `[fewest, most]` vertices of the finest level in the halo of a process.
    pub halo_vertices: [usize; 2],
}

impl Partition {
    /// The imbalance of the owned vertices and of the halo: the most over the fewest, 1 where
    /// every process has as many (one process, which has no halo), and `None` where a process has
    /// none and another has some.
    pub fn imbalance(&self) -> [Option<f64>; 2] {
        [self.owned_vertices, self.halo_vertices].map(|[fewest, most]| match (fewest, most) {
            (_, 0) => Some(1.0),
            (0, _) => None,
            (fewest, most) => Some(most as f64 / fewest as f64),
        })
    }
}

impl Mesh {
    /// Makes the mesh of `scene`, distributes it over the processes of `petsc` and refines it
    /// uniformly `refinements` times; `log` gets the progress lines of the mesher on process 0
    /// (see [`mesh_serial`]). Collective.
    ///
    /// A gmsh source is read by process 0. For a `polygons` or a `lobules` source, process 0
    /// alone meshes the polygons file (with the size field of the scene) or the lobules (2D or
    /// 3D, after the dimension of the scene) with the [`mesher`] ([`mesh_serial`]), sends the
    /// outcome to the others, and the [`GeneratedMesh`] becomes the coarse mesh
    /// ([`Mesh::from_generated`]); process 0 keeps it and its quality ([`Mesh::generated`]).
    /// Then [`Mesh::from_dm`].
    ///
    /// A vertex of a 2D mesh where the boundary touches itself (two holes, or a hole and the
    /// outer boundary, meeting at one point) is split first into one vertex per fan of its
    /// cells (cells joined by the edges at the vertex), at the same coordinates: a point contact
    /// is an aperture of zero width, through which no field passes, so fields are discontinuous
    /// there. Every cell and edge keeps its tags, the copies of a vertex the tags of the vertex.
    /// A mesh without such a vertex is used as is, and so is every 3D mesh: the mesher's
    /// clearance of `2 wall_um` keeps its tubes apart and off the lateral border.
    ///
    /// Errors (on every process): [`MeshError::NotFound`] if process 0 finds no file at
    /// the gmsh path of the scene, [`MeshError::Read`] if PETSc cannot read it,
    /// [`MeshError::Dimension`] if its dimension is not `scene.dimension`,
    /// [`MeshError::Mesher`] if process 0 cannot read the polygons file or the mesher fails
    /// (the message names the file and the place, see [`mesh_serial`]), and
    /// [`MeshError::Petsc`] if distributing or refining fails.
    pub fn load(
        petsc: &Petsc,
        scene: &Scene,
        refinements: u32,
        log: &mut dyn FnMut(&str),
    ) -> Result<Mesh, MeshError> {
        let path = match &scene.mesh {
            MeshSource::Gmsh { path } => path,
            MeshSource::Polygons { .. }
            | MeshSource::Lobules(_)
            | MeshSource::Vessels(_)
            | MeshSource::Voxels(_) => {
                return Mesh::generate(petsc, scene, refinements, log);
            }
        };
        check_readable(petsc, path)?;
        let comm = petsc.comm();
        let coarse = read(petsc, &comm, path).map_err(|source| MeshError::Read {
            path: path.clone(),
            source,
        })?;
        let dim = coarse.dimension()?;
        if dim != usize::from(scene.dimension) {
            return Err(MeshError::Dimension {
                path: path.clone(),
                mesh: dim,
                scene: scene.dimension,
            });
        }
        Mesh::from_dm(petsc, coarse, refinements)
    }

    /// [`Mesh::load`] of a `polygons` or a `lobules` source: process 0 meshes, sends the
    /// outcome to the others, then [`Mesh::from_generated`]. Collective.
    fn generate(
        petsc: &Petsc,
        scene: &Scene,
        refinements: u32,
        log: &mut dyn FnMut(&str),
    ) -> Result<Mesh, MeshError> {
        let comm = petsc.comm();
        let generated = (comm.rank() == 0).then(|| mesh_serial(petsc, scene, log));
        // The first byte 0 for a mesh, or 1 and the error.
        let mut message = Vec::new();
        if let Some(generated) = &generated {
            match generated {
                Ok(_) => message.push(0),
                Err(e) => {
                    message.push(1);
                    message.extend(e.to_string().into_bytes());
                }
            }
        }
        comm.broadcast_bytes(0, &mut message)?;
        if let Some((1, text)) = message.split_first() {
            return Err(MeshError::Mesher {
                message: String::from_utf8_lossy(text).into_owned(),
            });
        }
        let generated = generated.transpose()?;
        let mut mesh = Mesh::from_generated(petsc, generated.as_ref().map(|g| &g.0), refinements)?;
        mesh.generated = generated;
        Ok(mesh)
    }

    /// The mesh `mesh` (on process 0; `None` on the others, whose meshes would be ignored)
    /// as the coarse mesh ([`generated_to_dm`]: the DMPlex of its triangles or tetrahedra, one
    /// label per tag, on every process), then [`Mesh::from_dm`]. Collective.
    ///
    /// Errors: [`MeshError::Petsc`] if process 0's mesh is invalid ([`TaggedMesh::validate`],
    /// [`TetMesh::validate`]; the same error on every process) or distributing or refining
    /// fails.
    ///
    /// Panics if process 0 has no mesh.
    pub fn from_generated(
        petsc: &Petsc,
        mesh: Option<&GeneratedMesh>,
        refinements: u32,
    ) -> Result<Mesh, MeshError> {
        let coarse = generated_to_dm(mesh, &petsc.comm())?;
        Mesh::from_dm(petsc, coarse, refinements)
    }

    /// The mesh of the DMPlex `coarse` on the processes of `petsc`, held by process 0 (as
    /// [`Dm::plex_from_file`] reads a file or [`TaggedMesh::to_dm`] makes one), its labels the
    /// tags: the vertices where the boundary of a 2D mesh touches itself split (see
    /// [`Mesh::load`]), partitioned ([`PARTITIONER`]), distributed and refined uniformly
    /// `refinements` times. Collective.
    ///
    /// The cell numbering of the split coarse mesh gives the element ids
    /// ([`Mesh::element_ids`]): the migration star forest of `DMPlexDistribute` carries the
    /// number of each cell to the process and the local cell it becomes.
    ///
    /// Errors: [`MeshError::Petsc`] if splitting, distributing or refining fails;
    /// [`MeshError::Distribute`] (on every process) if the distribution loses cells.
    pub fn from_dm(petsc: &Petsc, coarse: Dm, refinements: u32) -> Result<Mesh, MeshError> {
        let comm = petsc.comm();
        let mut coarse = coarse;
        let dim = coarse.dimension()?;
        if dim == 2
            && let Some(split) = split::split_pinched_vertices(&coarse, &comm)?
        {
            coarse = split;
        }
        let partitioner = select_partitioner(petsc, &coarse)?;
        // The numbers of the cells of the undistributed mesh: the element ids.
        let numbers = coarse.cell_numbering()?;
        let element_ids = match coarse.distribute_with_migration(0)? {
            Some((distributed, migration)) => {
                let ids = migrated_numbers(&coarse, &numbers, &distributed, &migration)?;
                coarse = distributed;
                ids
            }
            None => numbers.iter().map(|&g| owned_number(g)).collect(),
        };
        coarse.set_up_local_coordinates()?;
        let tags = tags(&coarse, dim)?;
        let mut levels = vec![coarse];
        for _ in 0..refinements {
            let coarser = levels.last().expect("levels is never empty");
            let mut finer = coarser.refine()?;
            finer.set_coarse_dm(coarser)?;
            finer.set_up_local_coordinates()?;
            levels.push(finer);
        }
        let bounds = local_bounds(&levels)?;
        Ok(Mesh {
            levels,
            tags,
            bounds,
            dim,
            generated: None,
            element_ids,
            vertex_order: OnceCell::new(),
            partitioner,
        })
    }

    /// The type of the partitioner which distributed the mesh ([`PARTITIONER`] where PETSc has
    /// it, else `simple`, or that of `-petscpartitioner_type`); on one process the one which would
    /// have.
    pub fn partitioner(&self) -> &str {
        &self.partitioner
    }

    /// How the mesh is split over the processes ([`Partition`]). Collective.
    pub fn partition(&self) -> Result<Partition, MeshError> {
        let finest = self.finest();
        let vertices = finest.depth_stratum(0)?;
        let ghosts = finest
            .ghost_points()?
            .iter()
            .filter(|p| vertices.contains(p))
            .count();
        let degrees = finest.ghost_degrees()?;
        let sent: petsc::sys::PetscInt = vertices
            .clone()
            .filter_map(|v| degrees.get(v as usize))
            .sum();
        let sent = usize::try_from(sent).expect("degrees are counts");
        let comm = finest.comm();
        let range = |n: usize| -> Result<[usize; 2], MeshError> {
            let n = petsc::sys::PetscInt::try_from(n).expect("a count of points of a DM");
            let [fewest, most] = [-comm.max_int(-n)?, comm.max_int(n)?];
            Ok([fewest, most].map(|n| usize::try_from(n).expect("a count")))
        };
        Ok(Partition {
            partitioner: self.partitioner.clone(),
            owned_vertices: range(vertices.len() - ghosts)?,
            halo_vertices: range(ghosts + sent)?,
        })
    }

    /// On process 0, the mesh the mesher made for a `polygons` or `lobules` source and its
    /// quality ([`Mesh::load`]); `None` on the other processes and for a gmsh source.
    pub fn generated(&self) -> Option<&(GeneratedMesh, MeshQuality)> {
        self.generated.as_ref()
    }

    /// The levels, coarse first: the distributed mesh as read, then each refinement of the one
    /// before. The finest is the level of the PDE.
    pub fn levels(&self) -> &[Dm] {
        &self.levels
    }

    /// The topological dimension of the mesh: 2 for triangles, 3 for tetrahedra.
    pub fn dimension(&self) -> usize {
        self.dim
    }

    /// The finest level.
    pub fn finest(&self) -> &Dm {
        self.levels.last().expect("levels is never empty")
    }

    /// The bounding box `[[xmin, ymin], [xmax, ymax]]` of the coordinates of this process's cells
    /// on all levels (their vertices, ghosts included; the first two coordinates), or `None` if
    /// this process has no cells. Every point of a local cell is inside it, so it is the region
    /// of a raster this process needs (see `maps::Maps::read`).
    pub fn local_bounds(&self) -> Option<[[f64; 2]; 2]> {
        self.bounds
    }

    /// The local cell of the coarse level (level 0) which contains the local cell `cell` of the
    /// level `level` (cells numbered from 0 in the order of the cells of the level).
    ///
    /// The regular refinement (`DMRefine`) splits each cell into `2^dim` children (4 triangles
    /// in 2D), numbered consecutively in the order of their parents (the cells of a mesh of one
    /// cell type), and keeps them on the process of their parent: the parent of cell `c` is cell
    /// `c / 2^dim` of the level before. Not collective.
    ///
    /// Panics if the mesh has no level `level`.
    pub fn coarse_cell(&self, level: usize, cell: usize) -> usize {
        assert!(
            level < self.levels.len(),
            "mesh has no level {level} (it has {})",
            self.levels.len()
        );
        cell >> (self.dim * level)
    }

    /// The tags, sorted by name.
    pub fn tags(&self) -> &[Tag] {
        &self.tags
    }

    /// The tag named `name`.
    pub fn tag(&self, name: &str) -> Result<Tag, MeshError> {
        self.tags
            .iter()
            .find(|t| t.name == name)
            .cloned()
            .ok_or_else(|| MeshError::UnknownTag {
                name: name.to_string(),
                available: self.tags.iter().map(|t| t.name.clone()).collect(),
            })
    }
}

/// The global number `g` of a cell or vertex of a numbering of PETSc (`-(g + 1)` for a point of
/// another process).
fn owned_number(g: petsc::sys::PetscInt) -> u64 {
    (if g >= 0 { g } else { -(g + 1) }) as u64
}

/// The numbers `numbers` of the cells of `coarse` (its cell numbering), carried to the cells of
/// `distributed` by the star forest `migration` of [`Dm::distribute_with_migration`]: the number
/// of each local cell of `distributed`, in the order of its cells. Collective.
///
/// Errors: [`MeshError::Distribute`] (on every process) if a cell of `distributed` comes from
/// no cell of `coarse`; [`MeshError::Petsc`] if PETSc fails.
fn migrated_numbers(
    coarse: &Dm,
    numbers: &[petsc::sys::PetscInt],
    distributed: &Dm,
    migration: &petsc::Sf,
) -> Result<Vec<u64>, MeshError> {
    let points = |dm: &Dm| -> petsc::Result<usize> {
        let chart = (0..=dm.dimension()?)
            .map(|d| dm.depth_stratum(d).map(|s| s.end))
            .collect::<petsc::Result<Vec<_>>>()?;
        Ok(chart.into_iter().max().unwrap_or(0).max(0) as usize)
    };
    let cells = coarse.height_stratum(0)?;
    let mut roots = vec![-1; points(coarse)?];
    for (cell, &g) in cells.zip(numbers) {
        roots[cell as usize] = owned_number(g) as petsc::sys::PetscInt;
    }
    let mut leaves = vec![-1; points(distributed)?];
    migration.bcast_int(&roots, &mut leaves)?;
    let cells = distributed.height_stratum(0)?;
    let ids: Vec<petsc::sys::PetscInt> = cells.map(|c| leaves[c as usize]).collect();
    let missing = ids.iter().filter(|&&g| g < 0).count();
    let missing = distributed
        .comm()
        .sum_int(petsc::sys::PetscInt::try_from(missing).unwrap_or(petsc::sys::PetscInt::MAX))?;
    if missing > 0 {
        return Err(MeshError::Distribute(format!(
            "{missing} cells of the distributed mesh come from no cell of the coarse mesh"
        )));
    }
    Ok(ids.into_iter().map(|g| g as u64).collect())
}

/// The bounding box of the coordinates of the local cells of `levels` (see
/// [`Mesh::local_bounds`]), `None` without local cells. The levels have their local coordinates
/// set up, so this is not collective.
fn local_bounds(levels: &[Dm]) -> petsc::Result<Option<[[f64; 2]; 2]>> {
    let mut bounds: Option<[[f64; 2]; 2]> = None;
    for level in levels {
        if level.height_stratum(0)?.is_empty() {
            continue;
        }
        let dim = level.coordinate_dimension()?;
        for x in level.local_coordinates()?.chunks_exact(dim) {
            let [lo, hi] = bounds.get_or_insert([[x[0], x[1]], [x[0], x[1]]]);
            for axis in 0..2 {
                lo[axis] = lo[axis].min(x[axis]);
                hi[axis] = hi[axis].max(x[axis]);
            }
        }
    }
    Ok(bounds)
}

/// The mesh file `path` read on `comm`, with labels named after the gmsh physical names.
/// Process 0 reads the file and holds the whole mesh.
fn read(petsc: &Petsc, comm: &Comm, path: &Path) -> petsc::Result<Dm> {
    petsc.with_option(USE_REGIONS, Some("true"), || {
        Dm::plex_from_file(comm, path, NAME, true)
    })
}

/// Sets the partitioner of `dm`: [`PARTITIONER`] if PETSc has it, else [`FALLBACK_PARTITIONER`],
/// unless the option `-petscpartitioner_type` selects another. Resets PT-Scotch's random
/// generator, so that the partition does not depend on earlier partitionings in the process (see
/// [`PARTITIONER`] for what else a reproducible partition takes). Returns the type it set.
/// Collective.
fn select_partitioner(petsc: &Petsc, dm: &Dm) -> petsc::Result<String> {
    petsc.reset_partitioner_random();
    let partitioner = dm.partitioner()?;
    let default = if petsc.has_external_package(PARTITIONER)? {
        PARTITIONER
    } else {
        FALLBACK_PARTITIONER
    };
    partitioner.set_type(default)?;
    partitioner.set_from_options()?;
    partitioner.type_name()
}

/// An error on every process unless process 0 finds the mesh file `path` and can read it.
/// Collective.
///
/// Process 0 alone reads the file within the collective read: if it failed there, the other
/// processes would wait for it forever. So on several processes, process 0 first reads the
/// file alone, and all processes learn the outcome. Only process 0 needs to see the file.
fn check_readable(petsc: &Petsc, path: &Path) -> Result<(), MeshError> {
    const NOT_FOUND: Point = -1;
    let comm = petsc.comm();
    let mut error = None;
    let mut status = 0;
    if comm.rank() == 0 {
        if !path.is_file() {
            status = NOT_FOUND;
        } else if comm.size() > 1
            && let Err(e) = read(petsc, &petsc.comm_self(), path)
        {
            status = e.code.max(1);
            error = Some(e);
        }
    }
    if comm.size() > 1 {
        status = comm.sum_int(status)?;
    }
    match status {
        0 => Ok(()),
        NOT_FOUND => Err(MeshError::NotFound {
            path: path.to_path_buf(),
        }),
        code => Err(MeshError::Read {
            path: path.to_path_buf(),
            source: error.unwrap_or_else(|| petsc::Error {
                code,
                message: "process 0 cannot read the mesh file (its error tells why)".to_string(),
            }),
        }),
    }
}

/// The mesh of the source of `scene` as a [`GeneratedMesh`] of the dimension of the scene, and
/// its quality, made on this process alone (no collective call; `PETSC_COMM_SELF`): for a gmsh
/// source the file read and converted ([`TaggedMesh::from_dm`] or [`TetMesh::from_dm`], the
/// quality without a size field); for a `polygons` source the polygons file meshed with the size
/// field of the scene, for a `lobules` source the lobules ([`mesher::generate`] in 2D,
/// [`Lobules3d`] and [`mesher::generate_volume`] in 3D; the quality against the size field).
/// `log` gets the progress lines of [`mesher::generate_volume`] (one per step; the 2D mesher
/// and the reading of a gmsh file give none).
///
/// Errors: [`MeshError::NotFound`] and [`MeshError::Read`] for a gmsh file which is not there or
/// which PETSc cannot read; [`MeshError::Dimension`] for a gmsh mesh of another dimension than
/// the scene; [`MeshError::Mesher`] if the polygons file cannot be read, or the mesh cannot be
/// made (a mesher error, with the path of the polygons or gmsh file, and the place in um), or the
/// source has no mesh of the dimension of the scene (polygons are 2D), or none at all (a voxel
/// grid, which the voxel engine runs).
pub fn mesh_serial(
    petsc: &Petsc,
    scene: &Scene,
    log: &mut dyn FnMut(&str),
) -> Result<(GeneratedMesh, MeshQuality), MeshError> {
    let mesher = |message: String| MeshError::Mesher { message };
    match &scene.mesh {
        MeshSource::Gmsh { path } => {
            if !path.is_file() {
                return Err(MeshError::NotFound { path: path.clone() });
            }
            let dm = read(petsc, &petsc.comm_self(), path).map_err(|source| MeshError::Read {
                path: path.clone(),
                source,
            })?;
            let dim = dm.dimension()?;
            if dim != usize::from(scene.dimension) {
                return Err(MeshError::Dimension {
                    path: path.clone(),
                    mesh: dim,
                    scene: scene.dimension,
                });
            }
            let cannot = |e: mesher::MesherError| {
                mesher(format!("cannot convert the mesh {}: {e}", path.display()))
            };
            let invalid =
                |e: mesher::MesherError| mesher(format!("the mesh {}: {e}", path.display()));
            if dim == 3 {
                let mesh = TetMesh::from_dm(&dm).map_err(cannot)?;
                let quality = mesh.quality(None).map_err(invalid)?;
                Ok((
                    GeneratedMesh::Tetrahedra(mesh),
                    MeshQuality::Tetrahedra(quality),
                ))
            } else {
                let mesh = TaggedMesh::from_dm(&dm).map_err(cannot)?;
                let quality = mesh.quality(None).map_err(invalid)?;
                Ok((
                    GeneratedMesh::Triangles(mesh),
                    MeshQuality::Triangles(quality),
                ))
            }
        }
        MeshSource::Polygons { path, size } => {
            if scene.dimension != 2 {
                return Err(mesher(format!(
                    "the polygons {} are 2D, but the scene has dimension {}",
                    path.display(),
                    scene.dimension
                )));
            }
            let polygons = Polygons::load(path).map_err(|e| match e {
                // These name the file.
                ContractError::Io { .. } | ContractError::Parse { .. } => {
                    mesher(format!("cannot read the polygons: {e}"))
                }
                e => mesher(format!("cannot read the polygons {}: {e}", path.display())),
            })?;
            let cannot = |e: mesher::MesherError| {
                mesher(format!("cannot mesh the polygons {}: {e}", path.display()))
            };
            let domain = Domain::from_polygons(&polygons).map_err(cannot)?;
            let size = Size::new(size, &domain).map_err(cannot)?;
            let (mesh, quality) = mesher::generate(petsc, &domain, &size).map_err(cannot)?;
            Ok((
                GeneratedMesh::Triangles(mesh),
                MeshQuality::Triangles(quality),
            ))
        }
        MeshSource::Voxels(spec) => Err(mesher(format!(
            "cannot mesh the voxel grid of the vessel trees {}: mesh.format voxels is run by the \
             voxel engine, not meshed",
            spec.path.display()
        ))),
        #[cfg(not(feature = "vessels"))]
        MeshSource::Vessels(spec) => Err(mesher(format!(
            "cannot mesh the vessel trees {}: this build of voxstrata has no vessels support",
            spec.path.display()
        ))),
        #[cfg(feature = "vessels")]
        MeshSource::Vessels(spec) => {
            let cannot = |e: &dyn std::fmt::Display| {
                mesher(format!(
                    "cannot mesh the vessel trees {}: {e}",
                    spec.path.display()
                ))
            };
            if scene.dimension != 3 {
                return Err(mesher(format!(
                    "the vessel trees {} are 3D, but the scene has dimension {}",
                    spec.path.display(),
                    scene.dimension
                )));
            }
            let set = vessels::VesselTrees::load(&spec.path).map_err(|e| cannot(&e))?;
            // Point terminals carve nothing, so they ask for no bead radius at all.
            let bead_um = match spec.terminals {
                contracts::TerminalKind::Beads => {
                    Some(vessels::bead_radius(&spec.size).map_err(|e| cannot(&e))?)
                }
                contracts::TerminalKind::Points => None,
            };
            let trees = vessels::Vessels::new(&set, spec.radius_cutoff_um, bead_um)
                .map_err(|e| cannot(&e))?;
            let domain = trees.domain(spec).map_err(|e| cannot(&e))?;

            // What the vessels cost, reported rather than compensated: the volume of the lumina
            // the mesh does not hold, and the terminals which carry no condition of their own.
            // Printed before the mesher's own lines, because it is what the mesher is about to
            // spend its time on.
            let [lo, hi] = spec.bounds_um;
            let block_mm3 = (0..3).map(|k| (hi[k] - lo[k]) / 1e3).product::<f64>();
            let of_tree = |tree: vessels::TreeId| {
                let mine: Vec<usize> = (0..trees.terminals().len())
                    .filter(|&i| trees.terminals()[i].tree == tree)
                    .collect();
                mesher::TerminalReport {
                    tree: tree.letter().to_string(),
                    listed: mine.len(),
                    unmeshed_branch: (mine.iter())
                        .filter(|&&i| trees.terminals()[i].unmeshed_branch)
                        .count(),
                    // Filled once the mesh is there, with the rows.
                    with_face: 0,
                    swallowed: mine.iter().filter(|&&i| trees.is_swallowed(i)).count(),
                    clipped: (mine.iter())
                        .filter(|&&i| trees.is_clipped(i, spec.bounds_um))
                        .count(),
                    coincident: mine.iter().filter(|&&i| trees.is_coincident(i)).count(),
                }
            };
            let mut report = mesher::VesselReport {
                union_mm3: trees.union_volume_um3() / 1e9,
                beads_mm3: trees.bead_volume_um3() / 1e9,
                unmeshed_mm3: trees.unmeshed_volume_um3() / 1e9,
                below_cutoff: trees.dropped_below_cutoff(),
                unreachable: trees.unreachable(),
                // The biliary tree is closed and has no terminal, so it has no line.
                terminals: [vessels::TreeId::A, vessels::TreeId::P, vessels::TreeId::V]
                    .map(of_tree)
                    .to_vec(),
                // The anatomy the mesh does not hold: every segment of every tree, for the
                // vessel file a viewer draws beside it.
                segments: (trees.segments())
                    .map(|segment| mesher::SegmentRow {
                        tree: segment.tree.letter().to_string(),
                        a_um: segment.capsule.a,
                        b_um: segment.capsule.b,
                        radius_um: segment.capsule.r,
                        meshed: segment.meshed,
                        pressure_pa: segment.pressure_pa,
                    })
                    .collect(),
                // Filled once the mesh is there: a bead's area is the area of the faces it
                // carries, which only the meshed boundary knows.
                rows: Vec::new(),
            };
            // A bead clause only where beads are carved: with point terminals the carved volume
            // is the lumen alone, and a "0 mm^3 of it bead" would say nothing.
            let beads_clause = match bead_um {
                Some(_) => format!(
                    ", of which {:.0} mm^3 is tissue the terminal beads take",
                    report.beads_mm3
                ),
                None => String::new(),
            };
            log(&format!(
                "vessels: {} segments meshed, {} pruned by the cutoff ({} of them still thick \
                 enough but cut off from the root); {:.0} mm^3 carved out{beads_clause}, and a \
                 further {:.0} mm^3 ({:.2} % of the block) of lumen left in place below the \
                 cutoff",
                trees.walls().len(),
                report.below_cutoff,
                report.unreachable,
                report.union_mm3,
                report.unmeshed_mm3,
                100.0 * report.unmeshed_mm3 / block_mm3,
            ));
            // A bead with no tissue outside it is swallowed by another lumen; a point with no
            // tissue around it is inside one, its own included, and that is a different thing to
            // say. Both are the same count: a terminal whose condition has nowhere to live.
            let no_tissue = match bead_um {
                Some(_) => "swallowed by another lumen",
                None => "inside a carved lumen",
            };
            for tree in &report.terminals {
                log(&format!(
                    "vessels: tree {}: {} terminals, {} of them on a branch the cutoff dropped, \
                     {} {no_tissue}, {} reaching outside the block, {} sharing a point with \
                     another tree's",
                    tree.tree,
                    tree.listed,
                    tree.unmeshed_branch,
                    tree.swallowed,
                    tree.clipped,
                    tree.coincident
                ));
            }
            // Beads of two trees which come close are a short cut through the tissue: the gap
            // between them carries the whole pressure difference of the two trees over a
            // fraction of the wall size, so the mesh fills it with elements far below the size
            // field and the flow takes that path instead of the tissue. Where they overlap, the
            // two lumina are carved as one cavity which carries both terminal faces with no
            // tissue between them at all. The pair is named whether the gap is tight or not.
            if let Some((gap, a, b)) = closest_beads(trees.terminals()) {
                let place = |t: &vessels::Terminal| {
                    format!(
                        "{} at ({:.0}, {:.0}, {:.0})",
                        t.tree.letter(),
                        t.at[0],
                        t.at[1],
                        t.at[2]
                    )
                };
                let apart = |gap: f64| match gap < 0.0 {
                    true => format!("overlapping by {:.0} um", -gap),
                    false => format!("{gap:.0} um apart"),
                };
                let wall = spec.size.wall_um;
                let tight = if gap >= wall {
                    String::new()
                } else {
                    // The bead which would leave them a gap of one wall size. A bead is never
                    // smaller than the terminal's own radius, so where the two radii alone fill
                    // the room no `bead_um` opens the gap, and the trees themselves are what
                    // come that close.
                    let distance = gap + a.bead_r + b.bead_r;
                    match bead_for_gap(distance, wall, [a.r, b.r]) {
                        None => format!(
                            ", under the wall size {wall:.0} um, and no bead_um opens it: the \
                             terminals' own radii of {:.0} and {:.0} um are themselves {}",
                            a.r,
                            b.r,
                            apart(distance - a.r - b.r)
                        ),
                        Some(bead) => format!(
                            ", under the wall size {wall:.0} um: a bead_um of at most {bead:.0} \
                             um leaves them a gap the size field can hold"
                        ),
                    }
                };
                log(&format!(
                    "vessels: the closest beads of two trees are {} and {}, their surfaces {}{}",
                    place(a),
                    place(b),
                    apart(gap),
                    tight
                ));
            }

            let (mut mesh, mut quality) =
                mesher::generate_volume(&domain, log).map_err(|e| cannot(&e))?;

            // The lumina the cutoff dropped are not carved, so the tissue mesh stands in their
            // space. The porosity carries that volume instead, and the line below is its check:
            // what the field accounts for against the Monte Carlo estimate of the same volume.
            let porosity = trees.porosity(&mesh.vertices, &mesh.tetrahedra);
            let accounted_mm3: f64 = (mesh.tetrahedra.iter().zip(&porosity))
                .map(|(t, p)| {
                    (1.0 - p) * mesher::tetrahedron_volume(t.map(|v| mesh.vertices[v as usize]))
                })
                .sum::<f64>()
                / 1e9;
            let holes = porosity.iter().filter(|&&p| p < 1.0).count();
            log(&format!(
                "vessels: porosity: {holes} of {} tetrahedra hold unmeshed lumen, {:.0} mm^3 \
                 of the {:.0} mm^3 the cutoff dropped",
                porosity.len(),
                accounted_mm3,
                report.unmeshed_mm3,
            ));
            mesh.cell_fields.push(("porosity".to_string(), porosity));

            // The terminal table, which the study needs to scale the transfer at a terminal: the
            // true area of the terminal against the area of the bead that stands in for it.
            let bead_areas = bead_um.map(|_| {
                trees.bead_areas(spec.bounds_um, &mesh.vertices, &mesh.faces, &mesh.face_tags)
            });
            report.rows = (trees.terminals().iter().enumerate())
                .map(|(i, terminal)| mesher::TerminalRow {
                    tree: terminal.tree.letter().to_string(),
                    at_um: terminal.at,
                    radius_um: terminal.r,
                    disc_area_mm2: std::f64::consts::PI * terminal.r * terminal.r / 1e6,
                    bead_radius_um: bead_um.map(|_| terminal.bead_r),
                    bead_area_mm2: bead_areas.as_ref().map(|areas| areas[i] / 1e6),
                    unmeshed_branch: terminal.unmeshed_branch,
                    inside_block: !trees.is_clipped(i, spec.bounds_um),
                    pressure_pa: terminal.pressure_pa,
                    flow_um3_per_s: terminal.flow_um3_per_s,
                })
                .collect();

            // How many terminals of each tree are a boundary condition the run actually has.
            // This is the number a study stands or falls on, and it is not the number of
            // terminals: a tree whose terminals are all swallowed, clipped, or beaten to their
            // faces by a coincident terminal of a tree earlier in the tag precedence has no
            // boundary at all, and the mesh is made all the same.
            let with_face: Vec<usize> = (report.terminals.iter())
                .map(|tree| {
                    (report.rows.iter())
                        .filter(|row| {
                            row.tree == tree.tree && row.bead_area_mm2.is_some_and(|a| a > 0.0)
                        })
                        .count()
                })
                .collect();
            for (tree, with_face) in report.terminals.iter_mut().zip(with_face) {
                tree.with_face = with_face;
                // A point terminal carries no face of its own by design, so the count of the
                // ones that do would read as a tree whose boundary is missing when nothing is
                // wrong. Say what the mesh holds instead.
                if bead_um.is_none() {
                    log(&format!(
                        "vessels: tree {}: {} terminals, each a point the mesh carries no face \
                         of; a study imposes its condition there as a source",
                        tree.tree, tree.listed,
                    ));
                    continue;
                }
                log(&format!(
                    "vessels: tree {}: {} of its {} terminals carry a face of the mesh{}",
                    tree.tree,
                    tree.with_face,
                    tree.listed,
                    if tree.with_face == 0 && tree.listed > 0 {
                        ", so this tree has no boundary condition at all"
                    } else {
                        ""
                    },
                ));
            }
            quality.vessels = Some(report);
            Ok((
                GeneratedMesh::Tetrahedra(mesh),
                MeshQuality::Tetrahedra(quality),
            ))
        }
        MeshSource::Lobules(spec) => {
            let cannot = |e: mesher::MesherError| match e {
                // Its own message starts with "lobules: ".
                mesher::MesherError::Lobules(LobuleError::InvalidLobules(m)) => {
                    mesher(format!("cannot mesh the lobules: {m}"))
                }
                e => mesher(format!("cannot mesh the lobules: {e}")),
            };
            if scene.dimension == 3 {
                let lobules = Lobules3d::new(spec).map_err(|e| cannot(e.into()))?;
                let domain = mesher::lobule_volume_domain(&lobules, spec);
                let (mesh, quality) = mesher::generate_volume(&domain, log).map_err(cannot)?;
                Ok((
                    GeneratedMesh::Tetrahedra(mesh),
                    MeshQuality::Tetrahedra(quality),
                ))
            } else {
                let lobules = Lobules::new(spec).map_err(|e| cannot(e.into()))?;
                let domain = mesher::lobule_domain(&lobules);
                let size = mesher::lobule_size(&lobules);
                let (mesh, quality) = mesher::generate(petsc, &domain, &size).map_err(cannot)?;
                Ok((
                    GeneratedMesh::Triangles(mesh),
                    MeshQuality::Triangles(quality),
                ))
            }
        }
    }
}

/// The two terminals of different trees whose beads come closest, and the gap between their
/// surfaces in um (negative where the beads overlap): the pair a scene's `bead_um` has to keep
/// apart, since a tight gap between an inflow tree and the draining one is a path around the
/// tissue. `None` where no two terminals of different trees carry a bead.
fn closest_beads(
    terminals: &[vessels::Terminal],
) -> Option<(f64, &vessels::Terminal, &vessels::Terminal)> {
    let beaded: Vec<&vessels::Terminal> = terminals
        .iter()
        .filter(|t| t.bead_r > 0.0)
        .collect::<Vec<_>>();
    (0..beaded.len())
        .flat_map(|i| (i + 1..beaded.len()).map(move |j| (i, j)))
        .filter(|&(i, j)| beaded[i].tree != beaded[j].tree)
        .map(|(i, j)| {
            let (a, b) = (beaded[i], beaded[j]);
            let distance = (0..3)
                .map(|k| (a.at[k] - b.at[k]).powi(2))
                .sum::<f64>()
                .sqrt();
            (distance - a.bead_r - b.bead_r, a, b)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

/// The largest `bead_um` which leaves the two terminals `wall` um between their beads, where
/// `distance` is between the terminals and `radii` are their own radii in um. A bead is never
/// smaller than the radius of the terminal it stands on, so where the two radii alone leave
/// less than `wall` between them no `bead_um` opens the gap and this is `None`: what comes that
/// close is the trees, not the beads.
fn bead_for_gap(distance: f64, wall: f64, radii: [f64; 2]) -> Option<f64> {
    let room = distance - wall;
    if radii[0] + radii[1] > room {
        return None;
    }
    // A bead at or below both radii leaves `room` untouched; above the larger one both beads
    // grow with it, and in between only one does.
    Some((room / 2.0).min(room - radii[0].max(radii[1])))
}

/// The tags of the distributed mesh `dm` of dimension `dim`: its labels except PETSc's own,
/// sorted by name, with the largest dimension of the points they mark on any process. Labels
/// marking no point are left out. Collective.
fn tags(dm: &Dm, dim: usize) -> Result<Vec<Tag>, MeshError> {
    let mut names: Vec<String> = dm
        .label_names()?
        .into_iter()
        .filter(|n| !contracts::RESERVED_TAGS.contains(&n.as_str()))
        .collect();
    // The same order on every process: the reductions below match up.
    names.sort();
    let strata = (0..=dim)
        .map(|d| dm.depth_stratum(d))
        .collect::<Result<Vec<_>, _>>()?;
    let mut tags = Vec::with_capacity(names.len());
    for name in names {
        let local = local_dim(dm, &name, &strata)?;
        let global = dm.comm().max_int(local)?;
        if let Ok(dim) = u8::try_from(global) {
            tags.push(Tag { name, dim });
        }
    }
    Ok(tags)
}

/// The largest depth of the local points the label `name` marks, or -1 if it marks none;
/// `strata[d]` are the points of depth `d`.
fn local_dim(dm: &Dm, name: &str, strata: &[Range<Point>]) -> Result<Point, MeshError> {
    let mut dim = -1;
    for value in dm.label_values(name)? {
        for p in dm.stratum_points(name, value)? {
            if let Some(d) = strata.iter().position(|s| s.contains(&p)) {
                dim = max(dim, d as Point);
            }
        }
    }
    Ok(dim)
}

#[cfg(test)]
mod tests {
    use super::bead_for_gap;

    /// The gap the beads of two terminals leave at `bead_um`, where a bead is the larger of
    /// `bead_um` and the terminal's own radius.
    fn gap(distance: f64, bead_um: f64, radii: [f64; 2]) -> f64 {
        distance - radii[0].max(bead_um) - radii[1].max(bead_um)
    }

    #[test]
    fn the_bead_it_names_leaves_the_wall_size_between_two_terminals() {
        // Terminals of equal radius: the bead grows on both sides, so it takes half the room.
        let bead = bead_for_gap(10000.0, 1000.0, [500.0, 500.0]).unwrap();
        assert_eq!(bead, 4500.0);
        assert!((gap(10000.0, bead, [500.0, 500.0]) - 1000.0).abs() < 1e-9);

        // One terminal thicker than the bead: only the other grows with `bead_um`, so the room
        // the thick one leaves is what bounds it. Half the room would overlap by 400 um.
        let radii = [200.0, 5000.0];
        let bead = bead_for_gap(10000.0, 1000.0, radii).unwrap();
        assert_eq!(bead, 4000.0);
        assert!((gap(10000.0, bead, radii) - 1000.0).abs() < 1e-9);
        assert!(
            gap(10000.0, 4500.0, radii) < 1000.0,
            "half the room is too much"
        );

        // The radii alone leave less than the wall size: no bead opens the gap, whatever it is.
        assert_eq!(bead_for_gap(2484.0, 960.0, [1166.9, 1830.1]), None);
        // Room for the radii and the wall size with nothing to spare: the bead it names is
        // what the thick terminal leaves, and the thin one's radius is already under it.
        let radii = [193.0, 1830.1];
        let bead = bead_for_gap(2984.0, 960.0, radii).unwrap();
        assert!((bead - 193.9).abs() < 1e-9, "{bead}");
        assert!((gap(2984.0, bead, radii) - 960.0).abs() < 1e-9);
    }
}
