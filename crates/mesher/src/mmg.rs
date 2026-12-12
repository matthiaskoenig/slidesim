//! Mmg's 3D library (`mmg-sys`) on a tetrahedral mesh: the adaptation to an isotropic size field
//! ([`Mmg3d::adapt`]) and the discretization of the zero level set of a function at the vertices
//! ([`Mmg3d::cut`]), which splits the mesh into the tetrahedra of the positive side
//! ([`MG_PLUS`]) and of the negative side ([`MG_MINUS`]).
//!
//! Mmg keeps process-wide state: function pointers shared by its 2D and 3D libraries, which
//! `MMG3D_Init_mesh` and every remeshing set. Every call of Mmg in the mesher (here: init, the
//! setters, the getters, the remeshings and the free; in [`crate::adapt`]: PETSc's
//! `DMAdaptMetric`) holds [`lock`]: each public method of [`Mmg3d`] and its `Drop` take it, and
//! the private helpers run under it.
//!
//! A failed remeshing leaves Mmg's mesh scaled and unpacked, so [`Mmg3d::adapt`] and
//! [`Mmg3d::cut`] take the mesh and give it back only on success: after an error there is no
//! mesh to read.
//!
//! Known limitation: each remeshing (`MMG3D_mmg3dlib`, `MMG3D_mmg3dls`, and the 2D one of
//! `DMAdaptMetric`) installs Mmg's handlers of SIGINT, SIGTERM, SIGSEGV, SIGFPE, SIGILL and
//! SIGABRT, which print a message and exit the process, and does not restore the previous ones:
//! after a remeshing a Ctrl-C ends the process through Mmg's handler, not through voxstrata's
//! own handling.

use std::ptr;
use std::sync::{Mutex, MutexGuard, PoisonError};

use mmg_sys as sys;
use sys::mmg_sys_int;

use crate::MesherError;

/// The reference of the tetrahedra where the level set of [`Mmg3d::cut`] is positive (the
/// tissue).
pub(crate) const MG_PLUS: i32 = sys::MG_PLUS as i32;
/// The reference of the tetrahedra where the level set of [`Mmg3d::cut`] is negative.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the mesher keeps the positive side; the tests check both"
    )
)]
pub(crate) const MG_MINUS: i32 = sys::MG_MINUS as i32;

static MMG: Mutex<()> = Mutex::new(());

/// The lock of Mmg: one call of Mmg at a time in the process (see the module docs). Not
/// reentrant: a holder must not drop an [`Mmg3d`] or call its public methods. A panic while it
/// was held leaves no state behind which a later call reads, so a poisoned lock is taken.
pub(crate) fn lock() -> MutexGuard<'static, ()> {
    MMG.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The parameters of a remeshing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mmg3dOptions {
    /// The ratio of the sizes of adjacent edges Mmg grades to (`MMG3D_DPARAM_hgrad`).
    pub gradation: f64,
    /// The largest distance (um) of the boundary surface from its approximation
    /// (`MMG3D_DPARAM_hausd`).
    pub hausdorff: f64,
    /// Mmg's verbosity, -1 (silent) to 10 (`MMG3D_IPARAM_verbose`).
    pub verbosity: i32,
    /// The largest memory Mmg may use in MB, or Mmg's default (`MMG3D_IPARAM_mem`).
    pub memory_mb: Option<i32>,
}

impl Mmg3dOptions {
    /// The options with the Hausdorff distance `hausdorff` (um; it has no unit-free default),
    /// gradation 1.3, silent, Mmg's default memory.
    pub(crate) fn new(hausdorff: f64) -> Mmg3dOptions {
        Mmg3dOptions {
            gradation: 1.3,
            hausdorff,
            verbosity: -1,
            memory_mb: None,
        }
    }
}

/// A tetrahedral mesh in Mmg with its metric and its level set; dropping it frees them.
pub(crate) struct Mmg3d {
    mesh: sys::MMG5_pMesh,
    met: sys::MMG5_pSol,
    ls: sys::MMG5_pSol,
    /// The smallest and the largest size of [`Mmg3d::set_sizes`], once set.
    sizes: Option<[f64; 2]>,
}

/// The mesh a call of Mmg works on, which its error names (see [`MesherError::Mmg`]).
#[derive(Clone, Copy, Debug)]
struct Load {
    vertices: usize,
    tetrahedra: usize,
    sizes: Option<[f64; 2]>,
}

impl Load {
    /// [`MesherError::Mmg`] of `step` with the return value `code` on this mesh.
    fn error(self, step: &'static str, code: i32) -> MesherError {
        MesherError::Mmg {
            step,
            code,
            vertices: self.vertices,
            tetrahedra: self.tetrahedra,
            sizes: self.sizes,
        }
    }
}

impl Drop for Mmg3d {
    fn drop(&mut self) {
        if self.mesh.is_null() {
            return;
        }
        let _mmg = lock();
        // SAFETY: the three were allocated by `mmg_sys_init` and are freed once, here.
        unsafe { sys::mmg_sys_free(&mut self.mesh, &mut self.met, &mut self.ls) };
    }
}

/// `Err(MesherError::Mmg)` of `step` on `load` unless a setter of Mmg returned 1.
fn set(step: &'static str, ret: i32, load: Load) -> Result<(), MesherError> {
    if ret == 1 {
        Ok(())
    } else {
        Err(load.error(step, ret))
    }
}

/// `Err(MesherError::Mmg)` of `step` on `load` (the mesh before the remeshing) unless a
/// remeshing returned `MMG5_SUCCESS` (`MMG5_LOWFAILURE`, a conform mesh which is not the one
/// asked for, is an error too).
fn remeshed(step: &'static str, ret: i32, load: Load) -> Result<(), MesherError> {
    if ret == sys::MMG5_SUCCESS as i32 {
        Ok(())
    } else {
        Err(load.error(step, ret))
    }
}

/// The memory Mmg allows itself, in bytes, unless `MMG3D_IPARAM_mem` sets it (its `memMax` of a
/// new mesh): half the physical memory natively (Mmg's own rule), the whole address space of
/// wasm32, 4 GiB less a byte (`scripts/deps/patches/mmg-0001-memory-size-on-wasm.patch`; the
/// memory the host allows is the limit which holds there).
///
/// Errors: [`MesherError::Mmg`] if Mmg cannot allocate a mesh.
pub fn mmg_memory_limit() -> Result<usize, MesherError> {
    // Declared before the guard, so that the guard is dropped first (see `with_triangles`).
    let mut mmg = Mmg3d {
        mesh: ptr::null_mut(),
        met: ptr::null_mut(),
        ls: ptr::null_mut(),
        sizes: None,
    };
    let _mmg = lock();
    // SAFETY: Mmg allocates the three; on success they belong to `mmg`, which frees them.
    let init = unsafe { sys::mmg_sys_init(&mut mmg.mesh, &mut mmg.met, &mut mmg.ls) };
    if init != 1 {
        mmg.mesh = ptr::null_mut();
        let load = Load {
            vertices: 0,
            tetrahedra: 0,
            sizes: None,
        };
        return Err(load.error("init", init));
    }
    // SAFETY: the mesh is initialized.
    Ok(unsafe { (*mmg.mesh).memMax })
}

/// `n` as Mmg's integer, or `InvalidMesh` naming `what`.
fn mmg_int(n: usize, what: &str) -> Result<mmg_sys_int, MesherError> {
    mmg_sys_int::try_from(n)
        .map_err(|_| MesherError::InvalidMesh(format!("{n} {what} are more than Mmg can index")))
}

impl Mmg3d {
    /// The mesh of `vertices` (um) and `tetrahedra` (0-based vertex indices, either orientation:
    /// Mmg orients them).
    ///
    /// Errors: [`MesherError::InvalidMesh`] without vertices or tetrahedra, for a coordinate
    /// which is not finite or an index out of range; [`MesherError::Mmg`] if Mmg refuses the
    /// mesh (a tetrahedron of volume zero).
    pub(crate) fn new(
        vertices: &[[f64; 3]],
        tetrahedra: &[[u32; 4]],
    ) -> Result<Mmg3d, MesherError> {
        Mmg3d::with_triangles(vertices, tetrahedra, &[])
    }

    /// [`Mmg3d::new`] with boundary `triangles` (0-based vertex indices) and their references:
    /// Mmg keeps an edge between triangles of two references as a feature of the surface (its
    /// points move along it only), whatever the angle there. Without them Mmg makes the boundary
    /// triangles itself, with reference 0.
    ///
    /// Errors: those of [`Mmg3d::new`], and [`MesherError::InvalidMesh`] for a triangle index
    /// out of range.
    pub(crate) fn with_triangles(
        vertices: &[[f64; 3]],
        tetrahedra: &[[u32; 4]],
        triangles: &[([u32; 3], i32)],
    ) -> Result<Mmg3d, MesherError> {
        let bad = |m: String| Err(MesherError::InvalidMesh(m));
        if vertices.is_empty() || tetrahedra.is_empty() {
            return bad(format!(
                "Mmg needs vertices and tetrahedra, not {} vertices and {} tetrahedra",
                vertices.len(),
                tetrahedra.len()
            ));
        }
        if let Some(i) = vertices
            .iter()
            .position(|x| !x.iter().all(|c| c.is_finite()))
        {
            return bad(format!("vertex {i} at {:?} um is not finite", vertices[i]));
        }
        let np = mmg_int(vertices.len(), "vertices")?;
        let ne = mmg_int(tetrahedra.len(), "tetrahedra")?;
        let mut tetra: Vec<mmg_sys_int> = Vec::with_capacity(4 * tetrahedra.len());
        for (i, t) in tetrahedra.iter().enumerate() {
            for &v in t {
                if v as usize >= vertices.len() {
                    return bad(format!(
                        "tetrahedron {i} {t:?} has a vertex beyond the {} vertices",
                        vertices.len()
                    ));
                }
                // In range of np, so of Mmg's integer; Mmg counts from 1.
                tetra.push(v as mmg_sys_int + 1);
            }
        }
        let nt = mmg_int(triangles.len(), "triangles")?;
        let mut tria: Vec<mmg_sys_int> = Vec::with_capacity(3 * triangles.len());
        let mut tria_refs: Vec<mmg_sys_int> = Vec::with_capacity(triangles.len());
        for (i, (t, r)) in triangles.iter().enumerate() {
            for &v in t {
                if v as usize >= vertices.len() {
                    return bad(format!(
                        "triangle {i} {t:?} has a vertex beyond the {} vertices",
                        vertices.len()
                    ));
                }
                tria.push(v as mmg_sys_int + 1);
            }
            tria_refs.push(mmg_sys_int::from(*r));
        }
        let mut coords: Vec<f64> = vertices.iter().flatten().copied().collect();

        // Declared before the guard, so that the guard is dropped first, on an error and in a
        // panic too: the `Drop` of `mmg` takes the lock (of a null mesh it frees nothing).
        let mut mmg = Mmg3d {
            mesh: ptr::null_mut(),
            met: ptr::null_mut(),
            ls: ptr::null_mut(),
            sizes: None,
        };
        let load = Load {
            vertices: vertices.len(),
            tetrahedra: tetrahedra.len(),
            sizes: None,
        };
        let _mmg = lock();
        // SAFETY: Mmg allocates the three; on success they belong to `mmg`, which frees them.
        let init = unsafe { sys::mmg_sys_init(&mut mmg.mesh, &mut mmg.met, &mut mmg.ls) };
        if init != 1 {
            // A failed allocation leaks what Mmg allocated so far (Mmg cannot free a part).
            mmg.mesh = ptr::null_mut();
            return Err(load.error("init", init));
        }
        // SAFETY: the mesh is initialized; `coords` and `tetra` have the sizes set (3 np, 4 ne),
        // every index of `tetra` is in 1..=np, and Mmg reads the arrays only during the calls.
        // Silent from here on, the setters too (`set_options` sets the verbosity of a
        // remeshing).
        unsafe {
            set(
                "set verbosity",
                sys::MMG3D_Set_iparameter(mmg.mesh, mmg.met, sys::MMG3D_IPARAM_verbose as i32, -1),
                load,
            )?;
            set(
                "set mesh size",
                sys::MMG3D_Set_meshSize(mmg.mesh, np, ne, 0, nt, 0, 0),
                load,
            )?;
            set(
                "set vertices",
                sys::MMG3D_Set_vertices(mmg.mesh, coords.as_mut_ptr(), ptr::null_mut()),
                load,
            )?;
            set(
                "set tetrahedra",
                sys::MMG3D_Set_tetrahedra(mmg.mesh, tetra.as_mut_ptr(), ptr::null_mut()),
                load,
            )?;
            if !triangles.is_empty() {
                set(
                    "set triangles",
                    sys::MMG3D_Set_triangles(mmg.mesh, tria.as_mut_ptr(), tria_refs.as_mut_ptr()),
                    load,
                )?;
            }
        }
        Ok(mmg)
    }

    /// `step` on the mesh under [`lock`]: the mesh back if it succeeds, else its error, and the
    /// mesh is freed (after the lock is released, which its `Drop` takes).
    fn locked(
        mut self,
        step: impl FnOnce(&mut Mmg3d) -> Result<(), MesherError>,
    ) -> Result<Mmg3d, MesherError> {
        let done = {
            let _mmg = lock();
            step(&mut self)
        };
        done.map(|()| self)
    }

    /// The mesh as it is now, for an error; the caller holds [`lock`].
    fn load(&self) -> Load {
        let (vertices, tetrahedra) = self.counts();
        Load {
            vertices,
            tetrahedra,
            sizes: self.sizes,
        }
    }

    /// The numbers of vertices and of tetrahedra; the caller holds [`lock`].
    fn counts(&self) -> (usize, usize) {
        let (mut np, mut ne): (mmg_sys_int, mmg_sys_int) = (0, 0);
        // SAFETY: the mesh is initialized; Mmg skips the counts passed as null.
        let ret = unsafe {
            sys::MMG3D_Get_meshSize(
                self.mesh,
                &mut np,
                &mut ne,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        assert_eq!(ret, 1, "MMG3D_Get_meshSize of an initialized mesh");
        let count = |n: mmg_sys_int| usize::try_from(n).expect("Mmg's counts are not negative");
        (count(np), count(ne))
    }

    /// Checks that `values` has one finite value per vertex; `what` names them in the error. The
    /// caller holds [`lock`].
    fn per_vertex(&self, values: &[f64], what: &str) -> Result<mmg_sys_int, MesherError> {
        let (np, _) = self.counts();
        if values.len() != np {
            return Err(MesherError::InvalidMesh(format!(
                "{} {what} for {np} vertices",
                values.len()
            )));
        }
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(MesherError::InvalidMesh(format!(
                "the {what} {} at vertex {i} is not finite",
                values[i]
            )));
        }
        mmg_int(np, "vertices")
    }

    /// `values` as the scalar solution `sol` at the vertices; the caller holds [`lock`].
    fn set_scalars(
        &mut self,
        sol: sys::MMG5_pSol,
        values: &[f64],
        np: mmg_sys_int,
    ) -> Result<(), MesherError> {
        let load = self.load();
        // SAFETY: the mesh and `sol` are initialized and `values` has np values, which Mmg
        // copies (it only reads the array, whatever its signature says).
        unsafe {
            set(
                "set solution size",
                sys::MMG3D_Set_solSize(
                    self.mesh,
                    sol,
                    sys::MMG5_Vertex as i32,
                    np,
                    sys::MMG5_Scalar as i32,
                ),
                load,
            )?;
            set(
                "set solution",
                sys::MMG3D_Set_scalarSols(sol, values.as_ptr().cast_mut()),
                load,
            )
        }
    }

    /// The isotropic size field: Mmg's scalar metric is the size h itself, one per vertex (um).
    ///
    /// Errors: [`MesherError::InvalidMesh`] unless there is one size per vertex;
    /// [`MesherError::SizeField`] for a size which is not finite and positive.
    pub(crate) fn set_sizes(&mut self, sizes: &[f64]) -> Result<(), MesherError> {
        let _mmg = lock();
        let np = self.per_vertex(sizes, "sizes")?;
        if let Some(i) = sizes.iter().position(|&h| h <= 0.0) {
            return Err(MesherError::SizeField(format!(
                "the size {} at vertex {i} is not positive",
                sizes[i]
            )));
        }
        let [min, max] = [f64::min, f64::max].map(|f| sizes.iter().copied().fold(sizes[0], f));
        self.sizes = Some([min, max]);
        self.set_scalars(self.met, sizes, np)
    }

    /// Sets the parameters of `options` on the mesh, with angle detection on and the level-set
    /// mode `iso` (1 or 0); `sol` is the solution of the remeshing. The caller holds [`lock`].
    fn set_options(
        &self,
        sol: sys::MMG5_pSol,
        options: &Mmg3dOptions,
        iso: i32,
    ) -> Result<(), MesherError> {
        #[allow(
            clippy::useless_conversion,
            reason = "MMG5_int is 64 bit in a build of Mmg with MMG5_INT=int64_t"
        )]
        let load = self.load();
        let iparam = |step, param: sys::MMG3D_Param, value: i32| {
            // SAFETY: the mesh and `sol` are initialized.
            let ret = unsafe {
                sys::MMG3D_Set_iparameter(self.mesh, sol, param as i32, mmg_sys_int::from(value))
            };
            set(step, ret, load)
        };
        let dparam = |step, param: sys::MMG3D_Param, value: f64| {
            // SAFETY: the mesh and `sol` are initialized.
            let ret = unsafe { sys::MMG3D_Set_dparameter(self.mesh, sol, param as i32, value) };
            set(step, ret, load)
        };
        iparam(
            "set verbosity",
            sys::MMG3D_IPARAM_verbose,
            options.verbosity,
        )?;
        if let Some(mb) = options.memory_mb {
            iparam("set memory", sys::MMG3D_IPARAM_mem, mb)?;
        }
        iparam("set angle detection", sys::MMG3D_IPARAM_angle, 1)?;
        iparam("set level-set mode", sys::MMG3D_IPARAM_iso, iso)?;
        dparam("set gradation", sys::MMG3D_DPARAM_hgrad, options.gradation)?;
        dparam("set hausdorff", sys::MMG3D_DPARAM_hausd, options.hausdorff)
    }

    /// Remeshes to the size field of [`Mmg3d::set_sizes`] (`MMG3D_mmg3dlib`): the remeshed mesh.
    ///
    /// Errors (the mesh is freed): [`MesherError::Mmg`] of step `"adapt"` if Mmg fails (out of
    /// memory, ...), or of the step of a parameter Mmg refuses.
    pub(crate) fn adapt(self, options: &Mmg3dOptions) -> Result<Mmg3d, MesherError> {
        self.locked(|mmg| {
            mmg.set_options(mmg.met, options, 0)?;
            let load = mmg.load();
            // SAFETY: the mesh and the metric are initialized.
            remeshed(
                "adapt",
                unsafe { sys::MMG3D_mmg3dlib(mmg.mesh, mmg.met) },
                load,
            )
        })
    }

    /// Improves the elements of the mesh (`MMG3D_mmg3dlib` with `MMG3D_IPARAM_optim`, which
    /// keeps the edge lengths of the mesh as its size field): Mmg moves, swaps, collapses and
    /// inserts vertices, in the volume and on the boundary, where it keeps the surface within the
    /// Hausdorff distance of `options` of the boundary it is given and keeps its ridges (angle
    /// detection). So it removes slivers which a cut left at a wall, those with a degenerate
    /// boundary face too, which an optimisation of the volume alone (`MMG3D_IPARAM_nosurf`)
    /// cannot. No size field may be set ([`Mmg3d::set_sizes`]): Mmg refuses `optim` with an
    /// input metric.
    ///
    /// Errors (the mesh is freed): [`MesherError::Mmg`] of step `"optimize"` if Mmg fails, or of
    /// the step of a parameter Mmg refuses.
    pub(crate) fn optimize(self, options: &Mmg3dOptions) -> Result<Mmg3d, MesherError> {
        self.locked(|mmg| {
            mmg.set_options(mmg.met, options, 0)?;
            let load = mmg.load();
            // SAFETY: the mesh and the metric are initialized.
            let ret = unsafe {
                sys::MMG3D_Set_iparameter(mmg.mesh, mmg.met, sys::MMG3D_IPARAM_optim as i32, 1)
            };
            set("set optimisation mode", ret, load)?;
            // SAFETY: the mesh and the metric (without values) are initialized.
            remeshed(
                "optimize",
                unsafe { sys::MMG3D_mmg3dlib(mmg.mesh, mmg.met) },
                load,
            )
        })
    }

    /// Discretizes the zero level set of `level_set` (one value per vertex) and remeshes to the
    /// size field of [`Mmg3d::set_sizes`] (`MMG3D_mmg3dls`): the tetrahedra where the level set
    /// is positive get the reference [`MG_PLUS`], the others [`MG_MINUS`]: the remeshed mesh.
    ///
    /// Errors (the mesh is freed): [`MesherError::InvalidMesh`] unless there is one finite value
    /// per vertex; [`MesherError::Mmg`] of step `"cut"` if Mmg fails, or of the step of a
    /// parameter Mmg refuses.
    pub(crate) fn cut(
        self,
        level_set: &[f64],
        options: &Mmg3dOptions,
    ) -> Result<Mmg3d, MesherError> {
        self.locked(|mmg| {
            let np = mmg.per_vertex(level_set, "level-set values")?;
            mmg.set_scalars(mmg.ls, level_set, np)?;
            mmg.set_options(mmg.ls, options, 1)?;
            let load = mmg.load();
            // SAFETY: the mesh and the level set are initialized.
            let ret = unsafe {
                sys::MMG3D_Set_dparameter(mmg.mesh, mmg.ls, sys::MMG3D_DPARAM_ls as i32, 0.0)
            };
            set("set level-set value", ret, load)?;
            // SAFETY: the mesh, the level set and the metric are initialized (Mmg ignores a
            // metric without values).
            remeshed(
                "cut",
                unsafe { sys::MMG3D_mmg3dls(mmg.mesh, mmg.ls, mmg.met) },
                load,
            )
        })
    }

    /// The numbers of vertices and of tetrahedra.
    pub(crate) fn counts_now(&self) -> (usize, usize) {
        let _mmg = lock();
        self.counts()
    }

    /// The vertices (um).
    pub(crate) fn vertices(&self) -> Vec<[f64; 3]> {
        let _mmg = lock();
        let (np, _) = self.counts();
        let mut vertices = vec![[0.0; 3]; np];
        // SAFETY: `vertices` has 3 np contiguous values; Mmg skips the arrays passed as null.
        let ret = unsafe {
            sys::MMG3D_Get_vertices(
                self.mesh,
                vertices.as_mut_ptr().cast(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        assert_eq!(ret, 1, "MMG3D_Get_vertices of an initialized mesh");
        vertices
    }

    /// The tetrahedra (0-based vertex indices, positively oriented) with Mmg's reference.
    #[allow(
        clippy::useless_conversion,
        reason = "MMG5_int is 64 bit in a build of Mmg with MMG5_INT=int64_t"
    )]
    pub(crate) fn tetrahedra(&self) -> Vec<([u32; 4], i32)> {
        let _mmg = lock();
        let (_, ne) = self.counts();
        let mut tetra: Vec<[mmg_sys_int; 4]> = vec![[0; 4]; ne];
        let mut refs: Vec<mmg_sys_int> = vec![0; ne];
        // SAFETY: `tetra` has 4 ne contiguous values and `refs` ne; Mmg skips the array passed
        // as null.
        let ret = unsafe {
            sys::MMG3D_Get_tetrahedra(
                self.mesh,
                tetra.as_mut_ptr().cast(),
                refs.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        assert_eq!(ret, 1, "MMG3D_Get_tetrahedra of an initialized mesh");
        let index = |v: mmg_sys_int| u32::try_from(v - 1).expect("Mmg's vertices count from 1");
        tetra
            .into_iter()
            .zip(refs)
            .map(|(t, r)| {
                let reference = i32::try_from(r).expect("Mmg's references fit i32");
                (t.map(index), reference)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::kuhn;

    /// The signed volume of `t`.
    fn volume(vertices: &[[f64; 3]], t: [u32; 4]) -> f64 {
        let [a, b, c, d] = t.map(|v| vertices[v as usize]);
        let e = |p: [f64; 3]| [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
        let (u, v, w) = (e(b), e(c), e(d));
        (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0]))
            / 6.0
    }

    /// The mean length of the edges of the tetrahedra.
    fn mean_edge(vertices: &[[f64; 3]], tetrahedra: &[([u32; 4], i32)]) -> f64 {
        let mut edges: Vec<[u32; 2]> = Vec::new();
        for (t, _) in tetrahedra {
            for a in 0..4 {
                for b in a + 1..4 {
                    edges.push([t[a].min(t[b]), t[a].max(t[b])]);
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let length = |[a, b]: [u32; 2]| {
            let (p, q) = (vertices[a as usize], vertices[b as usize]);
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
        };
        edges.iter().map(|&e| length(e)).sum::<f64>() / edges.len() as f64
    }

    /// Natively Mmg allows itself half the physical memory (the wasm32 build, the whole address
    /// space: `wasm/host/tests/lobule3d.rs`).
    #[cfg(target_os = "linux")]
    #[test]
    fn memory_limit_is_half_the_physical_memory() {
        let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap();
        let total_kib: usize = (meminfo.lines())
            .find_map(|line| line.strip_prefix("MemTotal:"))
            .and_then(|kib| kib.trim().strip_suffix(" kB"))
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(mmg_memory_limit().unwrap(), total_kib * 1024 / 2);
    }

    #[test]
    fn adapt_refines_a_cube_to_the_size() {
        let (vertices, tetrahedra) = kuhn([1; 3], |_, i| f64::from(i) * 1000.0);
        let mut mmg = Mmg3d::new(&vertices, &tetrahedra).unwrap();
        mmg.set_sizes(&vec![250.0; vertices.len()]).unwrap();
        // The flat faces of the cube are insensitive to the Hausdorff distance.
        let mmg = mmg.adapt(&Mmg3dOptions::new(1.0)).unwrap();

        let (vertices, tetrahedra) = (mmg.vertices(), mmg.tetrahedra());
        assert!(tetrahedra.len() > 6, "{} tetrahedra", tetrahedra.len());
        let volumes: Vec<f64> = tetrahedra
            .iter()
            .map(|&(t, _)| volume(&vertices, t))
            .collect();
        assert!(volumes.iter().all(|&v| v > 0.0));
        let total: f64 = volumes.iter().sum();
        assert!((total - 1e9).abs() <= 1e-9 * 1e9, "volume {total}");
        let mean = mean_edge(&vertices, &tetrahedra);
        assert!(
            (0.7 * 250.0..=1.4 * 250.0).contains(&mean),
            "mean edge {mean}"
        );
    }

    /// The 10^3 cubes of side 100 um and the signed distance from the sphere of radius 300 um
    /// at their centre.
    fn sphere_in_cubes() -> (Vec<[f64; 3]>, Vec<[u32; 4]>, Vec<f64>) {
        let (vertices, tetrahedra) = kuhn([10; 3], |_, i| f64::from(i) * 100.0);
        let phi = vertices
            .iter()
            .map(|x| {
                ((x[0] - 500.0).powi(2) + (x[1] - 500.0).powi(2) + (x[2] - 500.0).powi(2)).sqrt()
                    - 300.0
            })
            .collect();
        (vertices, tetrahedra, phi)
    }

    /// The volume of the part of `t` where the linear interpolant of the values `phi` at its
    /// vertices is negative (a value 0 counts as positive), exact: the part is a tetrahedron, a
    /// tetrahedron less a tetrahedron, or a prism, each cut at the zero crossings of the edges.
    fn negative_volume(vertices: &[[f64; 3]], t: [u32; 4], phi: &[f64]) -> f64 {
        let x = |v: u32| vertices[v as usize];
        let f = |v: u32| phi[v as usize];
        // The zero crossing on the edge from `a` (negative) to `b` (positive).
        let cross = |a: u32, b: u32| {
            let s = f(a) / (f(a) - f(b));
            let (p, q) = (x(a), x(b));
            [0, 1, 2].map(|k| p[k] + s * (q[k] - p[k]))
        };
        let tet = |p: [[f64; 3]; 4]| volume(&p, [0, 1, 2, 3]).abs();
        let (negative, positive): (Vec<u32>, Vec<u32>) = t.iter().partition(|&&v| f(v) < 0.0);
        match (negative.as_slice(), positive.as_slice()) {
            ([], _) => 0.0,
            (_, []) => volume(vertices, t).abs(),
            (&[a], &[b, c, d]) => tet([x(a), cross(a, b), cross(a, c), cross(a, d)]),
            (&[a, b, c], &[d]) => {
                volume(vertices, t).abs() - tet([x(d), cross(a, d), cross(b, d), cross(c, d)])
            }
            (&[a, b], &[c, d]) => {
                // The prism of the triangles (a, ac, ad) and (b, bc, bd), in three tetrahedra.
                let p = [
                    x(a),
                    cross(a, c),
                    cross(a, d),
                    x(b),
                    cross(b, c),
                    cross(b, d),
                ];
                tet([p[0], p[1], p[2], p[5]])
                    + tet([p[0], p[1], p[5], p[4]])
                    + tet([p[0], p[4], p[5], p[3]])
            }
            _ => unreachable!("four vertices"),
        }
    }

    #[test]
    fn negative_volume_of_a_tetrahedron_is_exact() {
        // The unit tetrahedron (volume 1/6) and linear functions with 0 to 4 negative vertices.
        let vertices = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        for (phi, expected) in [
            // x + y + z - 1/2 < 0: the tetrahedron scaled by 1/2.
            ([-0.5, 0.5, 0.5, 0.5], 1.0 / 48.0),
            // x + y - 1/2 < 0: the cross-sections (1/2) min(1/2, 1 - z)^2, integrated over z.
            ([-0.5, 0.5, 0.5, -0.5], 1.0 / 12.0),
            // x - 1/2 < 0: the whole less the tetrahedron x >= 1/2, scaled by 1/2.
            ([-0.5, 0.5, -0.5, -0.5], 7.0 / 48.0),
            ([-1.0, -1.0, -1.0, -1.0], 1.0 / 6.0),
            ([0.0, 1.0, 1.0, 1.0], 0.0),
        ] {
            let got = negative_volume(&vertices, [0, 1, 2, 3], &phi);
            assert!(
                (got - expected).abs() <= 1e-15,
                "{phi:?}: {got} != {expected}"
            );
        }
    }

    #[test]
    fn cut_keeps_the_sign_of_the_level_set() {
        let (vertices, tetrahedra, phi) = sphere_in_cubes();
        // The exact volumes of the two sides of the zero set of the P1 interpolant of phi on the
        // input mesh, which is what Mmg cuts.
        let p1_minus: f64 = tetrahedra
            .iter()
            .map(|&t| negative_volume(&vertices, t, &phi))
            .sum();
        let p1_plus = 1e9 - p1_minus;
        let mut mmg = Mmg3d::new(&vertices, &tetrahedra).unwrap();
        mmg.set_sizes(&vec![50.0; vertices.len()]).unwrap();
        // h^2 / (8 r) = 50^2 / (8 * 300).
        let mmg = mmg.cut(&phi, &Mmg3dOptions::new(1.0)).unwrap();

        let (vertices, tetrahedra) = (mmg.vertices(), mmg.tetrahedra());
        assert!(
            tetrahedra
                .iter()
                .all(|&(_, r)| r == MG_PLUS || r == MG_MINUS)
        );
        let side_volume = |reference: i32| -> f64 {
            tetrahedra
                .iter()
                .filter(|&&(_, r)| r == reference)
                .map(|&(t, _)| volume(&vertices, t))
                .sum()
        };
        let (plus, minus) = (side_volume(MG_PLUS), side_volume(MG_MINUS));
        // Mmg cuts the zero set of the P1 interpolant of phi exactly (without remeshing, with
        // noinsert, noswap and nomove, the negative side is the P1 volume to 1e-4); its remeshing
        // then rebuilds the wall as a curved surface, which moves it toward the true sphere (the
        // negative side 1.02 to 1.03 times the P1 volume for hausdorff 10 to 0.1). So each side
        // lies between the P1 cut and the ball. The P1 zero set on the 100 um grid lies inside the
        // sphere (phi is convex): about 6 % of the ball, of which the remeshing recovers about
        // half, so the ball itself is matched within 4 % only. That is why the mesher adapts
        // before it cuts.
        let ball = 4.0 / 3.0 * std::f64::consts::PI * 300f64.powi(3);
        assert!(
            p1_minus < minus && minus < ball,
            "negative side {minus}, not between the P1 cut {p1_minus} and the ball {ball}"
        );
        assert!(
            1e9 - ball < plus && plus < p1_plus,
            "positive side {plus}, not between the box less the ball {} and the P1 cut {p1_plus}",
            1e9 - ball
        );
        assert!(
            ((minus - ball) / ball).abs() <= 0.04,
            "negative side {minus}, ball {ball}"
        );
    }

    /// A square of side 100 um, one area, its border tagged `cut`, and its size field (2 um at the
    /// border, 10 um from 40 um on).
    fn square() -> (crate::Domain, crate::Size) {
        use contracts::{AreaPolygon, EdgeChain, Polygons, SizeField};
        let ring = vec![
            [0.0, 0.0],
            [100.0, 0.0],
            [100.0, 100.0],
            [0.0, 100.0],
            [0.0, 0.0],
        ];
        let domain = crate::Domain::from_polygons(&Polygons {
            areas: vec![AreaPolygon {
                tag: "tissue".to_string(),
                value: 1,
                rings: vec![ring.clone()],
            }],
            edges: vec![EdgeChain {
                tag: "cut".to_string(),
                value: 1,
                points: ring,
            }],
        })
        .unwrap();
        let spec = SizeField {
            min_um: 2.0,
            max_um: 10.0,
            dist_min_um: 4.0,
            dist_max_um: 40.0,
            walls: vec!["cut".to_string()],
        };
        let size = crate::Size::new(&spec, &domain).unwrap();
        (domain, size)
    }

    #[test]
    fn mmg_calls_from_threads_are_serialized() {
        // Mmg's 2D and 3D libraries share global function pointers, which MMG3D_Init_mesh and
        // every remeshing set: 2D adaptations through PETSc on this thread while threads build,
        // adapt, read and free 3D meshes, in one process (nextest runs each test in a process of
        // its own; this test makes the threads share one).
        let petsc = petsc::Petsc::init(&[]).unwrap();
        let (domain, size) = square();
        let input = crate::triangulate(&domain, &size).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    for _ in 0..4 {
                        let (vertices, tetrahedra) = kuhn([2; 3], |_, i| f64::from(i) * 500.0);
                        let mut mmg = Mmg3d::new(&vertices, &tetrahedra).unwrap();
                        mmg.set_sizes(&vec![250.0; vertices.len()]).unwrap();
                        let mmg = mmg.adapt(&Mmg3dOptions::new(1.0)).unwrap();
                        let vertices = mmg.vertices();
                        let total: f64 = mmg
                            .tetrahedra()
                            .iter()
                            .map(|&(t, _)| volume(&vertices, t))
                            .sum();
                        assert!((total - 1e9).abs() <= 1.0, "volume {total}");
                    }
                });
            }
            for _ in 0..4 {
                let adapted = crate::adapt(&petsc, &input, &size).unwrap();
                let area: f64 = adapted
                    .triangles
                    .iter()
                    .map(|t| {
                        let [a, b, c] = t.map(|v| adapted.vertices[v as usize]);
                        0.5 * crate::tagged::twice_area(a, b, c)
                    })
                    .sum();
                assert!((area - 1e4).abs() <= 1e-6, "area {area}");
            }
        });
    }

    #[test]
    fn wrong_sizes_length_is_invalid_mesh() {
        assert!(matches!(
            Mmg3d::new(&[], &[]),
            Err(MesherError::InvalidMesh(_))
        ));
        let (vertices, tetrahedra) = kuhn([1; 3], |_, i| f64::from(i) * 1000.0);
        let mut mmg = Mmg3d::new(&vertices, &tetrahedra).unwrap();
        let err = mmg.set_sizes(&[250.0; 3]).unwrap_err();
        assert!(matches!(err, MesherError::InvalidMesh(_)), "{err:?}");
        assert_eq!(err.to_string(), "invalid mesh: 3 sizes for 8 vertices");
    }

    /// The smallest dihedral angle (degrees) of `tetrahedra`.
    fn min_dihedral(vertices: &[[f64; 3]], tetrahedra: &[([u32; 4], i32)]) -> f64 {
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let mut smallest = 180.0f64;
        for &(t, _) in tetrahedra {
            let p = t.map(|v| vertices[v as usize]);
            for (a, b, c, d) in [
                (0, 1, 2, 3),
                (0, 2, 1, 3),
                (0, 3, 1, 2),
                (1, 2, 0, 3),
                (1, 3, 0, 2),
                (2, 3, 0, 1),
            ] {
                let e = sub(p[b], p[a]);
                let (n1, n2) = (cross(e, sub(p[c], p[a])), cross(e, sub(p[d], p[a])));
                let cos = dot(n1, n2) / (dot(n1, n1) * dot(n2, n2)).sqrt();
                smallest = smallest.min(cos.clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        smallest
    }

    #[test]
    fn optimize_improves_a_cut_and_keeps_its_wall() {
        // The ball of the sphere cut (radius 300 um, size 50 um, Hausdorff distance 1 um): the
        // optimisation of the tetrahedra inside it raises their smallest dihedral angle, keeps
        // the volume to 1 % and the wall within the Hausdorff distance of the sphere's cut.
        let (vertices, tetrahedra, phi) = sphere_in_cubes();
        let mut mmg = Mmg3d::new(&vertices, &tetrahedra).unwrap();
        mmg.set_sizes(&vec![50.0; vertices.len()]).unwrap();
        let options = Mmg3dOptions::new(1.0);
        let cut = mmg.cut(&phi, &options).unwrap();
        let (cut_vertices, cut_tetrahedra) = (cut.vertices(), cut.tetrahedra());
        let ball: Vec<[u32; 4]> = (cut_tetrahedra.iter())
            .filter(|&&(_, r)| r == MG_MINUS)
            .map(|&(t, _)| t)
            .collect();
        let refs: Vec<([u32; 4], i32)> = ball.iter().map(|&t| (t, 0)).collect();
        let before = min_dihedral(&cut_vertices, &refs);
        let volume_before: f64 = ball.iter().map(|&t| volume(&cut_vertices, t).abs()).sum();
        drop(cut);
        let radius = |x: [f64; 3]| {
            ((x[0] - 500.0).powi(2) + (x[1] - 500.0).powi(2) + (x[2] - 500.0).powi(2)).sqrt()
        };
        // The largest distance of a vertex of the wall (the boundary faces) from the sphere.
        let wall = |vertices: &[[f64; 3]], tetrahedra: &[[u32; 4]]| {
            (crate::volume::boundary_faces(vertices, tetrahedra)
                .unwrap()
                .iter())
            .flatten()
            .map(|&v| (radius(vertices[v as usize]) - 300.0).abs())
            .fold(0.0f64, f64::max)
        };

        // Only the ball, its vertices renumbered (Mmg needs every vertex used).
        let minus = cut_tetrahedra
            .iter()
            .map(|&(t, r)| (t, if r == MG_MINUS { MG_PLUS } else { MG_MINUS }))
            .collect();
        let (used, ball) = crate::volume::positive(&cut_vertices, minus);
        let wall_before = wall(&used, &ball);
        let optimized = Mmg3d::new(&used, &ball)
            .unwrap()
            .optimize(&options)
            .unwrap();
        let (after_vertices, after) = (optimized.vertices(), optimized.tetrahedra());
        let after_min = min_dihedral(&after_vertices, &after);
        assert!(after_min > before, "{before} -> {after_min}");
        let volume_after: f64 = after.iter().map(|&(t, _)| volume(&after_vertices, t)).sum();
        assert!(after.iter().all(|&(t, _)| volume(&after_vertices, t) > 0.0));
        assert!(
            (volume_after - volume_before).abs() <= 0.01 * volume_before,
            "{volume_before} -> {volume_after}"
        );
        let after: Vec<[u32; 4]> = after.into_iter().map(|(t, _)| t).collect();
        let wall_after = wall(&after_vertices, &after);
        assert!(
            wall_after <= wall_before + 1.0,
            "{wall_before} -> {wall_after}"
        );
    }

    /// The area of the boundary faces of `tetrahedra` whose three vertices lie on the plane
    /// `z = level` (to 1e-9 um).
    fn plane_area(vertices: &[[f64; 3]], tetrahedra: &[[u32; 4]], level: f64) -> f64 {
        (crate::volume::boundary_faces(vertices, tetrahedra)
            .unwrap()
            .iter())
        .filter(|f| {
            f.iter()
                .all(|&v| (vertices[v as usize][2] - level).abs() <= 1e-9)
        })
        .map(|f| {
            let [a, b, c] = f.map(|v| vertices[v as usize]);
            let (u, w) = ([b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]]);
            0.5 * (u[0] * w[1] - u[1] * w[0]).abs()
        })
        .sum()
    }

    #[test]
    fn optimize_keeps_the_planes_of_their_own_reference() {
        // A cube of 300 um cut by a tube of radius 60 um tilted by 60 degrees from z: its wall
        // meets the planes z = 0 and z = 300 at a crease of 30 degrees from flat on one side,
        // which Mmg's angle detection (45 degrees) misses. With the faces of the two planes as
        // reference 1 and the others as 2, the optimisation keeps every point of the planes on
        // them (to 1e-9 um): the area of the faces on each plane stays. (This mesh keeps its
        // planes without the references too, at tilts of 60 to 80 degrees and sizes of 25 to 40
        // um; the case which needs them, a tilted portal tract at the crease of the lateral
        // border with a plane, is `edge_specs_mesh_or_refuse` of tests/volume.rs.)
        let (vertices, tetrahedra) = kuhn([6; 3], |_, i| f64::from(i) * 50.0);
        let tilt = 60f64.to_radians();
        let axis = [tilt.sin(), 0.0, tilt.cos()];
        let phi: Vec<f64> = (vertices.iter())
            .map(|x| {
                let d = [x[0] - 150.0, x[1] - 150.0, x[2] - 150.0];
                let along = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2];
                let r2 = d.iter().map(|c| c * c).sum::<f64>() - along * along;
                r2.sqrt() - 60.0
            })
            .collect();
        let mut mmg = Mmg3d::new(&vertices, &tetrahedra).unwrap();
        mmg.set_sizes(&vec![25.0; vertices.len()]).unwrap();
        let options = Mmg3dOptions::new(1.0);
        let cut = mmg.cut(&phi, &options).unwrap();
        let (vertices, tetrahedra) = crate::volume::positive(&cut.vertices(), cut.tetrahedra());
        drop(cut);
        let on_plane = |v: u32| {
            let z = vertices[v as usize][2];
            z.abs() <= 1e-9 || (z - 300.0).abs() <= 1e-9
        };
        let triangles: Vec<([u32; 3], i32)> =
            (crate::volume::boundary_faces(&vertices, &tetrahedra)
                .unwrap()
                .into_iter())
            .map(|f| (f, if f.iter().all(|&v| on_plane(v)) { 1 } else { 2 }))
            .collect();
        let areas = [0.0, 300.0].map(|z| plane_area(&vertices, &tetrahedra, z));
        // The planes less the tube's two ellipses of pi r^2 / cos(60 degrees), more or less.
        assert!(areas.iter().all(|&a| a > 0.5 * 9e4), "{areas:?}");

        let optimized = Mmg3d::with_triangles(&vertices, &tetrahedra, &triangles)
            .unwrap()
            .optimize(&options)
            .unwrap();
        let after_vertices = optimized.vertices();
        let after: Vec<[u32; 4]> = (optimized.tetrahedra().into_iter())
            .map(|(t, _)| t)
            .collect();
        let after_areas = [0.0, 300.0].map(|z| plane_area(&after_vertices, &after, z));
        for (a, b) in areas.iter().zip(after_areas) {
            assert!((a - b).abs() <= 1e-6 * a, "{areas:?} -> {after_areas:?}");
        }
    }

    #[test]
    fn triangle_beyond_the_vertices_is_an_error() {
        let (vertices, tetrahedra) = kuhn([1; 3], |_, i| f64::from(i) * 100.0);
        let Err(err) = Mmg3d::with_triangles(&vertices, &tetrahedra, &[([0, 1, 8], 1)]) else {
            panic!("a triangle beyond the vertices was accepted");
        };
        assert!(matches!(err, MesherError::InvalidMesh(_)), "{err:?}");
        assert_eq!(
            err.to_string(),
            "invalid mesh: triangle 0 [0, 1, 8] has a vertex beyond the 8 vertices"
        );
    }

    #[test]
    fn mmg_failure_is_an_error() {
        let (vertices, tetrahedra, _) = sphere_in_cubes();
        let mut mmg = Mmg3d::new(&vertices, &tetrahedra).unwrap();
        mmg.set_sizes(&vec![5.0; vertices.len()]).unwrap();
        let options = Mmg3dOptions {
            memory_mb: Some(1),
            ..Mmg3dOptions::new(1.0)
        };
        // Mmg prints its error of the allocation ("## Error: unable to allocate ... Exit
        // program.") to stderr even when silent; it is expected, and the process goes on.
        let Err(err) = mmg.adapt(&options) else {
            panic!("a remeshing in 1 MB succeeded");
        };
        let MesherError::Mmg {
            step,
            code,
            vertices: np,
            tetrahedra: ne,
            sizes,
        } = err
        else {
            panic!("{err:?}");
        };
        assert_eq!(step, "adapt");
        assert_ne!(code, 0);
        // The mesh it started from.
        assert_eq!((np, ne), (vertices.len(), tetrahedra.len()));
        assert_eq!(sizes, Some([5.0, 5.0]));
        assert_eq!(
            err.to_string(),
            format!(
                "Mmg failed in adapt (code {code}) on {np} vertices and {ne} tetrahedra, sizes \
                 5.000 to 5.000 um; Mmg stops when it needs more than half the physical memory \
                 (in the browser build, more than the memory of the page), so a mesh too fine \
                 fails this way: a coarser size field (larger wall_um and interior_um) gives \
                 fewer elements"
            )
        );
    }
}
