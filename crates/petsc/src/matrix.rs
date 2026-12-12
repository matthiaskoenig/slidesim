//! `Mat`: shell matrices backed by Rust operators, and AIJ matrices assembled from COO, whose
//! multiply may run on threads ([`Matrix::set_mult`]).

use std::ffi::{CStr, c_void};
use std::ptr::{null, null_mut};
#[cfg(feature = "test-counters")]
use std::sync::atomic::{AtomicUsize, Ordering};

use parallel::Parallel;
use rayon::prelude::*;

use crate::error::callback;
use crate::error::{check, ensure_alive};
use crate::{
    AsVec, AsVecMut, Comm, Error, MemoryType, Result, VecMut, VecRef, alive, chk, string_from, sys,
    to_int,
};

/// The rows of a block of the multiply on threads ([`Matrix::set_mult`]): about 7,000 products
/// on the meshes of P1 triangles (7 entries a row), 5 to 10 microseconds, enough to make the
/// cost of handing a block to a thread small, and blocks enough per thread on the finest levels
/// (12 on the lobule's 12,000 rows, 80 on the 82,000 of the 7 lobules). The results do not
/// depend on it: every row is summed by one thread, in its order.
const MULT_BLOCK: usize = 1024;

/// The nonzeros of a block of [`Matrix::set_values_coo_on`]: each is the sum of its few COO
/// entries (about 4 a nonzero on the meshes of P1 triangles), so a block is some microseconds of
/// work, and the finest level of the 7 lobules has about 140 of them on one process. The values do
/// not depend on it: every nonzero is summed by one thread, in PETSc's order.
const COO_BLOCK: usize = 4096;

/// The name of the threads ([`Parallel`]) of a block of an AIJ matrix whose multiply is
/// [`Matrix::set_mult`]'s, composed with the block.
const PARALLEL: &CStr = c"voxstrata_parallel";

/// The calls of the multiply of [`Matrix::set_mult`] in this process, and its blocks of rows
/// which ran on a thread other than PETSc's owner, for the tests (see [`threaded_mults`]); with
/// the feature `test-counters` only.
#[cfg(feature = "test-counters")]
static MULTS: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "test-counters")]
static BLOCKS_OFF_OWNER: AtomicUsize = AtomicUsize::new(0);

/// What the multiply of [`Matrix::set_mult`] did in this process so far ([`threaded_mults`]).
#[cfg(feature = "test-counters")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadedMults {
    /// The calls of `MatMult` and `MatMultAdd` of a `MATSEQAIJ` matrix or block it answered.
    pub calls: usize,
    /// The blocks of rows of those calls which a thread of the pool ran, not PETSc's owner.
    pub blocks_off_owner: usize,
}

/// What the multiply of [`Matrix::set_mult`] did in this process so far: for the tests, which
/// check that PETSc's multiply calls it and that the threads of the pool take part. With the
/// feature `test-counters` only.
#[cfg(feature = "test-counters")]
pub fn threaded_mults() -> ThreadedMults {
    ThreadedMults {
        calls: MULTS.load(Ordering::Relaxed),
        blocks_off_owner: BLOCKS_OFF_OWNER.load(Ordering::Relaxed),
    }
}

/// A linear operator applied by Rust code: the context of a shell matrix.
///
/// PETSc lends the vectors for the duration of the call ([`VecRef`], [`VecMut`]).
pub trait ShellOperator {
    /// `y = A x`.
    fn mult(&self, x: &VecRef<'_>, y: &mut VecMut<'_>) -> Result<()>;
    /// `d = diag(A)`.
    fn diagonal(&self, d: &mut VecMut<'_>) -> Result<()>;
}

/// An owned PETSc matrix (`Mat`).
#[derive(Debug)]
pub struct Matrix {
    raw: sys::Mat,
    /// The number of COO entries of an AIJ matrix from [`Matrix::aij_coo`].
    coo_len: Option<usize>,
}

type Context = Box<dyn ShellOperator>;

impl Matrix {
    /// A square shell matrix (`MATSHELL`) with `local_rows` rows (and columns) on this process,
    /// `global_rows` in all, applied by `op`. PETSc owns `op` and drops it with the matrix,
    /// which may outlive this wrapper (for example in a `KSP`).
    pub fn shell(
        comm: &Comm,
        local_rows: usize,
        global_rows: usize,
        op: Box<dyn ShellOperator>,
    ) -> Result<Matrix> {
        let m = to_int(local_rows, "local rows")?;
        let n = to_int(global_rows, "global rows")?;
        ensure_alive("MatCreateShell")?;
        // A thin pointer to the trait object, the shell context.
        let ctx: *mut Context = Box::into_raw(Box::new(op));
        let mut raw = null_mut();
        // SAFETY: `ctx` stays valid until `destroy_context` (or the cleanup below) frees it.
        // The destroy function can only be set once the context is (MatShellSetContextDestroy
        // does nothing without one).
        let created = check(
            unsafe { sys::MatCreateShell(comm.as_raw(), m, m, n, n, ctx.cast(), &mut raw) },
            "MatCreateShell",
        )
        .and_then(|()| {
            check(
                unsafe { sys::MatShellSetContextDestroy(raw, Some(destroy_context)) },
                "MatShellSetContextDestroy",
            )
        });
        let matrix = Matrix { raw, coo_len: None };
        if let Err(e) = created {
            drop(matrix);
            drop(unsafe { Box::from_raw(ctx) });
            return Err(e);
        }
        // From here PETSc owns the context.
        let mult = shell_mult as unsafe extern "C" fn(_, _, _) -> _;
        let diagonal = shell_diagonal as unsafe extern "C" fn(_, _) -> _;
        // SAFETY: the functions have the signatures PETSc casts them back to.
        chk!(unsafe { sys::MatShellSetOperation(raw, sys::MATOP_MULT, erase(mult as *const ())) });
        chk!(unsafe {
            sys::MatShellSetOperation(raw, sys::MATOP_GET_DIAGONAL, erase(diagonal as *const ()))
        });
        Ok(matrix)
    }

    /// A square AIJ matrix with `local_rows` rows (and columns) on this process, `global_rows`
    /// in all, and nonzeros at the (global) indices `coo_i[k]`, `coo_j[k]`
    /// (`MatSetPreallocationCOO`). Repeated entries are summed; negative indices are ignored.
    /// PETSc options such as `-mat_type` select the backend before COO preallocation.
    /// The values come from [`Matrix::set_values_coo`].
    pub fn aij_coo(
        comm: &Comm,
        local_rows: usize,
        global_rows: usize,
        coo_i: &[i64],
        coo_j: &[i64],
    ) -> Result<Matrix> {
        if coo_i.len() != coo_j.len() {
            return Err(Error::new(
                sys::PETSC_ERR_ARG_SIZ,
                format!(
                    "COO indices: {} row and {} column indices",
                    coo_i.len(),
                    coo_j.len()
                ),
            ));
        }
        let m = to_int(local_rows, "local rows")?;
        let n = to_int(global_rows, "global rows")?;
        let index = |k: &i64| {
            sys::PetscInt::try_from(*k).map_err(|_| {
                Error::new(
                    sys::PETSC_ERR_ARG_OUTOFRANGE,
                    format!("COO index {k} does not fit in PetscInt"),
                )
            })
        };
        // PETSc may modify the index arrays.
        let mut i = coo_i.iter().map(index).collect::<Result<Vec<_>>>()?;
        let mut j = coo_j.iter().map(index).collect::<Result<Vec<_>>>()?;
        let mut raw = null_mut();
        chk!(unsafe { sys::MatCreate(comm.as_raw(), &mut raw) });
        let matrix = Matrix {
            raw,
            coo_len: Some(i.len()),
        };
        chk!(unsafe { sys::MatSetSizes(raw, m, m, n, n) });
        chk!(unsafe { sys::MatSetType(raw, sys::MATAIJ.as_ptr().cast()) });
        chk!(unsafe { sys::MatSetFromOptions(raw) });
        // SAFETY: `i` and `j` hold `i.len()` indices each; PETSc copies them.
        chk!(unsafe {
            sys::MatSetPreallocationCOO(
                raw,
                i.len() as sys::PetscCount,
                i.as_mut_ptr(),
                j.as_mut_ptr(),
            )
        });
        Ok(matrix)
    }

    /// Sets the values of the COO entries of [`Matrix::aij_coo`], in their order, replacing the
    /// previous values, and assembles the matrix.
    pub fn set_values_coo(&mut self, values: &[f64]) -> Result<()> {
        self.check_coo_values(values.len(), "set_values_coo")?;
        // SAFETY: `values` holds one value per COO entry (checked above).
        chk!(unsafe { sys::MatSetValuesCOO(self.raw, values.as_ptr(), sys::INSERT_VALUES) });
        Ok(())
    }

    /// Whether this matrix can assemble COO values directly from a CUDA device array.
    pub fn supports_cuda_coo(&self) -> Result<bool> {
        let mut name = null();
        chk!(unsafe { sys::MatGetType(self.raw, &mut name) });
        if name.is_null()
            || !matches!(
                unsafe { CStr::from_ptr(name) }.to_bytes(),
                b"seqaijcusparse" | b"mpiaijcusparse"
            )
        {
            return Ok(false);
        }
        let mut bound = false;
        chk!(unsafe { sys::MatBoundToCPU(self.raw, &mut bound) });
        Ok(!bound && self.coo_len.is_some())
    }

    /// Inserts borrowed host or CUDA COO values. CUDA assembly completes before the pointer
    /// is returned to its owner. Collective, as [`Matrix::set_values_coo`].
    ///
    /// # Safety
    /// `ptr` holds `len` initialized values in `memory` valid until return, on the same
    /// device as the matrix for CUDA. All ranks must supply valid arrays and compatible matrices.
    pub unsafe fn set_values_coo_raw(
        &mut self,
        ptr: *const f64,
        len: usize,
        memory: MemoryType,
    ) -> Result<()> {
        ensure_alive("MatSetValuesCOO")?;
        self.check_coo_values(len, "set_values_coo_raw")?;
        if memory == MemoryType::Cuda && !self.supports_cuda_coo()? {
            return Err(Error::new(
                sys::PETSC_ERR_SUP,
                "device COO values require a GPU-bound cuSPARSE matrix",
            ));
        }
        memory.fence(ptr, len)?;
        let assembly = unsafe { sys::MatSetValuesCOO(self.raw, ptr, sys::INSERT_VALUES) };
        let sync = memory.fence(ptr, len);
        check(assembly, "MatSetValuesCOO")?;
        sync
    }

    /// Errors unless the matrix is from [`Matrix::aij_coo`] and `values` holds one value per COO
    /// entry; `caller` names the function in the error.
    fn check_coo_values(&self, len: usize, caller: &str) -> Result<()> {
        match self.coo_len {
            None => Err(Error::new(
                sys::PETSC_ERR_ARG_WRONGSTATE,
                format!("{caller} needs a matrix from Matrix::aij_coo"),
            )),
            Some(n) if n != len => Err(Error::new(
                sys::PETSC_ERR_ARG_SIZ,
                format!("COO values: {len} given, {n} expected"),
            )),
            Some(_) => Ok(()),
        }
    }

    /// [`Matrix::set_values_coo`] with the entries of the rows of this process written into the
    /// arrays of the matrix on the threads of `parallel`, bit for bit as PETSc's
    /// `MatSetValuesCOO` writes them: each nonzero of the matrix (or of the diagonal and the
    /// off-diagonal block of a `MATMPIAIJ` matrix) is the sum of its entries from the left, in
    /// the order of PETSc's COO preallocation, by one thread; the entries of rows of other
    /// processes still go to them through PETSc's star forest of the preallocation and are added
    /// there after, as in PETSc. PETSc's event `MatSetValuesCOO` counts the call. PETSc is called
    /// on its owner only: the threads write the arrays the owner takes and gives back around
    /// them.
    ///
    /// The order is PETSc's own, read from its COO structures (`petsc_sys_mat_coo`, which PETSc
    /// does not install: copied from PETSc 3.26.1, and checked against the version of PETSc at
    /// build time and at run time). Collective.
    ///
    /// Errors: as [`Matrix::set_values_coo`]; the matrix is not AIJ (`PETSC_ERR_SUP`).
    /// Accelerator AIJ implementations retain PETSc's native assembly.
    pub fn set_values_coo_on(&mut self, values: &[f64], parallel: &Parallel) -> Result<()> {
        self.check_coo_values(values.len(), "set_values_coo_on")?;
        if self.has_device_kernels()? {
            return self.set_values_coo(values);
        }
        // SAFETY: all fields of the structure are counts and pointers, for which zero is valid.
        let mut coo: sys::petsc_sys_coo = unsafe { std::mem::zeroed() };
        // SAFETY: a valid matrix; the arrays stay the matrix's.
        chk!(unsafe { sys::petsc_sys_mat_coo(self.raw, &mut coo) });
        if usize::try_from(coo.n) != Ok(values.len()) {
            return Err(Error::new(
                sys::PETSC_ERR_PLIB,
                format!("COO values: {} given, PETSc has {}", values.len(), coo.n),
            ));
        }
        let blocks = self.seq_blocks()?;
        chk!(unsafe { sys::petsc_sys_log_set_values_coo_begin(self.raw) });
        // SAFETY: the arrays of the preallocation with the lengths of their documentation
        // (wrapper.h), and those of the blocks, which nothing else changes during the call.
        unsafe { insert_coo(&coo, &blocks, values, parallel) }?;
        // As MatSetValuesCOO after the values: the assembly, which needs no stash.
        let mut old = false;
        chk!(unsafe { sys::MatGetOption(self.raw, sys::MAT_NO_OFF_PROC_ENTRIES, &mut old) });
        chk!(unsafe { sys::MatSetOption(self.raw, sys::MAT_NO_OFF_PROC_ENTRIES, true) });
        chk!(unsafe { sys::MatAssemblyBegin(self.raw, sys::MAT_FINAL_ASSEMBLY) });
        chk!(unsafe { sys::MatAssemblyEnd(self.raw, sys::MAT_FINAL_ASSEMBLY) });
        chk!(unsafe { sys::MatSetOption(self.raw, sys::MAT_NO_OFF_PROC_ENTRIES, old) });
        chk!(unsafe { sys::petsc_sys_log_set_values_coo_end(self.raw) });
        Ok(())
    }

    /// Takes ownership of one reference to `raw` (for which [`Matrix::set_values_coo`] is an
    /// error).
    ///
    /// # Safety
    /// `raw` is a valid `Mat`, and the caller gives up its reference.
    pub unsafe fn from_raw(raw: sys::Mat) -> Matrix {
        Matrix { raw, coo_len: None }
    }

    pub fn as_raw(&self) -> sys::Mat {
        self.raw
    }

    /// Marks the matrix symmetric positive definite for good, also after its values change
    /// (`MatSetOption` `MAT_SPD` and `MAT_SPD_ETERNAL`): solvers and preconditioners may rely
    /// on it, for example CG to estimate eigenvalues.
    pub fn set_spd(&mut self) -> Result<()> {
        for option in [sys::MAT_SPD, sys::MAT_SPD_ETERNAL] {
            // SAFETY: a valid matrix and option.
            chk!(unsafe { sys::MatSetOption(self.raw, option, true) });
        }
        Ok(())
    }

    /// A new matrix of the layout and the nonzero pattern of this one, its values zero
    /// (`MatDuplicate` with `MAT_DO_NOT_COPY_VALUES`). It shares the coordinate pattern of
    /// [`Matrix::aij_coo`], so [`Matrix::set_values_coo`] sets its values in the same order.
    /// Collective.
    pub fn duplicate(&self) -> Result<Matrix> {
        let mut raw = null_mut();
        // SAFETY: a valid matrix; the new one is owned by the result.
        chk!(unsafe { sys::MatDuplicate(self.raw, sys::MAT_DO_NOT_COPY_VALUES, &mut raw) });
        Ok(Matrix {
            raw,
            coo_len: self.coo_len,
        })
    }

    /// Marks the matrix changed (`MatAssemblyBegin` and `MatAssemblyEnd`), for a change PETSc
    /// cannot see, as of the coefficients of a shell operator: preconditioners built from it
    /// are rebuilt at their next use. Collective.
    pub fn mark_changed(&mut self) -> Result<()> {
        // SAFETY: a valid matrix; the final assembly of an assembled matrix keeps its values.
        chk!(unsafe { sys::MatAssemblyBegin(self.raw, sys::MAT_FINAL_ASSEMBLY) });
        chk!(unsafe { sys::MatAssemblyEnd(self.raw, sys::MAT_FINAL_ASSEMBLY) });
        Ok(())
    }

    /// `y = A x`.
    pub fn mult(&self, x: &impl AsVec, y: &mut impl AsVecMut) -> Result<()> {
        chk!(unsafe { sys::MatMult(self.raw, x.as_raw(), y.as_raw()) });
        Ok(())
    }

    /// `d = diag(A)`.
    pub fn diagonal(&self, d: &mut impl AsVecMut) -> Result<()> {
        chk!(unsafe { sys::MatGetDiagonal(self.raw, d.as_raw()) });
        Ok(())
    }

    /// `z = y + A x`.
    pub fn mult_add(&self, x: &impl AsVec, y: &impl AsVec, z: &mut impl AsVecMut) -> Result<()> {
        chk!(unsafe { sys::MatMultAdd(self.raw, x.as_raw(), y.as_raw(), z.as_raw()) });
        Ok(())
    }

    /// Makes `MatMult` and `MatMultAdd` of this AIJ matrix (from [`Matrix::aij_coo`], or its
    /// [`Matrix::duplicate`]) run on the threads of `parallel`: of the `MATSEQAIJ` matrix on one
    /// process, and of both `MATSEQAIJ` blocks of a `MATMPIAIJ` matrix on several (the diagonal
    /// and the off-diagonal block, whose operations the multiply of `MATMPIAIJ` calls around its
    /// scatter of the entries of other processes, which stays PETSc's). `MatSetOperation` on
    /// the blocks: the values may change ([`Matrix::set_values_coo`]), the operations stay. A
    /// [`Matrix::duplicate`] has PETSc's own multiply again.
    ///
    /// Each row is summed by one thread in blocks of `MULT_BLOCK` rows, in the order of PETSc's
    /// own kernel (`MatMult_SeqAIJ`, `MatMultAdd_SeqAIJ`): from zero (from the entry of `y`,
    /// for `MatMultAdd`) the products of the entries of the row with `x`, one by one in the
    /// order of the columns of the row. So the results are those of PETSc's kernel bit for bit,
    /// where PETSc sums in that order: without its inode kernels (which sum the products in
    /// pairs; PETSc takes them where 20 % of the rows or more share the pattern of the row
    /// before, which no matrix of P1 elements has) and its AVX-512 kernel (a build with
    /// `-march=native` on a CPU with AVX-512F; it sums in 8 lanes): there the results are those
    /// of every other machine. They do not depend on the number of threads. The threads read the
    /// arrays of the matrix and the vectors, which the owner of PETSc takes and gives back
    /// around them: PETSc is called on its owner only.
    ///
    /// Errors: the matrix is not AIJ (`PETSC_ERR_SUP`).
    /// Accelerator AIJ implementations retain PETSc's native multiply.
    pub fn set_mult(&mut self, parallel: &Parallel) -> Result<()> {
        if self.has_device_kernels()? {
            return Ok(());
        }
        let mult = threaded_mult as unsafe extern "C" fn(_, _, _) -> _;
        let mult_add = threaded_mult_add as unsafe extern "C" fn(_, _, _, _) -> _;
        for block in self.seq_blocks()? {
            let context = Box::into_raw(Box::new(parallel.clone()));
            // SAFETY: a valid matrix; PETSc owns the context from here (it replaces one composed
            // before) and frees it with `drop_parallel` when the block is destroyed.
            let composed = check(
                unsafe {
                    sys::PetscObjectContainerCompose(
                        block.cast(),
                        PARALLEL.as_ptr(),
                        context.cast(),
                        Some(drop_parallel),
                    )
                },
                "PetscObjectContainerCompose",
            );
            if let Err(e) = composed {
                drop(unsafe { Box::from_raw(context) });
                return Err(e);
            }
            // SAFETY: the functions have the signatures PETSc casts them back to.
            chk!(unsafe { sys::MatSetOperation(block, sys::MATOP_MULT, erase(mult as *const ())) });
            chk!(unsafe {
                sys::MatSetOperation(block, sys::MATOP_MULT_ADD, erase(mult_add as *const ()))
            });
        }
        Ok(())
    }

    /// Makes the vectors PETSc creates from this matrix (`MatCreateVecs`) standard vectors
    /// (`VECSEQ` on one process, `VECMPI` on several, of the layouts of its columns and rows, as
    /// PETSc's own) whose operations are those of `kernels` ([`crate::Vector::set_operations`]):
    /// the vectors a solver or preconditioner without a DM makes from its operator before it has
    /// solved (the residual of the finest level of `PCMG`, the work vectors of its smoother), and
    /// all vectors duplicated from them. The kernels are shared by every vector made, and freed
    /// with the last object which has them. A [`Matrix::duplicate`] creates PETSc's vectors again.
    /// Accelerator AIJ implementations retain PETSc's native vector creation.
    pub fn set_vector_operations(&mut self, kernels: impl crate::VecKernels) -> Result<()> {
        if self.has_device_kernels()? {
            return Ok(());
        }
        // SAFETY: a valid matrix.
        unsafe { crate::vector::compose_kernels(self.raw.cast(), kernels) }?;
        let create = create_vecs as unsafe extern "C" fn(_, _, _) -> _;
        // SAFETY: the function has the signature PETSc casts it back to.
        chk!(unsafe {
            sys::MatSetOperation(self.raw, sys::MATOP_CREATE_VECS, erase(create as *const ()))
        });
        Ok(())
    }

    /// Whether PETSc provides accelerator-aware assembly, multiply and vector creation.
    /// Preserve these operations even when the matrix is temporarily bound to the CPU.
    fn has_device_kernels(&self) -> Result<bool> {
        let mut name = null();
        chk!(unsafe { sys::MatGetType(self.raw, &mut name) });
        // SAFETY: PETSc's type name stays valid while the matrix lives.
        let name = unsafe { string_from(name) }.unwrap_or_default();
        Ok(matches!(
            name.as_str(),
            "seqaijcusparse"
                | "mpiaijcusparse"
                | "seqaijhipsparse"
                | "mpiaijhipsparse"
                | "seqaijkokkos"
                | "mpiaijkokkos"
        ))
    }

    /// The `MATSEQAIJ` matrices of this AIJ matrix: itself, or the diagonal and the off-diagonal
    /// block of a `MATMPIAIJ` matrix. Errors for any other type.
    fn seq_blocks(&self) -> Result<Vec<sys::Mat>> {
        let mut name = null();
        chk!(unsafe { sys::MatGetType(self.raw, &mut name) });
        // SAFETY: PETSc's name of the type, valid while the matrix is.
        let name = unsafe { string_from(name) }.unwrap_or_default();
        let is = |t: &[u8]| t.strip_suffix(b"\0") == Some(name.as_bytes());
        if is(sys::MATSEQAIJ) {
            Ok(vec![self.raw])
        } else if is(sys::MATMPIAIJ) {
            let (mut diagonal, mut off) = (null_mut(), null_mut());
            // SAFETY: a valid MPIAIJ matrix; its blocks stay valid while it is.
            chk!(unsafe { sys::MatMPIAIJGetSeqAIJ(self.raw, &mut diagonal, &mut off, null_mut()) });
            Ok(vec![diagonal, off])
        } else {
            Err(Error::new(
                sys::PETSC_ERR_SUP,
                format!("the arrays of a matrix of the type {name:?} on threads: of AIJ only"),
            ))
        }
    }

    /// `s_i = sum_j |a_ij|`, the sums of the absolute values of the rows (`MatGetRowSumAbs`).
    pub fn row_sums_abs(&self, s: &mut impl AsVecMut) -> Result<()> {
        chk!(unsafe { sys::MatGetRowSumAbs(self.raw, s.as_raw()) });
        Ok(())
    }
}

impl Drop for Matrix {
    fn drop(&mut self) {
        if alive() {
            crate::error::destroyed(unsafe { sys::MatDestroy(&mut self.raw) }, "MatDestroy");
        }
    }
}

/// PETSc stores operations type-erased (`PetscErrorCodeFn`) and casts them back to their real
/// type before calling them.
pub(crate) fn erase(f: *const ()) -> sys::PetscErrorCodeFn {
    Some(unsafe { std::mem::transmute::<*const (), unsafe extern "C" fn()>(f) })
}

/// The operator of a shell matrix from [`Matrix::shell`].
///
/// # Safety
/// `a` is a shell matrix from [`Matrix::shell`].
unsafe fn operator<'a>(a: sys::Mat) -> Result<&'a dyn ShellOperator> {
    let mut ctx: *mut c_void = null_mut();
    chk!(unsafe { sys::MatShellGetContext(a, (&mut ctx as *mut *mut c_void).cast()) });
    Ok(unsafe { &**ctx.cast::<Context>() })
}

unsafe extern "C" fn shell_mult(a: sys::Mat, x: sys::Vec, y: sys::Vec) -> sys::PetscErrorCode {
    callback(c"ShellOperator::mult", || {
        // SAFETY: PETSc calls this for shells from `Matrix::shell` only, with valid vectors
        // for the duration of the call (x != y, MatMult checks).
        let op = unsafe { operator(a) }?;
        op.mult(&unsafe { VecRef::lent(x) }, &mut unsafe { VecMut::lent(y) })
    })
}

unsafe extern "C" fn shell_diagonal(a: sys::Mat, d: sys::Vec) -> sys::PetscErrorCode {
    callback(c"ShellOperator::diagonal", || {
        // SAFETY: as in `shell_mult`.
        let op = unsafe { operator(a) }?;
        op.diagonal(&mut unsafe { VecMut::lent(d) })
    })
}

/// The arrays of a `MATSEQAIJ` matrix in compressed sparse rows: the entries of row `r` are
/// `values[offsets[r]..offsets[r + 1]]` in the columns `columns[...]` (the same range), with
/// `cols` columns.
struct SeqAijArrays<'a> {
    offsets: &'a [sys::PetscInt],
    columns: &'a [sys::PetscInt],
    values: &'a [f64],
    cols: usize,
}

/// The arrays of the `MATSEQAIJ` matrix `a`, in PETSc's memory.
///
/// # Safety
/// `a` is a valid `MATSEQAIJ` matrix whose arrays nothing changes for `'a`.
unsafe fn seq_aij_arrays<'a>(a: sys::Mat) -> Result<SeqAijArrays<'a>> {
    let (mut rows, mut cols) = (0, 0);
    chk!(unsafe { sys::MatGetLocalSize(a, &mut rows, &mut cols) });
    let (mut offsets, mut columns, mut values) = (null(), null(), null_mut());
    let mut memory = sys::PETSC_MEMTYPE_HOST;
    chk!(unsafe {
        sys::MatSeqAIJGetCSRAndMemType(a, &mut offsets, &mut columns, &mut values, &mut memory)
    });
    if memory != sys::PETSC_MEMTYPE_HOST {
        return Err(Error::new(
            sys::PETSC_ERR_SUP,
            "the arrays of a matrix in the memory of a device on threads",
        ));
    }
    /// The `n` entries at `ptr`, which may be null where `n` is 0 (an empty block).
    ///
    /// # Safety
    /// `ptr` points to `n` entries, valid for `'a`.
    unsafe fn slice<'a, T>(ptr: *const T, n: usize) -> &'a [T] {
        if n == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(ptr, n) }
        }
    }
    let rows = rows as usize;
    // SAFETY: PETSc's arrays of the rows: `rows + 1` offsets, and as many columns and values as
    // the last offset says.
    let offsets = unsafe { slice(offsets, rows + 1) };
    let entries = offsets[rows] as usize;
    let arrays = SeqAijArrays {
        offsets,
        columns: unsafe { slice(columns, entries) },
        values: unsafe { slice(values.cast_const(), entries) },
        cols: cols as usize,
    };
    // The layout the multiply relies on ([`rows_from`]), as PETSc's own kernels: checked in
    // debug builds.
    debug_assert!(
        offsets[0] == 0
            && offsets.windows(2).all(|w| w[0] <= w[1])
            && arrays
                .columns
                .iter()
                .all(|&c| c >= 0 && (c as usize) < arrays.cols),
        "the arrays of an assembled MATSEQAIJ matrix"
    );
    Ok(arrays)
}

/// Where the sums of the rows of a multiply start: at zero (`y = A x`), at the entries of the
/// output (`y = y + A x` in place), or at those of another vector (`z = y + A x`).
#[derive(Clone, Copy)]
enum Start<'a> {
    Zero,
    Output,
    Of(&'a [f64]),
}

/// The rows of `a` from `first` on, one per entry of `out`: each from its `start`, the products
/// of its entries with `x` added one by one in the order of its columns (PETSc's
/// `PetscSparseDensePlusDot` without unrolling). Returns the number of rows with entries.
///
/// Panics unless `out` holds rows of `a` and `x` an entry per column.
fn rows(a: &SeqAijArrays<'_>, x: &[f64], start: Start<'_>, first: usize, out: &mut [f64]) -> usize {
    assert!(first + out.len() < a.offsets.len() && x.len() == a.cols);
    match start {
        Start::Zero => rows_from(a, x, first, out, |_, _| 0.0),
        Start::Output => rows_from(a, x, first, out, |_, out| out),
        Start::Of(y) => {
            assert!(first + out.len() <= y.len());
            // SAFETY: `y` has an entry for each row of `out` (checked above).
            rows_from(a, x, first, out, |r, _| unsafe { *y.get_unchecked(r) })
        }
    }
}

/// [`rows`] with the start `start(row, entry of out)` of the sum of each row.
#[inline(always)]
fn rows_from(
    a: &SeqAijArrays<'_>,
    x: &[f64],
    first: usize,
    out: &mut [f64],
    start: impl Fn(usize, f64) -> f64,
) -> usize {
    let SeqAijArrays {
        offsets,
        columns,
        values,
        ..
    } = *a;
    let mut nonzero = 0;
    for (k, out) in out.iter_mut().enumerate() {
        let r = first + k;
        // SAFETY: `r + 1` is an offset of `a` (checked by `rows`); the offsets of an assembled
        // matrix increase up to the number of its entries, the length of `columns` and `values`
        // (`seq_aij_arrays`), and its columns are below `cols`, the length of `x` (checked by
        // `rows`): PETSc's own kernel relies on the same.
        let (begin, end) = unsafe {
            (
                *offsets.get_unchecked(r) as usize,
                *offsets.get_unchecked(r + 1) as usize,
            )
        };
        let mut sum = start(r, *out);
        nonzero += usize::from(end > begin);
        for e in begin..end {
            unsafe {
                sum +=
                    values.get_unchecked(e) * x.get_unchecked(*columns.get_unchecked(e) as usize);
            }
        }
        *out = sum;
    }
    nonzero
}

/// `z = A x`, or `z = y + A x` with `y` (`y` may be `z`), on the threads of the matrix (see
/// [`Matrix::set_mult`]), with PETSc's count of its flops.
///
/// # Safety
/// `a` is a `MATSEQAIJ` matrix, and `x`, `y` and `z` are valid vectors for the call, `x` not `z`.
unsafe fn multiply(a: sys::Mat, x: sys::Vec, y: Option<sys::Vec>, z: sys::Vec) -> Result<()> {
    let mut context: *mut c_void = null_mut();
    chk!(unsafe {
        sys::PetscObjectContainerQuery(a.cast(), PARALLEL.as_ptr(), (&raw mut context).cast())
    });
    if context.is_null() {
        return Err(Error::new(
            sys::PETSC_ERR_PLIB,
            "the multiply of Matrix::set_mult on a matrix without its threads",
        ));
    }
    // SAFETY: the context `set_mult` composed with the matrix, which keeps it while it lives.
    let parallel = unsafe { &*context.cast::<Parallel>() };
    // SAFETY: PETSc changes no array of the matrix while it multiplies with it.
    let arrays = unsafe { seq_aij_arrays(a) }?;
    let rows = arrays.offsets.len() - 1;
    let size = |what: &str, n: usize, expected: usize| {
        if n == expected {
            Ok(())
        } else {
            Err(Error::new(
                sys::PETSC_ERR_ARG_SIZ,
                format!(
                    "{what} of {n} entries for a block of {rows} rows and {} columns",
                    arrays.cols
                ),
            ))
        }
    };
    // SAFETY: the vectors are valid for the call, and nothing else uses `z` meanwhile; where `y`
    // is `z`, it is read through `z` alone.
    let x = unsafe { VecRef::lent(x) };
    let mut z = unsafe { VecMut::lent(z) };
    // `None` for `y = A x`, `Some(None)` for `z = z + A x`, else `Some(Some(y))`.
    let start = y.map(|y| if y == z.as_raw() { None } else { Some(y) });
    let nonzero = x.with_array(|x| -> Result<usize> {
        size("x", x.len(), arrays.cols)?;
        let mut into_z = |start: Start<'_>| -> Result<usize> {
            z.with_array_mut(|z| {
                size("z", z.len(), rows)?;
                Ok(on_threads(parallel, &arrays, x, start, z))
            })?
        };
        match start {
            None => into_z(Start::Zero),
            Some(None) => into_z(Start::Output),
            Some(Some(y)) => {
                // SAFETY: as `x`.
                let y = unsafe { VecRef::lent(y) };
                y.with_array(|y| {
                    size("y", y.len(), rows)?;
                    into_z(Start::Of(y))
                })?
            }
        }
    })??;
    // PETSc's count (`PetscLogFlops`), as its kernels: a product and a sum per entry, less the
    // first sum of each row without `y`.
    let entries = arrays.values.len() as f64;
    let flops = if y.is_some() {
        2.0 * entries
    } else {
        2.0 * entries - nonzero as f64
    };
    // SAFETY: PETSc's count of the flops of this process, which its owner (this thread) adds to.
    unsafe { sys::petsc_TotalFlops += flops };
    #[cfg(feature = "test-counters")]
    MULTS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// The rows of `a` into `out` (one per row) from `start` on the threads of `parallel`, in blocks
/// of `MULT_BLOCK` rows ([`rows`]); one block or less on the calling thread, without handing
/// it to the pool. Returns the number of rows with entries.
fn on_threads(
    parallel: &Parallel,
    a: &SeqAijArrays<'_>,
    x: &[f64],
    start: Start<'_>,
    out: &mut [f64],
) -> usize {
    if out.len() <= MULT_BLOCK {
        return rows(a, x, start, 0, out);
    }
    parallel.run(|| {
        out.par_chunks_mut(MULT_BLOCK)
            .enumerate()
            .map(|(b, out)| {
                #[cfg(feature = "test-counters")]
                if !crate::is_owner() {
                    BLOCKS_OFF_OWNER.fetch_add(1, Ordering::Relaxed);
                }
                rows(a, x, start, b * MULT_BLOCK, out)
            })
            .sum()
    })
}

/// The `n` entries at `ptr`, which may be null where `n` is 0.
///
/// # Safety
/// `ptr` points to `n` entries, valid for `'a`.
unsafe fn counted<'a, T>(ptr: *const T, n: sys::PetscCount) -> &'a [T] {
    let n = usize::try_from(n).expect("a count");
    if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, n) }
    }
}

/// [`counted`], for writing.
///
/// # Safety
/// As [`counted`], and nothing else reads or writes the entries for `'a`.
unsafe fn counted_mut<'a, T>(ptr: *mut T, n: sys::PetscCount) -> &'a mut [T] {
    let n = usize::try_from(n).expect("a count");
    if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(ptr, n) }
    }
}

/// The values of the nonzeros of a `MATSEQAIJ` matrix, taken for writing (`MatSeqAIJGetArray`)
/// and given back when dropped, or by [`Taken::give_back`] with its error.
struct Taken {
    block: sys::Mat,
    values: *mut f64,
    /// The nonzeros: those of the compressed rows of the matrix.
    entries: usize,
}

impl Taken {
    /// Takes the values of `block`.
    ///
    /// # Safety
    /// `block` is a valid `MATSEQAIJ` matrix which nothing else uses while they are taken.
    unsafe fn of(block: sys::Mat) -> Result<Taken> {
        let entries = unsafe { seq_aij_arrays(block) }?.values.len();
        let mut values = null_mut();
        chk!(unsafe { sys::MatSeqAIJGetArray(block, &mut values) });
        Ok(Taken {
            block,
            values,
            entries,
        })
    }

    /// Gives the values back (`MatSeqAIJRestoreArray`, which marks the matrix changed).
    fn give_back(mut self) -> Result<()> {
        let mut values = std::mem::replace(&mut self.values, null_mut());
        // SAFETY: the array taken from the block.
        chk!(unsafe { sys::MatSeqAIJRestoreArray(self.block, &mut values) });
        Ok(())
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        if !self.values.is_null() && alive() {
            // SAFETY: as in `give_back`, on a path of an error, whose error is the one reported.
            let _ = unsafe { sys::MatSeqAIJRestoreArray(self.block, &mut self.values) };
        }
    }
}

/// The values of `MatSetValuesCOO` (`INSERT_VALUES`) of the COO entries `v` into the blocks
/// `blocks` (the matrix, or the diagonal and the off-diagonal block) by the arrays `coo` of its
/// preallocation, the sums of the entries of this process on the threads of `parallel`.
///
/// # Safety
/// `coo` holds the arrays of the preallocation of the matrix of `blocks`, valid for the call, with
/// the lengths wrapper.h documents; nothing else uses the matrix during the call.
unsafe fn insert_coo(
    coo: &sys::petsc_sys_coo,
    blocks: &[sys::Mat],
    v: &[f64],
    parallel: &Parallel,
) -> Result<()> {
    let local = [
        (coo.annz, coo.ajmap1, coo.aperm1),
        (coo.bnnz, coo.bjmap1, coo.bperm1),
    ];
    let remote = [
        (coo.annz2, coo.aimap2, coo.ajmap2, coo.aperm2),
        (coo.bnnz2, coo.bimap2, coo.bjmap2, coo.bperm2),
    ];
    let mut arrays = Vec::with_capacity(blocks.len());
    for (&block, &(nnz, ..)) in blocks.iter().zip(&local) {
        let taken = unsafe { Taken::of(block) }?;
        if usize::try_from(nnz) != Ok(taken.entries) {
            return Err(Error::new(
                sys::PETSC_ERR_PLIB,
                format!(
                    "{} nonzeros of a block, its COO preallocation has {nnz}",
                    taken.entries
                ),
            ));
        }
        arrays.push(taken);
    }
    let send = unsafe { counted(coo.cperm1, coo.sendlen as sys::PetscCount) };
    let (sendbuf, recvbuf) = (coo.sendbuf, coo.recvbuf);
    // SAFETY: `sendlen` entries of the send buffer of the preallocation.
    let packed = unsafe { counted_mut(sendbuf, coo.sendlen as sys::PetscCount) };
    for (out, &k) in packed.iter_mut().zip(send) {
        *out = v[k as usize];
    }
    let scalar = unsafe { sys::petsc_sys_mpiu_scalar() };
    let replace = unsafe { sys::petsc_sys_mpi_replace() };
    if !coo.sf.is_null() {
        chk!(unsafe {
            sys::PetscSFReduceBegin(coo.sf, scalar, sendbuf.cast(), recvbuf.cast(), replace)
        });
    }
    for (taken, &(nnz, jmap, perm)) in arrays.iter().zip(&local) {
        if nnz == 0 {
            continue;
        }
        let values = taken.values;
        let jmap = unsafe { counted(jmap, nnz + 1) };
        let perm = unsafe { counted(perm, jmap.last().copied().unwrap_or(0)) };
        let out = unsafe { counted_mut(values, nnz) };
        // The layout the sums rely on, PETSc's invariants of the preallocation: checked in debug
        // builds.
        debug_assert!(
            jmap.first() == Some(&0)
                && jmap.windows(2).all(|w| w[0] <= w[1])
                && perm.iter().all(|&k| (k as usize) < v.len()),
            "the COO arrays of PETSc's preallocation"
        );
        let sums = |(b, out): (usize, &mut [f64])| {
            let first = b * COO_BLOCK;
            let (start, end) = (first, first + out.len());
            assert!(end < jmap.len(), "a block of the nonzeros");
            for (i, out) in (start..end).zip(out) {
                let mut sum = 0.0;
                // SAFETY: `i + 1 < jmap.len()` (asserted for the block); the offsets in `jmap`
                // are monotone up to `perm.len()` and the entries of `perm` are below `v.len()`,
                // PETSc's invariants (as its own loop relies on them).
                unsafe {
                    let range =
                        *jmap.get_unchecked(i) as usize..*jmap.get_unchecked(i + 1) as usize;
                    for &k in perm.get_unchecked(range) {
                        sum += *v.get_unchecked(k as usize);
                    }
                }
                // As PETSc: the value replaced (0.0, which turns a sum of -0.0 into +0.0) plus
                // the sum.
                *out = 0.0 + sum;
            }
        };
        parallel.run(|| out.par_chunks_mut(COO_BLOCK).enumerate().for_each(sums));
    }
    if !coo.sf.is_null() {
        chk!(unsafe {
            sys::PetscSFReduceEnd(coo.sf, scalar, sendbuf.cast(), recvbuf.cast(), replace)
        });
        let received = unsafe { counted(recvbuf.cast_const(), coo.recvlen as sys::PetscCount) };
        for (taken, &(nnz2, imap, jmap, perm)) in arrays.iter().zip(&remote) {
            if nnz2 == 0 {
                continue;
            }
            let values = unsafe { counted_mut(taken.values, taken.entries as sys::PetscCount) };
            let imap = unsafe { counted(imap, nnz2) };
            let jmap = unsafe { counted(jmap, nnz2 + 1) };
            let perm = unsafe { counted(perm, jmap.last().copied().unwrap_or(0)) };
            for (i, &at) in imap.iter().enumerate() {
                for &k in &perm[jmap[i] as usize..jmap[i + 1] as usize] {
                    values[at as usize] += received[k as usize];
                }
            }
        }
    }
    for taken in arrays {
        taken.give_back()?;
    }
    Ok(())
}

unsafe extern "C" fn threaded_mult(a: sys::Mat, x: sys::Vec, y: sys::Vec) -> sys::PetscErrorCode {
    // SAFETY: PETSc calls this for the blocks of `Matrix::set_mult`, with valid vectors for the
    // call (x != y, MatMult checks).
    callback(c"Matrix::set_mult (MatMult)", || unsafe {
        multiply(a, x, None, y)
    })
}

unsafe extern "C" fn threaded_mult_add(
    a: sys::Mat,
    x: sys::Vec,
    y: sys::Vec,
    z: sys::Vec,
) -> sys::PetscErrorCode {
    // SAFETY: as `threaded_mult` (x != z, MatMultAdd checks; y may be z).
    callback(c"Matrix::set_mult (MatMultAdd)", || unsafe {
        multiply(a, x, Some(y), z)
    })
}

/// `MatCreateVecs` of a matrix of [`Matrix::set_vector_operations`]: `right` of the layout of the
/// columns, `left` of the rows (either may be null), each a standard vector with the kernels of
/// the matrix.
unsafe extern "C" fn create_vecs(
    a: sys::Mat,
    right: *mut sys::Vec,
    left: *mut sys::Vec,
) -> sys::PetscErrorCode {
    callback(
        c"Matrix::set_vector_operations (MatCreateVecs)",
        || unsafe {
            let (mut rows, mut cols) = (null_mut(), null_mut());
            chk!(sys::MatGetLayouts(a, &mut rows, &mut cols));
            // Both made before either is handed out: if the second fails, the first is
            // destroyed with it, and PETSc gets neither.
            let mut made = [None, None];
            for (vector, (out, layout)) in made.iter_mut().zip([(right, cols), (left, rows)]) {
                if out.is_null() {
                    continue;
                }
                let mut v = null_mut();
                chk!(sys::VecCreate(sys::PetscObjectComm(a.cast()), &mut v));
                // Owned from here: destroyed if the rest fails.
                let owned = vector.insert(crate::Vector::from_raw(v));
                chk!(sys::VecSetLayout(owned.as_raw(), layout));
                chk!(sys::VecSetType(
                    owned.as_raw(),
                    sys::VECSTANDARD.as_ptr().cast()
                ));
                crate::vector::share_kernels(owned.as_raw(), a.cast())?;
            }
            for (vector, out) in made.into_iter().zip([right, left]) {
                if let Some(vector) = vector {
                    *out = std::mem::ManuallyDrop::new(vector).as_raw();
                }
            }
            Ok(())
        },
    )
}

/// Drops the threads of [`Matrix::set_mult`] when PETSc destroys the block they are composed with
/// (`PetscCtxDestroyFn`: `ctx` is the address of the pointer).
unsafe extern "C" fn drop_parallel(ctx: *mut c_void) -> sys::PetscErrorCode {
    callback(c"Matrix::set_mult (drop)", || {
        let ctx = unsafe { &mut *ctx.cast::<*mut Parallel>() };
        if !ctx.is_null() {
            drop(unsafe { Box::from_raw(*ctx) });
            *ctx = null_mut();
        }
        Ok(())
    })
}

/// Drops the shell context when PETSc destroys the matrix (`PetscCtxDestroyFn`: `ctx` is the
/// address of the context pointer).
unsafe extern "C" fn destroy_context(ctx: *mut c_void) -> sys::PetscErrorCode {
    callback(c"ShellOperator::drop", || {
        let ctx = unsafe { &mut *ctx.cast::<*mut Context>() };
        if !ctx.is_null() {
            drop(unsafe { Box::from_raw(*ctx) });
            *ctx = null_mut();
        }
        Ok(())
    })
}
