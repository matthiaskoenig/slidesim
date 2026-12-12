//! `Vec`: PETSc vectors, owned ([`Vector`]) or lent by PETSc to a callback ([`VecRef`],
//! [`VecMut`]), whose operations may be Rust's ([`Vector::set_operations`]).

use std::ffi::{CStr, c_char, c_void};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ptr::{null, null_mut};
#[cfg(feature = "test-counters")]
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{callback, check};
use crate::matrix::erase;
use crate::{
    Comm, Dm, Error, Petsc, Result, Viewer, alive, c_string, chk, string_from, sys, to_int,
};

mod sealed {
    pub trait Sealed {}
}

/// Location of a borrowed native vector or COO array.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryType {
    Host,
    Cuda,
}

impl MemoryType {
    pub(crate) fn fence(self, ptr: *const f64, len: usize) -> Result<()> {
        if self == Self::Cuda {
            chk!(unsafe { sys::petsc_sys_cuda_fence(ptr.cast(), len) });
        }
        Ok(())
    }
}

/// A PETSc vector of any kind: [`Vector`], [`VecRef`] or [`VecMut`]. Sealed: its handle is
/// always a valid `Vec`.
pub trait AsVec: sealed::Sealed {
    fn as_raw(&self) -> sys::Vec;

    /// A process-local, never reused identity and the vector's PETSc modification counter.
    fn object_id_state(&self) -> Result<(u64, i64)> {
        let (mut id, mut state) = (0, 0);
        chk!(unsafe { sys::PetscObjectGetId(self.as_raw().cast(), &mut id) });
        chk!(unsafe { sys::VecGetState(self.as_raw(), &mut state) });
        Ok((id as u64, state))
    }

    /// Calls `f` with the native read-only local array, valid only during the call.
    /// CUDA work on the current device is fenced before and after the callback.
    fn with_raw_read<R>(&self, f: impl FnOnce(*const f64, usize, MemoryType) -> R) -> Result<R> {
        NativeArray::access(self.as_raw(), false, |ptr, len, memory| f(ptr, len, memory))
    }
}

/// A PETSc vector which may be written: [`Vector`] or [`VecMut`].
pub trait AsVecMut: AsVec {
    /// Calls `f` with the native write-only local array, valid only during the call.
    /// Its prior contents need not be current. CUDA work is fenced before and after `f`.
    ///
    /// # Safety
    /// The callback initializes all entries, never reads undefined values, and does not
    /// change the active CUDA device or leave work on a different device using this array.
    unsafe fn with_raw_write<R>(
        &mut self,
        f: impl FnOnce(*mut f64, usize, MemoryType) -> R,
    ) -> Result<R> {
        NativeArray::access(self.as_raw(), true, f)
    }

    /// Sets every entry to zero (`VecZeroEntries`), for code generic over the vector kind.
    fn zero(&mut self) -> Result<()> {
        chk!(unsafe { sys::VecZeroEntries(self.as_raw()) });
        Ok(())
    }
}

/// An owned PETSc vector (`Vec`).
#[derive(Debug)]
pub struct Vector {
    raw: sys::Vec,
}

/// A vector PETSc lends to a callback for reading, valid for the call only: the lifetime ties it
/// to the callback, so it cannot be kept.
#[derive(Debug)]
pub struct VecRef<'a> {
    raw: sys::Vec,
    _call: PhantomData<&'a ()>,
}

/// A vector PETSc lends to a callback for reading and writing, valid for the call only.
///
/// It cannot be kept beyond the call, not even by swapping it into the state of a (`'static`)
/// operator:
///
/// ```compile_fail
/// use std::cell::RefCell;
/// use petsc::VecMut;
///
/// fn keep(y: &mut VecMut<'_>, state: &RefCell<VecMut<'static>>) {
///     std::mem::swap(y, &mut *state.borrow_mut());
/// }
/// ```
#[derive(Debug)]
pub struct VecMut<'a> {
    raw: sys::Vec,
    _call: PhantomData<&'a mut ()>,
}

impl<'a> VecRef<'a> {
    /// # Safety
    /// `raw` is a valid `Vec` for `'a`.
    pub(crate) unsafe fn lent(raw: sys::Vec) -> VecRef<'a> {
        VecRef {
            raw,
            _call: PhantomData,
        }
    }
}

impl<'a> VecMut<'a> {
    /// # Safety
    /// `raw` is a valid `Vec` for `'a`, which nothing else uses meanwhile.
    pub(crate) unsafe fn lent(raw: sys::Vec) -> VecMut<'a> {
        VecMut {
            raw,
            _call: PhantomData,
        }
    }
}

impl Vector {
    /// Takes ownership of one reference to `raw`.
    ///
    /// # Safety
    /// `raw` is a valid `Vec`, and the caller gives up its reference.
    pub unsafe fn from_raw(raw: sys::Vec) -> Vector {
        Vector { raw }
    }

    /// A sequential vector of length `n` on `PETSC_COMM_SELF`.
    pub fn create_seq(_petsc: &Petsc, n: usize) -> Result<Vector> {
        let n = to_int(n, "vector length")?;
        let mut raw = null_mut();
        chk!(unsafe { sys::VecCreateSeq(Comm::self_().as_raw(), n, &mut raw) });
        Ok(Vector { raw })
    }

    /// A parallel vector (`VECMPI`, also on one process) of `local` entries on this process of
    /// `comm` (`VecCreateMPI`). Collective.
    pub fn create_mpi(comm: &Comm<'_>, local: usize) -> Result<Vector> {
        let n = to_int(local, "vector length")?;
        let mut raw = null_mut();
        chk!(unsafe { sys::VecCreateMPI(comm.as_raw(), n, sys::PETSC_DETERMINE, &mut raw) });
        Ok(Vector { raw })
    }

    /// A global vector of `dm` (`DMCreateGlobalVector`).
    pub fn create_global(dm: &Dm) -> Result<Vector> {
        let mut raw = null_mut();
        chk!(unsafe { sys::DMCreateGlobalVector(dm.as_raw(), &mut raw) });
        Ok(Vector { raw })
    }

    /// Names the vector (`PetscObjectSetName`), for example for the data a viewer writes.
    pub fn set_name(&mut self, name: &str) -> Result<()> {
        let name = c_string(name, "vector name")?;
        // SAFETY: a valid vector and a NUL terminated name, which PETSc copies.
        chk!(unsafe { sys::PetscObjectSetName(self.raw as sys::PetscObject, name.as_ptr()) });
        Ok(())
    }

    /// A local vector of `dm`, with ghost points (`DMCreateLocalVector`).
    pub fn create_local(dm: &Dm) -> Result<Vector> {
        let mut raw = null_mut();
        chk!(unsafe { sys::DMCreateLocalVector(dm.as_raw(), &mut raw) });
        Ok(Vector { raw })
    }
}

impl Drop for Vector {
    fn drop(&mut self) {
        if alive() {
            crate::error::destroyed(unsafe { sys::VecDestroy(&mut self.raw) }, "VecDestroy");
        }
    }
}

/// The operations which read a vector.
macro_rules! read_ops {
    () => {
        pub fn as_raw(&self) -> sys::Vec {
            self.raw
        }

        /// The global length.
        pub fn size(&self) -> Result<usize> {
            let mut n = 0;
            chk!(unsafe { sys::VecGetSize(self.raw, &mut n) });
            Ok(n as usize)
        }

        /// The length of the part on this process.
        pub fn local_size(&self) -> Result<usize> {
            let mut n = 0;
            chk!(unsafe { sys::VecGetLocalSize(self.raw, &mut n) });
            Ok(n as usize)
        }

        /// A new vector of the same layout with the same entries (`VecDuplicate`, `VecCopy`).
        pub fn duplicate(&self) -> Result<Vector> {
            let mut raw = null_mut();
            chk!(unsafe { sys::VecDuplicate(self.raw, &mut raw) });
            // Owned from here: destroyed if the copy fails.
            let copy = Vector { raw };
            chk!(unsafe { sys::VecCopy(self.raw, copy.raw) });
            Ok(copy)
        }

        /// The 2-norm.
        pub fn norm2(&self) -> Result<f64> {
            let mut norm = 0.0;
            chk!(unsafe { sys::VecNorm(self.raw, sys::NORM_2, &mut norm) });
            Ok(norm)
        }

        /// The smallest and the largest entry, `[min, max]` (`VecMin`, `VecMax`). Collective.
        pub fn min_max(&self) -> Result<[f64; 2]> {
            let (mut min, mut max) = (0.0, 0.0);
            chk!(unsafe { sys::VecMin(self.raw, std::ptr::null_mut(), &mut min) });
            chk!(unsafe { sys::VecMax(self.raw, std::ptr::null_mut(), &mut max) });
            Ok([min, max])
        }

        /// Whether the entries of this process equal those of `other` there, bit for bit (`NaN`
        /// equals nothing). Not collective: the result may differ between processes.
        pub fn local_entries_equal(&self, other: &impl AsVec) -> Result<bool> {
            // SAFETY: `other` is a valid vector for this call.
            let other = unsafe { VecRef::lent(other.as_raw()) };
            self.with_array(|a| other.with_array(|b| a == b))?
        }

        /// The dot product with `y`.
        pub fn dot(&self, y: &impl AsVec) -> Result<f64> {
            let mut dot = 0.0;
            chk!(unsafe { sys::VecDot(self.raw, y.as_raw(), &mut dot) });
            Ok(dot)
        }

        /// The name of the vector (`PetscObjectGetName`); PETSc names an unnamed one `Vec_<n>`.
        pub fn name(&self) -> Result<String> {
            let mut name: *const c_char = std::ptr::null();
            // SAFETY: a valid vector; `name` receives a string of the vector.
            chk!(unsafe { sys::PetscObjectGetName(self.raw as sys::PetscObject, &mut name) });
            // SAFETY: null or a NUL terminated string of the vector, valid for this call.
            Ok(unsafe { string_from(name) }.unwrap_or_default())
        }

        /// Views the vector with `viewer` (`VecView`): for a [`Viewer::vtk`], queues it to be
        /// written by [`Viewer::flush`]. Collective.
        pub fn view(&self, viewer: &mut Viewer) -> Result<()> {
            // SAFETY: a valid vector and viewer.
            chk!(unsafe { sys::VecView(self.raw, viewer.as_raw()) });
            Ok(())
        }

        /// Calls `f` with the entries on this process.
        pub fn with_array<R>(&self, f: impl FnOnce(&[f64]) -> R) -> Result<R> {
            let n = self.local_size()?;
            let mut ptr = std::ptr::null();
            chk!(unsafe { sys::VecGetArrayRead(self.raw, &mut ptr) });
            let array = Array {
                vec: self.raw,
                ptr: ptr.cast_mut(),
                write: false,
            };
            // SAFETY: the array holds the `n` local entries until it is restored, after `f`.
            let r = f(unsafe { array.slice(n) });
            array.restore()?;
            Ok(r)
        }
    };
}

/// The operations which write a vector.
macro_rules! write_ops {
    () => {
        /// `self += alpha * x`.
        pub fn axpy(&mut self, alpha: f64, x: &impl AsVec) -> Result<()> {
            chk!(unsafe { sys::VecAXPY(self.raw, alpha, x.as_raw()) });
            Ok(())
        }

        /// Sets each entry to the product of the corresponding entries of `x` and `y`.
        pub fn pointwise_mult(&mut self, x: &impl AsVec, y: &impl AsVec) -> Result<()> {
            chk!(unsafe { sys::VecPointwiseMult(self.raw, x.as_raw(), y.as_raw()) });
            Ok(())
        }

        /// Copies the entries of `x`, a vector of the same layout (`VecCopy`).
        pub fn copy_from(&mut self, x: &impl AsVec) -> Result<()> {
            chk!(unsafe { sys::VecCopy(x.as_raw(), self.raw) });
            Ok(())
        }

        /// Sets every entry to `alpha`.
        pub fn set(&mut self, alpha: f64) -> Result<()> {
            chk!(unsafe { sys::VecSet(self.raw, alpha) });
            Ok(())
        }

        /// Calls `f` with the entries on this process, for reading and writing.
        pub fn with_array_mut<R>(&mut self, f: impl FnOnce(&mut [f64]) -> R) -> Result<R> {
            let n = self.local_size()?;
            let mut ptr = null_mut();
            chk!(unsafe { sys::VecGetArray(self.raw, &mut ptr) });
            let array = Array {
                vec: self.raw,
                ptr,
                write: true,
            };
            // SAFETY: the array holds the `n` local entries for writing until it is restored,
            // after `f`; `&mut self` excludes other uses of the vector meanwhile.
            let r = f(unsafe { array.slice_mut(n) });
            array.restore()?;
            Ok(r)
        }
    };
}

impl Vector {
    read_ops!();
    write_ops!();
}

impl VecRef<'_> {
    read_ops!();
}

impl VecMut<'_> {
    read_ops!();
    write_ops!();
}

macro_rules! as_vec {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl AsVec for $t {
            fn as_raw(&self) -> sys::Vec {
                self.raw
            }
        }
    )*};
}

as_vec!(Vector, VecRef<'_>, VecMut<'_>);
impl AsVecMut for Vector {}
impl AsVecMut for VecMut<'_> {}

/// A matching PETSc native get/restore pair, including unwind and error paths.
struct NativeArray {
    vec: sys::Vec,
    ptr: *mut f64,
    write: bool,
    memory: Option<MemoryType>,
    len: usize,
}

impl NativeArray {
    fn access<R>(
        vec: sys::Vec,
        write: bool,
        f: impl FnOnce(*mut f64, usize, MemoryType) -> R,
    ) -> Result<R> {
        let mut size = 0;
        chk!(unsafe { sys::VecGetLocalSize(vec, &mut size) });
        let mut ptr = null_mut();
        let mut kind = sys::PETSC_MEMTYPE_HOST;
        if write {
            chk!(unsafe { sys::VecGetArrayWriteAndMemType(vec, &mut ptr, &mut kind) });
        } else {
            let mut read = null();
            chk!(unsafe { sys::VecGetArrayReadAndMemType(vec, &mut read, &mut kind) });
            ptr = read.cast_mut();
        }
        let mut array = Self {
            vec,
            ptr,
            write,
            memory: None,
            len: size as usize,
        };
        let memory = match kind {
            sys::PETSC_MEMTYPE_HOST => MemoryType::Host,
            sys::PETSC_MEMTYPE_CUDA => MemoryType::Cuda,
            _ => {
                return Err(Error::new(
                    sys::PETSC_ERR_SUP,
                    format!("unsupported native vector memory type {kind}"),
                ));
            }
        };
        memory.fence(ptr, array.len)?;
        array.memory = Some(memory);
        let result = f(ptr, array.len, memory);
        ManuallyDrop::new(array).restore()?;
        Ok(result)
    }

    fn restore(&mut self) -> Result<()> {
        let sync = self.memory.map_or(Ok(()), |m| m.fence(self.ptr, self.len));
        if self.write {
            chk!(unsafe { sys::VecRestoreArrayWriteAndMemType(self.vec, &mut self.ptr) });
        } else {
            let mut read = self.ptr.cast_const();
            chk!(unsafe { sys::VecRestoreArrayReadAndMemType(self.vec, &mut read) });
        }
        sync
    }
}

impl Drop for NativeArray {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

/// An array taken from a vector: restored by `restore`, or on drop if `f` panics.
struct Array {
    vec: sys::Vec,
    ptr: *mut f64,
    write: bool,
}

impl Array {
    /// # Safety
    /// `n` is the local size of the vector, and the slice is not used after `restore`.
    unsafe fn slice<'a>(&self, n: usize) -> &'a [f64] {
        if n == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, n) }
        }
    }

    /// # Safety
    /// As [`Array::slice`], and the array was taken for writing.
    unsafe fn slice_mut<'a>(&self, n: usize) -> &'a mut [f64] {
        if n == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, n) }
        }
    }

    fn restore_raw(&mut self) -> sys::PetscErrorCode {
        // SAFETY: `ptr` was taken from `vec` with the matching Get call.
        unsafe {
            if self.write {
                sys::VecRestoreArray(self.vec, &mut self.ptr)
            } else {
                let mut ptr = self.ptr.cast_const();
                sys::VecRestoreArrayRead(self.vec, &mut ptr)
            }
        }
    }

    fn restore(self) -> Result<()> {
        let mut array = ManuallyDrop::new(self);
        chk!(array.restore_raw());
        Ok(())
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        // Only reached when unwinding, or after an error which is the one to report.
        self.restore_raw();
    }
}

/// An input of [`VecKernels::pointwise_mult`]: the output itself (PETSc's `VecPointwiseMult`
/// allows `w = w .* y`), or the entries of another vector.
#[derive(Clone, Copy, Debug)]
pub enum Operand<'a> {
    Output,
    Of(&'a [f64]),
}

/// The operations of vectors on their entries on this process, in Rust: what
/// [`Vector::set_operations`] makes a vector's operations. PETSc's functions of vectors keep
/// their checks, their logging and their special cases (`VecAXPY` with `alpha` 0 does nothing,
/// `VecScale` with 0 sets, ...), and call these for the entries of the vectors; on several
/// processes the reductions are summed (their maximum taken) over the processes by
/// `MPI_Allreduce`, as PETSc does. The slices of one call have the same length. An output is
/// none of the inputs of its call but where [`Operand::Output`] says so; inputs may be one vector
/// (`dot(x, x)`).
pub trait VecKernels: 'static {
    /// `sum_i x_i y_i`.
    fn dot(&self, x: &[f64], y: &[f64]) -> f64;
    /// `out_j = sum_i x_i y_j,i` for each vector `y_j` of `y`.
    fn mdot(&self, x: &[f64], y: &[&[f64]], out: &mut [f64]);
    /// `sum_i |x_i|`.
    fn sum_abs(&self, x: &[f64]) -> f64;
    /// `max_i |x_i|`, 0 for no entries; the first NaN if there is one (as `VecNorm_Seq`).
    fn max_abs(&self, x: &[f64]) -> f64;
    /// `y_i = y_i + alpha x_i`.
    fn axpy(&self, y: &mut [f64], alpha: f64, x: &[f64]);
    /// `y_i = x_i + beta y_i`.
    fn aypx(&self, y: &mut [f64], beta: f64, x: &[f64]);
    /// `w_i = y_i + alpha x_i`.
    fn waxpy(&self, w: &mut [f64], alpha: f64, x: &[f64], y: &[f64]);
    /// `y_i = y_i + sum_j alpha_j x_j,i`.
    fn maxpy(&self, y: &mut [f64], alpha: &[f64], x: &[&[f64]]);
    /// `w_i = x_i y_i`.
    fn pointwise_mult(&self, w: &mut [f64], x: Operand<'_>, y: Operand<'_>);
    /// `x_i = alpha x_i`.
    fn scale(&self, x: &mut [f64], alpha: f64);
    /// `x_i = alpha`.
    fn set(&self, x: &mut [f64], alpha: f64);
    /// `y_i = x_i`.
    fn copy(&self, x: &[f64], y: &mut [f64]);
}

/// The name of the operations ([`VecKernels`]) composed with a vector of
/// [`Vector::set_operations`].
const KERNELS: &CStr = c"voxstrata_vec_kernels";

/// The calls of the operations of [`Vector::set_operations`] in this process, for the tests (see
/// [`threaded_vec_ops`]); with the feature `test-counters` only.
#[cfg(feature = "test-counters")]
static VEC_OPS: AtomicUsize = AtomicUsize::new(0);

/// The calls of the operations of [`Vector::set_operations`] in this process so far: for the
/// tests, which check that PETSc calls them, also on the vectors it makes. With the feature
/// `test-counters` only.
#[cfg(feature = "test-counters")]
pub fn threaded_vec_ops() -> usize {
    VEC_OPS.load(Ordering::Relaxed)
}

/// The operations of a vector which [`Vector::set_operations`] replaces.
type Kernels = Box<dyn VecKernels>;

impl Vector {
    /// Makes the operations dot, mdot, norm (and their local parts, of `VecDotBegin`,
    /// `VecMDotBegin` and `VecNormBegin`), axpy, aypx, waxpy, maxpy, pointwise mult, scale, set
    /// and copy of this vector those of `kernels` (`VecSetOperation`), for this vector and for the
    /// vectors PETSc duplicates from it (`VecDuplicate` copies the operations and the objects
    /// composed with the vector, the kernels among them): the vectors of the solvers which
    /// duplicate a vector they are given. PETSc calls an operation of the vector it dispatches
    /// on, the first of `VecDot`, `VecMDot`, `VecNorm` and `VecCopy` (the source), the output of
    /// the others. The kernels are called on PETSc's owner, which takes the arrays of the vectors
    /// and gives them back around them.
    ///
    /// Errors: the vector is not of the standard types `VECSEQ` or `VECMPI` (`PETSC_ERR_SUP`).
    /// CUDA, HIP and Kokkos vectors retain PETSc's native operations.
    pub fn set_operations(&mut self, kernels: impl VecKernels) -> Result<()> {
        let mut name = null();
        chk!(unsafe { sys::VecGetType(self.raw, &mut name) });
        // SAFETY: PETSc's type name stays valid while the vector lives.
        let name = unsafe { string_from(name) }.unwrap_or_default();
        if matches!(
            name.as_str(),
            "seqcuda" | "mpicuda" | "seqhip" | "mpihip" | "seqkokkos" | "mpikokkos"
        ) {
            // Keep device operations and the type of duplicated vectors intact.
            return Ok(());
        }
        // SAFETY: a valid vector.
        unsafe {
            let global = standard(self.raw)?;
            compose_kernels(self.raw.cast(), kernels)?;
            set_slots(self.raw, global)
        }
    }
}

/// Whether the vector `v` is `VECMPI` (else `VECSEQ`); errors for any other type.
///
/// # Safety
/// `v` is a valid vector.
unsafe fn standard(v: sys::Vec) -> Result<bool> {
    let mut name = null();
    chk!(unsafe { sys::VecGetType(v, &mut name) });
    // SAFETY: PETSc's name of the type, valid while the vector is.
    let name = unsafe { string_from(name) }.unwrap_or_default();
    let is = |t: &[u8]| t.strip_suffix(b"\0") == Some(name.as_bytes());
    if is(sys::VECSEQ) {
        Ok(false)
    } else if is(sys::VECMPI) {
        Ok(true)
    } else {
        Err(Error::new(
            sys::PETSC_ERR_SUP,
            format!("Rust's operations of a vector of the type {name:?}: of seq or mpi only"),
        ))
    }
}

/// Composes `kernels` with the object `object` under [`KERNELS`], in a container which PETSc
/// frees with `drop_kernels` when the last object which has it is destroyed (it replaces one
/// composed before).
///
/// # Safety
/// `object` is a valid PETSc object.
pub(crate) unsafe fn compose_kernels(
    object: sys::PetscObject,
    kernels: impl VecKernels,
) -> Result<()> {
    let context: *mut Kernels = Box::into_raw(Box::new(Box::new(kernels)));
    // SAFETY: a valid object; PETSc owns the context from here.
    let composed = check(
        unsafe {
            sys::PetscObjectContainerCompose(
                object,
                KERNELS.as_ptr(),
                context.cast(),
                Some(drop_kernels),
            )
        },
        "PetscObjectContainerCompose",
    );
    if let Err(e) = composed {
        drop(unsafe { Box::from_raw(context) });
        return Err(e);
    }
    Ok(())
}

/// Gives the standard vector `v` the kernels composed with `object` ([`compose_kernels`]) and
/// makes them its operations, as [`Vector::set_operations`]: the container is shared, not
/// copied.
///
/// # Safety
/// `v` and `object` are valid, and `object` has kernels composed.
pub(crate) unsafe fn share_kernels(v: sys::Vec, object: sys::PetscObject) -> Result<()> {
    unsafe {
        let global = standard(v)?;
        let mut container: sys::PetscObject = null_mut();
        chk!(sys::PetscObjectQuery(
            object,
            KERNELS.as_ptr(),
            &mut container
        ));
        if container.is_null() {
            return Err(Error::new(
                sys::PETSC_ERR_PLIB,
                "the operations of vectors of an object without its kernels",
            ));
        }
        // The container is referenced by the vector from here.
        chk!(sys::PetscObjectCompose(
            v.cast(),
            KERNELS.as_ptr(),
            container
        ));
        set_slots(v, global)
    }
}

/// Sets the operations of [`Vector::set_operations`] on `v` (of `VECMPI` where `global`).
///
/// # Safety
/// `v` is a valid standard vector with kernels composed.
unsafe fn set_slots(v: sys::Vec, global: bool) -> Result<()> {
    let reductions: [(sys::petsc_sys_vecop, *const ()); 6] = if global {
        [
            (sys::PETSC_SYS_VECOP_DOT, vec_dot::<true> as *const ()),
            (sys::PETSC_SYS_VECOP_MDOT, vec_mdot::<true> as *const ()),
            (sys::PETSC_SYS_VECOP_NORM, vec_norm::<true> as *const ()),
            (
                sys::PETSC_SYS_VECOP_DOT_LOCAL,
                vec_dot::<false> as *const (),
            ),
            (
                sys::PETSC_SYS_VECOP_MDOT_LOCAL,
                vec_mdot::<false> as *const (),
            ),
            (
                sys::PETSC_SYS_VECOP_NORM_LOCAL,
                vec_norm::<false> as *const (),
            ),
        ]
    } else {
        // One process: the local parts are the whole.
        [
            (sys::PETSC_SYS_VECOP_DOT, vec_dot::<false> as *const ()),
            (sys::PETSC_SYS_VECOP_MDOT, vec_mdot::<false> as *const ()),
            (sys::PETSC_SYS_VECOP_NORM, vec_norm::<false> as *const ()),
            (
                sys::PETSC_SYS_VECOP_DOT_LOCAL,
                vec_dot::<false> as *const (),
            ),
            (
                sys::PETSC_SYS_VECOP_MDOT_LOCAL,
                vec_mdot::<false> as *const (),
            ),
            (
                sys::PETSC_SYS_VECOP_NORM_LOCAL,
                vec_norm::<false> as *const (),
            ),
        ]
    };
    let element_wise: [(sys::petsc_sys_vecop, *const ()); 8] = [
        (sys::PETSC_SYS_VECOP_AXPY, vec_axpy as *const ()),
        (sys::PETSC_SYS_VECOP_AYPX, vec_aypx as *const ()),
        (sys::PETSC_SYS_VECOP_WAXPY, vec_waxpy as *const ()),
        (sys::PETSC_SYS_VECOP_MAXPY, vec_maxpy as *const ()),
        (
            sys::PETSC_SYS_VECOP_POINTWISEMULT,
            vec_pointwise_mult as *const (),
        ),
        (sys::PETSC_SYS_VECOP_SCALE, vec_scale as *const ()),
        (sys::PETSC_SYS_VECOP_SET, vec_set as *const ()),
        (sys::PETSC_SYS_VECOP_COPY, vec_copy as *const ()),
    ];
    for (op, f) in reductions.into_iter().chain(element_wise) {
        // SAFETY: each function has the signature of the operation, which PETSc casts it back
        // to.
        chk!(unsafe { sys::VecSetOperation(v, sys::petsc_sys_vec_operation(op), erase(f)) });
    }
    Ok(())
}

/// The kernels of [`Vector::set_operations`] composed with `v`, counted as a call.
///
/// The query by name walks the short list of objects composed with `v`: 5.2e6 instructions of
/// the 43.5e9 of the lobule (`f_metabolism` 1, 240 s, callgrind), 0.01 %, so it is not cached.
///
/// # Safety
/// `v` is a valid vector; the kernels are used only while it is.
unsafe fn kernels<'a>(v: sys::Vec) -> Result<&'a dyn VecKernels> {
    let mut context: *mut c_void = null_mut();
    chk!(unsafe {
        sys::PetscObjectContainerQuery(v.cast(), KERNELS.as_ptr(), (&raw mut context).cast())
    });
    if context.is_null() {
        return Err(Error::new(
            sys::PETSC_ERR_PLIB,
            "an operation of Vector::set_operations on a vector without its kernels",
        ));
    }
    #[cfg(feature = "test-counters")]
    VEC_OPS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: the context `set_operations` composed with the vector, which keeps it while it
    // lives.
    Ok(unsafe { &**context.cast::<Kernels>() })
}

/// Adds `flops` to PETSc's count of the flops of this process, as its own operations do.
fn log_flops(flops: f64) {
    // SAFETY: the count of the flops of this process, which its owner (this thread) adds to.
    unsafe { sys::petsc_TotalFlops += flops.max(0.0) };
}

/// The sums (`max` false) or the maxima of `values` over the processes of the vector `v`, in
/// place (`MPI_Allreduce`, as PETSc's reductions of `VECMPI`).
///
/// # Safety
/// `v` is a valid vector.
unsafe fn all_reduce(v: sys::Vec, values: &mut [f64], max: bool) -> Result<()> {
    let comm = Comm::new(unsafe { sys::PetscObjectComm(v.cast()) });
    let op = unsafe {
        if max {
            sys::petsc_sys_mpi_max()
        } else {
            sys::petsc_sys_mpi_sum()
        }
    };
    let count = to_int(values.len(), "values of a reduction")?;
    // SAFETY: `count` values of MPIU_REAL in and out (`MPI_IN_PLACE`) on a valid communicator.
    let ierr = unsafe {
        sys::petsc_sys_mpi_allreduce_in_place(
            values.as_mut_ptr().cast(),
            count,
            sys::petsc_sys_mpiu_real(),
            op,
            comm.as_raw(),
        )
    };
    if ierr != 0 {
        return Err(Error::new(
            sys::PETSC_ERR_MPI,
            format!("MPI_Allreduce failed with MPI error {ierr}"),
        ));
    }
    Ok(())
}

/// Calls `f` with the entries on this process of each of the vectors `vecs`, for reading.
///
/// # Safety
/// The vectors are valid, and none is written meanwhile.
unsafe fn with_arrays<R>(vecs: &[sys::Vec], f: impl FnOnce(&[&[f64]]) -> R) -> Result<R> {
    let mut arrays = Vec::with_capacity(vecs.len());
    let mut slices = Vec::with_capacity(vecs.len());
    for &v in vecs {
        let mut n = 0;
        chk!(unsafe { sys::VecGetLocalSize(v, &mut n) });
        let mut ptr = null();
        chk!(unsafe { sys::VecGetArrayRead(v, &mut ptr) });
        let array = Array {
            vec: v,
            ptr: ptr.cast_mut(),
            write: false,
        };
        // SAFETY: the array holds the `n` local entries until it is restored, after `f`; an
        // error before restores the arrays taken (`Array`'s drop).
        slices.push(unsafe { array.slice(n as usize) });
        arrays.push(array);
    }
    let r = f(&slices);
    drop(slices);
    for array in arrays {
        array.restore()?;
    }
    Ok(r)
}

/// The vectors `v[..n]` PETSc passes to an operation (none for `n` 0).
///
/// # Safety
/// `v` points to `n` vectors, or `n` is 0.
unsafe fn vectors<'a>(v: *const sys::Vec, n: sys::PetscInt) -> &'a [sys::Vec] {
    if n <= 0 || v.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(v, n as usize) }
    }
}

/// The local size of the vector `v`, as a number of flops.
fn flops_of(v: &VecRef<'_>) -> Result<f64> {
    Ok(v.local_size()? as f64)
}

unsafe extern "C" fn vec_dot<const GLOBAL: bool>(
    x: sys::Vec,
    y: sys::Vec,
    z: *mut f64,
) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecDot)", || unsafe {
        let kernels = kernels(x)?;
        let mut dot = [with_arrays(&[x, y], |a| kernels.dot(a[0], a[1]))?];
        log_flops(2.0 * flops_of(&VecRef::lent(x))? - 1.0);
        if GLOBAL {
            all_reduce(x, &mut dot, false)?;
        }
        *z = dot[0];
        Ok(())
    })
}

unsafe extern "C" fn vec_mdot<const GLOBAL: bool>(
    x: sys::Vec,
    nv: sys::PetscInt,
    y: *const sys::Vec,
    z: *mut f64,
) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecMDot)", || unsafe {
        let kernels = kernels(x)?;
        let y = vectors(y, nv);
        if y.is_empty() {
            return Ok(());
        }
        let z = std::slice::from_raw_parts_mut(z, y.len());
        let all: Vec<sys::Vec> = std::iter::once(x).chain(y.iter().copied()).collect();
        with_arrays(&all, |a| kernels.mdot(a[0], &a[1..], z))?;
        log_flops(y.len() as f64 * (2.0 * flops_of(&VecRef::lent(x))? - 1.0));
        if GLOBAL {
            all_reduce(x, z, false)?;
        }
        Ok(())
    })
}

unsafe extern "C" fn vec_norm<const GLOBAL: bool>(
    x: sys::Vec,
    kind: sys::NormType,
    z: *mut f64,
) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecNorm)", || unsafe {
        let kernels = kernels(x)?;
        let n = flops_of(&VecRef::lent(x))?;
        let flops = |f: f64| log_flops(if n > 0.0 { f } else { 0.0 });
        match kind {
            sys::NORM_2 | sys::NORM_FROBENIUS => {
                let mut squares = [with_arrays(&[x], |a| kernels.dot(a[0], a[0]))?];
                flops(2.0 * n - 1.0);
                if GLOBAL {
                    all_reduce(x, &mut squares, false)?;
                }
                *z = squares[0].sqrt();
            }
            sys::NORM_1 => {
                let mut sum = [with_arrays(&[x], |a| kernels.sum_abs(a[0]))?];
                flops(n - 1.0);
                if GLOBAL {
                    all_reduce(x, &mut sum, false)?;
                }
                *z = sum[0];
            }
            sys::NORM_INFINITY => {
                let mut max = [with_arrays(&[x], |a| kernels.max_abs(a[0]))?];
                if GLOBAL {
                    all_reduce(x, &mut max, true)?;
                }
                *z = max[0];
            }
            sys::NORM_1_AND_2 => {
                let mut sums =
                    with_arrays(&[x], |a| [kernels.sum_abs(a[0]), kernels.dot(a[0], a[0])])?;
                flops(n - 1.0);
                flops(2.0 * n - 1.0);
                if GLOBAL {
                    all_reduce(x, &mut sums, false)?;
                }
                *z = sums[0];
                *z.add(1) = sums[1].sqrt();
            }
            other => {
                return Err(Error::new(
                    sys::PETSC_ERR_ARG_OUTOFRANGE,
                    format!("a norm of the unknown type {other}"),
                ));
            }
        }
        Ok(())
    })
}

/// Calls `f` with the entries of `out` for writing and those of each of `inputs` for reading.
///
/// # Safety
/// The vectors are valid, and `out` is none of `inputs`.
unsafe fn with_output<R>(
    out: sys::Vec,
    inputs: &[sys::Vec],
    f: impl FnOnce(&mut [f64], &[&[f64]]) -> R,
) -> Result<R> {
    unsafe {
        let mut out = VecMut::lent(out);
        with_arrays(inputs, |inputs| out.with_array_mut(|out| f(out, inputs)))?
    }
}

unsafe extern "C" fn vec_axpy(y: sys::Vec, alpha: f64, x: sys::Vec) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecAXPY)", || unsafe {
        let kernels = kernels(y)?;
        // As VecAXPY_Seq: nothing for alpha 0.
        if alpha != 0.0 {
            with_output(y, &[x], |y, x| kernels.axpy(y, alpha, x[0]))?;
            log_flops(2.0 * flops_of(&VecRef::lent(y))?);
        }
        Ok(())
    })
}

unsafe extern "C" fn vec_aypx(y: sys::Vec, beta: f64, x: sys::Vec) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecAYPX)", || unsafe {
        let kernels = kernels(y)?;
        let n = flops_of(&VecRef::lent(y))?;
        // As VecAYPX_Seq: a copy for beta 0, `y + x` for 1. PETSc never calls this with beta 0
        // (`VecAYPXAsync_Private` makes it a `VecCopy` first, rvector.c:682-683); the branch keeps
        // the kernel whole for a caller of the slot which does not.
        if beta == 0.0 {
            with_output(y, &[x], |y, x| kernels.copy(x[0], y))?;
        } else if beta == 1.0 {
            with_output(y, &[x], |y, x| kernels.axpy(y, 1.0, x[0]))?;
            log_flops(2.0 * n);
        } else {
            with_output(y, &[x], |y, x| kernels.aypx(y, beta, x[0]))?;
            log_flops(if beta == -1.0 { n } else { 2.0 * n });
        }
        Ok(())
    })
}

unsafe extern "C" fn vec_waxpy(
    w: sys::Vec,
    alpha: f64,
    x: sys::Vec,
    y: sys::Vec,
) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecWAXPY)", || unsafe {
        let kernels = kernels(w)?;
        let n = flops_of(&VecRef::lent(w))?;
        // As VecWAXPY_Seq: a copy of y for alpha 0.
        if alpha == 0.0 {
            with_output(w, &[y], |w, y| kernels.copy(y[0], w))?;
        } else {
            with_output(w, &[x, y], |w, a| kernels.waxpy(w, alpha, a[0], a[1]))?;
            log_flops(if alpha == 1.0 || alpha == -1.0 {
                n
            } else {
                2.0 * n
            });
        }
        Ok(())
    })
}

unsafe extern "C" fn vec_maxpy(
    y: sys::Vec,
    nv: sys::PetscInt,
    alpha: *const f64,
    x: *mut sys::Vec,
) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecMAXPY)", || unsafe {
        let kernels = kernels(y)?;
        let x = vectors(x, nv);
        if x.is_empty() {
            return Ok(());
        }
        let alpha = std::slice::from_raw_parts(alpha, x.len());
        with_output(y, x, |y, x| kernels.maxpy(y, alpha, x))?;
        log_flops(x.len() as f64 * 2.0 * flops_of(&VecRef::lent(y))?);
        Ok(())
    })
}

unsafe extern "C" fn vec_pointwise_mult(
    w: sys::Vec,
    x: sys::Vec,
    y: sys::Vec,
) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecPointwiseMult)", || unsafe {
        let kernels = kernels(w)?;
        // The output may be either input or both; the other inputs are read.
        let (x_is_w, y_is_w) = (x == w, y == w);
        let inputs: Vec<sys::Vec> = [x, y].into_iter().filter(|&v| v != w).collect();
        with_output(w, &inputs, |w, inputs| {
            let mut inputs = inputs.iter().copied();
            let mut operand = |is_w: bool| {
                if is_w {
                    Operand::Output
                } else {
                    Operand::Of(
                        inputs
                            .next()
                            .expect("an input for each vector other than w"),
                    )
                }
            };
            let (x, y) = (operand(x_is_w), operand(y_is_w));
            kernels.pointwise_mult(w, x, y);
        })?;
        log_flops(flops_of(&VecRef::lent(w))?);
        Ok(())
    })
}

unsafe extern "C" fn vec_scale(x: sys::Vec, alpha: f64) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecScale)", || unsafe {
        let kernels = kernels(x)?;
        // As VecScale_Seq: zeros for alpha 0, nothing for 1.
        if alpha == 0.0 {
            with_output(x, &[], |x, _| kernels.set(x, 0.0))?;
        } else if alpha != 1.0 {
            with_output(x, &[], |x, _| kernels.scale(x, alpha))?;
            log_flops(flops_of(&VecRef::lent(x))?);
        }
        Ok(())
    })
}

unsafe extern "C" fn vec_set(x: sys::Vec, alpha: f64) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecSet)", || unsafe {
        let kernels = kernels(x)?;
        with_output(x, &[], |x, _| kernels.set(x, alpha))?;
        Ok(())
    })
}

unsafe extern "C" fn vec_copy(x: sys::Vec, y: sys::Vec) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (VecCopy)", || unsafe {
        let kernels = kernels(x)?;
        if x != y {
            with_output(y, &[x], |y, x| kernels.copy(x[0], y))?;
        }
        Ok(())
    })
}

/// Drops the kernels of [`Vector::set_operations`] when PETSc destroys the last vector they are
/// composed with (`PetscCtxDestroyFn`: `ctx` is the address of the pointer).
unsafe extern "C" fn drop_kernels(ctx: *mut c_void) -> sys::PetscErrorCode {
    callback(c"Vector::set_operations (drop)", || {
        let ctx = unsafe { &mut *ctx.cast::<*mut Kernels>() };
        if !ctx.is_null() {
            drop(unsafe { Box::from_raw(*ctx) });
            *ctx = null_mut();
        }
        Ok(())
    })
}
