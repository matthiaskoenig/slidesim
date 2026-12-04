//! PETSc is called from one thread, its owner: the thread which initialized it. In debug builds
//! a call of a wrapper from another thread panics (`petsc::owner_thread_check`). Rust code may
//! run on the threads of a pool between two calls of the owner: the multiply of
//! `Matrix::set_mult` and the operations of vectors of `Vector::set_operations`. nextest runs
//! each test in its own process, so every test initializes PETSc once.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parallel::Parallel;
use petsc::{
    Ksp, Matrix, Operand, Petsc, ShellOperator, VecKernels, VecMut, VecRef, Vector, sys,
    threaded_mults, threaded_vec_ops,
};

/// A vector handed to another thread, which safe code cannot do (`Vector` is not `Send`): as a
/// raw pointer which a caller declares sendable, the way a mistake in unsafe code would.
#[cfg(debug_assertions)]
struct Sendable(*const Vector);

// SAFETY: not safe; the test shows that the wrappers refuse the call on the other thread.
#[cfg(debug_assertions)]
unsafe impl Send for Sendable {}

#[cfg(debug_assertions)]
#[test]
fn petsc_call_off_owner_thread_panics() {
    let petsc = Petsc::init(&[]).unwrap();
    let mut v = Vector::create_seq(&petsc, 3).unwrap();
    v.set(2.0).unwrap();
    let sendable = Sendable(&v);
    // The panic of the other thread, without its message on stderr.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let panic = std::thread::scope(|s| {
        s.spawn(move || {
            let sendable = sendable;
            // SAFETY: `v` outlives the scope; the call is refused before PETSc is entered.
            unsafe { (*sendable.0).norm2() }
        })
        .join()
    })
    .unwrap_err();
    std::panic::set_hook(hook);
    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap();
    assert!(message.contains("owner"), "{message}");
    // On the owner the wrappers work as before.
    assert_eq!(v.norm2().unwrap(), 12.0_f64.sqrt());
}

/// A random number in `[0, 1)` from the state `x` (xorshift), the same on every platform.
fn random(x: &mut u64) -> f64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    (*x >> 11) as f64 / (1u64 << 53) as f64
}

/// The bits of the entries of `v`.
fn bits(v: &Vector) -> Vec<u64> {
    v.with_array(|v| v.iter().map(|v| v.to_bits()).collect())
        .unwrap()
}

/// A vector of `n` random entries.
fn random_vector(petsc: &Petsc, n: usize, x: &mut u64) -> Vector {
    let mut v = Vector::create_seq(petsc, n).unwrap();
    v.with_array_mut(|v| v.iter_mut().for_each(|v| *v = random(x) - 0.5))
        .unwrap();
    v
}

/// `y = A x`, `z = y + A x` and `y = y + A x` (in place) of `a`, as the bits of the results.
fn products(a: &Matrix, x: &Vector, y: &Vector) -> [Vec<u64>; 3] {
    let mut product = y.duplicate().unwrap();
    a.mult(x, &mut product).unwrap();
    let mut sum = y.duplicate().unwrap();
    a.mult_add(x, y, &mut sum).unwrap();
    let mut in_place = y.duplicate().unwrap();
    in_place.copy_from(y).unwrap();
    // SAFETY: valid matrix and vectors; MatMultAdd allows y = z.
    let ierr =
        unsafe { sys::MatMultAdd(a.as_raw(), x.as_raw(), in_place.as_raw(), in_place.as_raw()) };
    assert_eq!(ierr, 0);
    [bits(&product), bits(&sum), bits(&in_place)]
}

struct Identity;

impl ShellOperator for Identity {
    fn mult(&self, x: &VecRef<'_>, y: &mut VecMut<'_>) -> petsc::Result<()> {
        y.copy_from(x)
    }

    fn diagonal(&self, d: &mut VecMut<'_>) -> petsc::Result<()> {
        d.set(1.0)
    }
}

/// The multiply of `Matrix::set_mult` on 1 and 3 threads against PETSc's own (`MatMult`,
/// `MatMultAdd`, also in place) of a matrix of 5,000 rows (5 blocks), some of them empty, with
/// repeated COO entries: equal bit for bit, PETSc's multiply calls it, and on 3 threads the
/// threads of the pool run some of its blocks. A duplicate has PETSc's multiply again, and a
/// matrix other than AIJ has none.
#[test]
fn threaded_mult_equals_petsc_across_threads() {
    let Some(runs) = test_support::on_threads(
        1,
        &[1, 3],
        "threaded_mult_equals_petsc_across_threads",
        || {
            let petsc = Petsc::init(&[]).unwrap();
            let parallel = Parallel::new(test_support::threads()).unwrap();
            let n = 5000;
            let mut state = 0x9e37_79b9_7f4a_7c15;
            let (mut rows, mut cols) = (Vec::new(), Vec::new());
            for r in 0..n {
                // Rows of 0 to 8 entries, and one repeated entry in every fifth.
                for k in 0..r % 9 {
                    rows.push(r as i64);
                    cols.push(((r * 7 + k * 13) % n) as i64);
                }
                if r % 5 == 1 {
                    rows.push(r as i64);
                    cols.push(r as i64);
                }
            }
            let values: Vec<f64> = rows.iter().map(|_| random(&mut state) - 0.5).collect();
            let mut a = Matrix::aij_coo(&petsc.comm(), n, n, &rows, &cols).unwrap();
            a.set_values_coo(&values).unwrap();
            let x = random_vector(&petsc, n, &mut state);
            let y = random_vector(&petsc, n, &mut state);
            let before = threaded_mults();
            let petsc_products = products(&a, &x, &y);
            assert_eq!(threaded_mults(), before, "PETSc's own multiply");
            a.set_mult(&parallel).unwrap();
            // The values again: the operations stay.
            a.set_values_coo(&values).unwrap();
            let threaded = products(&a, &x, &y);
            let after = threaded_mults();
            assert_eq!(after.calls, before.calls + 3, "the multiply of set_mult");
            if parallel.threads() > 1 {
                // The owner is a thread of the pool and takes blocks too: it may run all 5 of a
                // product before another thread wakes (on a busy machine), so products are
                // repeated until another thread took part.
                let took_part = (0..1000).any(|_| {
                    let before = threaded_mults().blocks_off_owner;
                    products(&a, &x, &y);
                    threaded_mults().blocks_off_owner > before
                });
                assert!(took_part, "{:?}", threaded_mults());
            }
            let after = threaded_mults();
            for (k, (threaded, petsc)) in threaded.iter().zip(&petsc_products).enumerate() {
                assert!(threaded == petsc, "product {k}: the threads against PETSc");
            }
            let mut copy = a.duplicate().unwrap();
            copy.set_values_coo(&values).unwrap();
            assert_eq!(products(&copy, &x, &y), petsc_products);
            assert_eq!(threaded_mults(), after, "a duplicate multiplies as PETSc");
            let mut shell = Matrix::shell(&petsc.comm(), n, n, Box::new(Identity)).unwrap();
            let e = shell.set_mult(&parallel).unwrap_err();
            assert_eq!(e.code, sys::PETSC_ERR_SUP, "{e}");
            assert!(e.message.contains("of AIJ only"), "{e}");
            Some(
                threaded
                    .concat()
                    .iter()
                    .flat_map(|b| b.to_le_bytes())
                    .collect(),
            )
        },
    ) else {
        return;
    };
    assert!(runs[1] == runs[0], "3 threads against 1");
}

/// The operations of vectors as one loop over the entries each: for the tests of the glue of
/// `Vector::set_operations`. Sets `dropped` when dropped.
struct Loops {
    dropped: Arc<AtomicBool>,
}

impl Drop for Loops {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Relaxed);
    }
}

impl VecKernels for Loops {
    fn dot(&self, x: &[f64], y: &[f64]) -> f64 {
        x.iter().zip(y).fold(0.0, |s, (x, y)| s + x * y)
    }
    fn mdot(&self, x: &[f64], y: &[&[f64]], out: &mut [f64]) {
        for (out, y) in out.iter_mut().zip(y) {
            *out = self.dot(x, y);
        }
    }
    fn sum_abs(&self, x: &[f64]) -> f64 {
        x.iter().fold(0.0, |s, x| s + x.abs())
    }
    fn max_abs(&self, x: &[f64]) -> f64 {
        x.iter().fold(0.0, |m, x| m.max(x.abs()))
    }
    fn axpy(&self, y: &mut [f64], alpha: f64, x: &[f64]) {
        y.iter_mut().zip(x).for_each(|(y, x)| *y += alpha * x);
    }
    fn aypx(&self, y: &mut [f64], beta: f64, x: &[f64]) {
        y.iter_mut().zip(x).for_each(|(y, x)| *y = x + beta * *y);
    }
    fn waxpy(&self, w: &mut [f64], alpha: f64, x: &[f64], y: &[f64]) {
        for ((w, x), y) in w.iter_mut().zip(x).zip(y) {
            *w = y + alpha * x;
        }
    }
    fn maxpy(&self, y: &mut [f64], alpha: &[f64], x: &[&[f64]]) {
        for (a, x) in alpha.iter().zip(x) {
            self.axpy(y, *a, x);
        }
    }
    fn pointwise_mult(&self, w: &mut [f64], x: Operand<'_>, y: Operand<'_>) {
        for i in 0..w.len() {
            let entry = |v: Operand<'_>| match v {
                Operand::Output => w[i],
                Operand::Of(v) => v[i],
            };
            w[i] = entry(x) * entry(y);
        }
    }
    fn scale(&self, x: &mut [f64], alpha: f64) {
        x.iter_mut().for_each(|x| *x *= alpha);
    }
    fn set(&self, x: &mut [f64], alpha: f64) {
        x.fill(alpha);
    }
    fn copy(&self, x: &[f64], y: &mut [f64]) {
        y.copy_from_slice(x);
    }
}

/// The operations of a vector replaced by petsc-sys's index of their slot in PETSc's table: it
/// agrees with the slot PETSc names (`VECOP_SET`).
#[test]
fn vec_operation_slots_match_petsc() {
    let set = unsafe { sys::petsc_sys_vec_operation(sys::PETSC_SYS_VECOP_SET) };
    assert_eq!(set, sys::VECOP_SET);
}

/// A duplicate of a vector with the operations of `Vector::set_operations` (`VecDuplicate`, and
/// `VecDuplicateVecs`, as the solvers make their vectors) calls them (counted); the kernels are
/// dropped with the last vector; a vector of another type is refused.
#[test]
fn vec_duplicate_keeps_ops() {
    let petsc = Petsc::init(&[]).unwrap();
    let mut state = 0x2545_f491_4f6c_dd1d;
    let dropped = Arc::new(AtomicBool::new(false));
    let mut v = random_vector(&petsc, 100, &mut state);
    let norm = v.norm2().unwrap();
    v.set_operations(Loops {
        dropped: Arc::clone(&dropped),
    })
    .unwrap();
    let before = threaded_vec_ops();
    // VecDuplicate, and VecCopy of `v` into it: one call.
    let mut copy = v.duplicate().unwrap();
    assert_eq!(threaded_vec_ops() - before, 1);
    // A dot product with the copy, axpy into it, and its norm (changed, so none is cached): the
    // copy's operations.
    let before = threaded_vec_ops();
    let dot = copy.dot(&v).unwrap();
    assert!((dot - norm * norm).abs() <= 1e-14 * dot);
    copy.axpy(-1.0, &v).unwrap();
    assert_eq!(copy.norm2().unwrap(), 0.0);
    assert_eq!(threaded_vec_ops() - before, 3);
    let fresh = copy.duplicate().unwrap();
    // VecDuplicateVecs (PETSc's GEMV variant allocates them together).
    let mut vecs = std::ptr::null_mut();
    assert_eq!(
        unsafe { sys::VecDuplicateVecs(v.as_raw(), 3, &mut vecs) },
        0
    );
    let before = threaded_vec_ops();
    for k in 0..3 {
        assert_eq!(unsafe { sys::VecSet(*vecs.add(k), 1.5) }, 0);
    }
    assert_eq!(threaded_vec_ops() - before, 3);
    assert_eq!(unsafe { sys::VecDestroyVecs(3, &mut vecs) }, 0);
    drop((v, copy));
    assert!(
        !dropped.load(Ordering::Relaxed),
        "the kernels of the duplicate"
    );
    drop(fresh);
    assert!(
        dropped.load(Ordering::Relaxed),
        "the kernels dropped with the last vector"
    );
    // A nest of vectors (`VECNEST`) is refused.
    let part = Vector::create_seq(&petsc, 3).unwrap();
    let mut nest = std::ptr::null_mut();
    let comm = petsc.comm_self();
    let parts = [part.as_raw()];
    assert_eq!(
        unsafe {
            sys::VecCreateNest(
                comm.as_raw(),
                1,
                std::ptr::null_mut(),
                parts.as_ptr().cast_mut(),
                &mut nest,
            )
        },
        0
    );
    let mut shell = unsafe { Vector::from_raw(nest) };
    let e = shell
        .set_operations(Loops {
            dropped: Arc::new(AtomicBool::new(false)),
        })
        .unwrap_err();
    assert_eq!(e.code, sys::PETSC_ERR_SUP, "{e}");
}

/// The operations of `Vector::set_operations` on the right-hand side and the solution of a
/// `KSPSolve` (GMRES with Jacobi) are called (counted) also for the vectors the solver makes
/// (by duplicating the solution), and the solution matches PETSc's own operations to rounding.
#[test]
fn vec_ops_tick_in_ksp_solve() {
    let petsc = Petsc::init(&[]).unwrap();
    let n = 2000;
    let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..n as i64 {
        for (c, value) in [(r - 1, -1.0), (r, 2.5), (r + 1, -1.2)] {
            if (0..n as i64).contains(&c) {
                rows.push(r);
                cols.push(c);
                values.push(value);
            }
        }
    }
    let mut a = Matrix::aij_coo(&petsc.comm(), n, n, &rows, &cols).unwrap();
    a.set_values_coo(&values).unwrap();
    let solve = |installed: bool| -> (Vec<f64>, usize) {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        let mut b = random_vector(&petsc, n, &mut state);
        let mut x = Vector::create_seq(&petsc, n).unwrap();
        if installed {
            for v in [&mut b, &mut x] {
                v.set_operations(Loops {
                    dropped: Arc::new(AtomicBool::new(false)),
                })
                .unwrap();
            }
        }
        let mut ksp = Ksp::create(&petsc.comm()).unwrap();
        ksp.set_type("gmres").unwrap();
        ksp.pc().unwrap().set_type("jacobi").unwrap();
        ksp.set_operators(&a, &a).unwrap();
        ksp.set_tolerances(Some(1e-10), None, Some(1000)).unwrap();
        let before = threaded_vec_ops();
        ksp.solve(&b, &mut x).unwrap();
        let iterations = ksp.iterations().unwrap();
        assert!(iterations > 5, "{iterations} iterations");
        (
            x.with_array(<[f64]>::to_vec).unwrap(),
            threaded_vec_ops() - before,
        )
    };
    let (petsc_x, none) = solve(false);
    assert_eq!(none, 0, "PETSc's own operations");
    let (ours, calls) = solve(true);
    // GMRES: per iteration at least an mdot, a maxpy and a norm.
    assert!(calls > 50, "{calls} calls");
    let scale = petsc_x.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for (o, p) in ours.iter().zip(&petsc_x) {
        assert!((o - p).abs() <= 1e-9 * scale, "{o} against PETSc's {p}");
    }
}

/// The vectors PETSc creates from a matrix of `Matrix::set_vector_operations` (`MatCreateVecs`)
/// call the kernels (counted) and have the layouts of PETSc's own; so do the work vectors of a
/// Chebyshev solver with Jacobi set up before it has a solution, of which only the matrix has
/// them (b and x are PETSc's own; as PCMG sets up the smoother of its finest level), and its
/// solution matches PETSc's.
#[test]
fn matrix_vecs_keep_ops() {
    let petsc = Petsc::init(&[]).unwrap();
    let n = 2000;
    let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..n as i64 {
        for (c, value) in [(r - 1, -1.0), (r, 2.5), (r + 1, -1.2)] {
            if (0..n as i64).contains(&c) {
                rows.push(r);
                cols.push(c);
                values.push(value);
            }
        }
    }
    let matrix = || {
        let mut a = Matrix::aij_coo(&petsc.comm(), n, n, &rows, &cols).unwrap();
        a.set_values_coo(&values).unwrap();
        a
    };
    let mut a = matrix();
    let dropped = Arc::new(AtomicBool::new(false));
    a.set_vector_operations(Loops {
        dropped: Arc::clone(&dropped),
    })
    .unwrap();
    let (mut right, mut left) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert_eq!(
        unsafe { sys::MatCreateVecs(a.as_raw(), &mut right, &mut left) },
        0
    );
    let (mut right, left) = unsafe { (Vector::from_raw(right), Vector::from_raw(left)) };
    assert_eq!((right.size().unwrap(), left.local_size().unwrap()), (n, n));
    let before = threaded_vec_ops();
    right.set(1.0).unwrap();
    assert_eq!(right.dot(&left).unwrap(), 0.0);
    assert_eq!(
        threaded_vec_ops() - before,
        2,
        "the operations of MatCreateVecs's vectors"
    );
    let solve = |a: &Matrix| -> (Vec<f64>, usize) {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        let b = random_vector(&petsc, n, &mut state);
        let mut x = Vector::create_seq(&petsc, n).unwrap();
        let mut ksp = Ksp::create(&petsc.comm()).unwrap();
        ksp.set_type("chebyshev").unwrap();
        ksp.pc().unwrap().set_type("jacobi").unwrap();
        ksp.set_operators(a, a).unwrap();
        ksp.set_tolerances(Some(1e-10), None, Some(200)).unwrap();
        let before = threaded_vec_ops();
        // Set up before it has a solution, as PCMG sets up its smoothers: the work vectors come
        // from the operator (`KSPCreateVecs`, `MatCreateVecs`).
        assert_eq!(unsafe { sys::KSPSetUp(ksp.as_raw()) }, 0);
        ksp.solve(&b, &mut x).unwrap();
        (
            x.with_array(<[f64]>::to_vec).unwrap(),
            threaded_vec_ops() - before,
        )
    };
    let (petsc_x, none) = solve(&matrix());
    assert_eq!(none, 0, "PETSc's own vectors");
    let (ours, calls) = solve(&a);
    assert!(calls > 100, "{calls} calls of the work vectors' operations");
    let scale = petsc_x.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for (o, p) in ours.iter().zip(&petsc_x) {
        assert!((o - p).abs() <= 1e-9 * scale, "{o} against PETSc's {p}");
    }
    drop((right, left, a));
    assert!(
        dropped.load(Ordering::Relaxed),
        "the kernels dropped with the last object"
    );
}

/// The vectors of `MatCreateVecs` of a matrix of `Matrix::set_vector_operations` have the
/// layouts and the type of PETSc's own, also for a matrix which is not square and on several
/// processes: `right` that of the columns, `left` that of the rows, `VECSEQ` on one process and
/// `VECMPI` on two.
#[test]
fn matrix_vecs_have_petsc_layouts() {
    const NAME: &str = "matrix_vecs_have_petsc_layouts";
    for ranks in [1, 2] {
        let Some(_) = test_support::on_threads(ranks, &[1], NAME, || {
            let petsc = Petsc::init(&[]).unwrap();
            let rank = petsc.comm().rank() as sys::PetscInt;
            // 3 + rank rows and 5 columns on each process.
            let matrix = || unsafe {
                let mut a = std::ptr::null_mut();
                assert_eq!(sys::MatCreate(petsc.comm().as_raw(), &mut a), 0);
                let a = Matrix::from_raw(a);
                let (any, aij) = (sys::PETSC_DETERMINE, sys::MATAIJ.as_ptr().cast());
                assert_eq!(sys::MatSetSizes(a.as_raw(), 3 + rank, 5, any, any), 0);
                assert_eq!(sys::MatSetType(a.as_raw(), aij), 0);
                assert_eq!(sys::MatSetUp(a.as_raw()), 0);
                assert_eq!(
                    sys::MatAssemblyBegin(a.as_raw(), sys::MAT_FINAL_ASSEMBLY),
                    0
                );
                assert_eq!(sys::MatAssemblyEnd(a.as_raw(), sys::MAT_FINAL_ASSEMBLY), 0);
                a
            };
            let vecs = |a: &Matrix| unsafe {
                let (mut right, mut left) = (std::ptr::null_mut(), std::ptr::null_mut());
                assert_eq!(sys::MatCreateVecs(a.as_raw(), &mut right, &mut left), 0);
                let (right, left) = (Vector::from_raw(right), Vector::from_raw(left));
                let mut kinds = [String::new(), String::new()];
                for (kind, v) in kinds.iter_mut().zip([&right, &left]) {
                    let mut name = std::ptr::null();
                    assert_eq!(sys::VecGetType(v.as_raw(), &mut name), 0);
                    *kind = std::ffi::CStr::from_ptr(name).to_str().unwrap().to_owned();
                }
                let sizes = |v: &Vector| (v.local_size().unwrap(), v.size().unwrap());
                (sizes(&right), sizes(&left), kinds)
            };
            let mut ours = matrix();
            ours.set_vector_operations(Loops {
                dropped: Arc::new(AtomicBool::new(false)),
            })
            .unwrap();
            let (theirs, mine) = (vecs(&matrix()), vecs(&ours));
            assert_eq!(mine, theirs);
            let size = petsc.comm().size();
            let rows = (3 + rank as usize, 3 * size + size * (size - 1) / 2);
            assert_eq!((mine.0, mine.1), ((5, 5 * size), rows));
            let standard = if size == 1 { "seq" } else { "mpi" };
            assert_eq!(mine.2, [standard, standard]);
            (rank == 0).then(Vec::new)
        }) else {
            return;
        };
    }
}

/// The bits of the values of the nonzeros of the AIJ matrix `a`: of the matrix on one process, of
/// its diagonal and then its off-diagonal block on several.
fn nonzero_bits(a: &Matrix, processes: usize) -> Vec<u64> {
    let mut blocks = vec![a.as_raw()];
    if processes > 1 {
        let (mut diagonal, mut off) = (std::ptr::null_mut(), std::ptr::null_mut());
        let null = std::ptr::null_mut();
        assert_eq!(
            unsafe { sys::MatMPIAIJGetSeqAIJ(a.as_raw(), &mut diagonal, &mut off, null) },
            0
        );
        blocks = vec![diagonal, off];
    }
    let mut bits = Vec::new();
    for block in blocks {
        let mut info: sys::MatInfo = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { sys::MatGetInfo(block, sys::MAT_LOCAL, &mut info) },
            0
        );
        let mut values = std::ptr::null();
        assert_eq!(unsafe { sys::MatSeqAIJGetArrayRead(block, &mut values) }, 0);
        let n = info.nz_used as usize;
        let slice = if n == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(values, n) }
        };
        bits.extend(slice.iter().map(|v| v.to_bits()));
        assert_eq!(
            unsafe { sys::MatSeqAIJRestoreArrayRead(block, &mut values) },
            0
        );
    }
    bits
}

/// `Matrix::set_values_coo_on` writes the matrix of `MatSetValuesCOO` bit for bit (so the same on
/// any number of threads), on 1, 2 and 4 threads, on 1 and 2 processes: a pattern of 30,000 rows
/// (more than a block of nonzeros per thread) whose COO entries repeat a nonzero up to 9 times in
/// a random order, with rows of the other process among them (sent to it), and values of either
/// sign, zeros and -0.0 among them. On 2 processes every path is taken: entries into the
/// off-diagonal block, and entries sent to the other process into both blocks there. Twice in a
/// row: the values are replaced, not added.
#[test]
fn direct_rows_bitwise_equal_coo() {
    const NAME: &str = "direct_rows_bitwise_equal_coo";
    for ranks in [1, 2] {
        let Some(runs) = test_support::on_threads(ranks, &[1, 2, 4], NAME, || {
            let petsc = Petsc::init(&[]).unwrap();
            let parallel = Parallel::new(test_support::threads()).unwrap();
            let comm = petsc.comm();
            let (rank, size) = (comm.rank() as u64, comm.size());
            let n = 30_000;
            let first = rank as i64 * n as i64;
            let all = (n * size) as i64;
            let mut state = 0x2545_f491_4f6c_dd1d ^ (rank + 1);
            let (mut rows, mut cols) = (Vec::new(), Vec::new());
            for r in 0..n as i64 {
                for c in [-1, 0, 1, 7] {
                    let repeats = 1 + (random(&mut state) * 9.0) as usize;
                    for _ in 0..repeats {
                        // A row of the next process now and then (the last process's own).
                        let row = if random(&mut state) < 0.02 {
                            (first + n as i64 + r) % all
                        } else {
                            first + r
                        };
                        rows.push(row);
                        cols.push((row + c).rem_euclid(all));
                    }
                }
            }
            // Shuffled, so that the repeats of a nonzero are apart.
            for k in (1..rows.len()).rev() {
                let j = (random(&mut state) * (k + 1) as f64) as usize;
                rows.swap(k, j);
                cols.swap(k, j);
            }
            let values = |state: &mut u64| -> Vec<f64> {
                (0..rows.len())
                    .map(|_| match (random(state) * 20.0) as u32 {
                        0 => 0.0,
                        1 => -0.0,
                        _ => (random(state) - 0.5) * 10f64.powf(6.0 * random(state) - 3.0),
                    })
                    .collect()
            };
            let mut coo = Matrix::aij_coo(&comm, n, n * size, &rows, &cols).unwrap();
            if size > 1 {
                // SAFETY: zero is valid for the counts and pointers of the structure.
                let mut c: sys::petsc_sys_coo = unsafe { std::mem::zeroed() };
                assert_eq!(unsafe { sys::petsc_sys_mat_coo(coo.as_raw(), &mut c) }, 0);
                assert!(
                    c.bnnz > 0 && c.sendlen > 0 && c.annz2 > 0 && c.bnnz2 > 0,
                    "process {rank}: B {}, sent {}, remote into A {} and B {}",
                    c.bnnz,
                    c.sendlen,
                    c.annz2,
                    c.bnnz2
                );
            }
            let mut direct = coo.duplicate().unwrap();
            let mut bits = Vec::new();
            for _ in 0..2 {
                let v = values(&mut state);
                coo.set_values_coo(&v).unwrap();
                direct.set_values_coo_on(&v, &parallel).unwrap();
                bits = nonzero_bits(&direct, size);
                assert!(bits == nonzero_bits(&coo, size), "process {rank}");
            }
            let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            comm.gather_bytes(0, &bytes)
                .unwrap()
                .map(|all| all.concat())
        }) else {
            return;
        };
        assert!(runs.iter().all(|run| *run == runs[0]), "{ranks} processes");
    }
}
