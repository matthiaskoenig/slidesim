//! PETSc is called from one thread, its owner: the thread which initialized it. In debug builds
//! a call of a wrapper from another thread panics (`petsc::owner_thread_check`). Rust code may
//! run on the threads of a pool between two calls of the owner: the multiply of
//! `Matrix::set_mult`. nextest runs each test in its own process, so every test initializes
//! PETSc once.

use parallel::Parallel;
use petsc::{Matrix, Petsc, ShellOperator, VecMut, VecRef, Vector, sys, threaded_mults};

/// A vector handed to another thread, which safe code cannot do (`Vector` is not `Send`): as a
/// raw pointer which a caller declares sendable, the way a mistake in unsafe code would.
struct Sendable(*const Vector);

// SAFETY: not safe; the test shows that the wrappers refuse the call on the other thread.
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
                assert!(
                    after.blocks_off_owner > before.blocks_off_owner,
                    "{after:?}"
                );
            }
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
