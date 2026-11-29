//! PETSc is called from one thread, its owner: the thread which initialized it. In debug builds
//! a call of a wrapper from another thread panics (`petsc::owner_thread_check`). nextest runs
//! each test in its own process, so every test initializes PETSc once.

#![cfg(debug_assertions)]

use petsc::{Petsc, Vector};

/// A vector handed to another thread, which safe code cannot do (`Vector` is not `Send`): as a
/// raw pointer which a caller declares sendable, the way a mistake in unsafe code would.
struct Sendable(*const Vector);

// SAFETY: not safe; the test shows that the wrappers refuse the call on the other thread.
unsafe impl Send for Sendable {}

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
