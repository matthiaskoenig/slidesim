//! `SNES`: nonlinear solvers.

use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};

use crate::{ConvergedReason, Ksp, Result, alive, chk, sys};

/// An owned reference to a PETSc nonlinear solver (`SNES`), shared with the object which holds
/// it (for example [`crate::Ts::snes`]); PETSc destroys it with its last reference.
#[derive(Debug)]
pub struct Snes {
    raw: sys::SNES,
}

impl Snes {
    /// Takes a new reference to `raw`.
    ///
    /// # Safety
    /// `raw` is a valid `SNES`.
    pub(crate) unsafe fn shared(raw: sys::SNES) -> Result<Snes> {
        chk!(unsafe { sys::PetscObjectReference(raw as sys::PetscObject) });
        Ok(Snes { raw })
    }

    pub fn as_raw(&self) -> sys::SNES {
        self.raw
    }

    /// The linear solver (`SNESGetKSP`), shared.
    pub fn ksp(&self) -> Result<Ksp> {
        let mut raw = null_mut();
        chk!(unsafe { sys::SNESGetKSP(self.raw, &mut raw) });
        // SAFETY: a valid KSP, borrowed from the SNES.
        unsafe { Ksp::shared(raw) }
    }

    /// Sets the relative tolerance `rtol` of the norm of the residual, against that of the
    /// initial guess, and the tolerance `stol` of the norm of a Newton step, relative to the
    /// norm of the solution (`SNESSetTolerances`); the absolute tolerance and the maximum number
    /// of iterations stay. Collective.
    pub fn set_tolerances(&mut self, rtol: f64, stol: f64) -> Result<()> {
        // SAFETY: a valid SNES; PETSC_CURRENT keeps a value.
        let keep = sys::PETSC_CURRENT as sys::PetscReal;
        chk!(unsafe {
            sys::SNESSetTolerances(
                self.raw,
                keep,
                rtol,
                stol,
                sys::PETSC_CURRENT as sys::PetscInt,
                sys::PETSC_CURRENT as sys::PetscInt,
            )
        });
        Ok(())
    }

    /// The relative tolerance of the residual and the tolerance of the steps, `[rtol, stol]`
    /// (`SNESGetTolerances`).
    pub fn tolerances(&self) -> Result<[f64; 2]> {
        let (mut rtol, mut stol) = (0.0, 0.0);
        chk!(unsafe {
            sys::SNESGetTolerances(
                self.raw,
                null_mut(),
                &mut rtol,
                &mut stol,
                null_mut(),
                null_mut(),
            )
        });
        Ok([rtol, stol])
    }

    /// Makes the convergence test PETSc's default (`SNESConvergedDefault`) with two guards
    /// (`SNESSetConvergenceTest`): a small step (`SNES_CONVERGED_SNORM_RELATIVE`) is
    /// convergence only if the line search took the full Newton step (`lambda` 1), not a step
    /// it cut short at a residual which did not fall; and the iterations end with
    /// `SNES_DIVERGED_LOCAL_MIN` once the norm of the residual is above `reduction` times its
    /// norm `window` iterations before (they stagnate), instead of going on to the limit of
    /// iterations. Collective.
    pub fn set_guarded_convergence_test(&mut self, window: usize, reduction: f64) -> Result<()> {
        let call = "SNESSetConvergenceTest";
        crate::__ensure_alive(call)?;
        let guard = Box::into_raw(Box::new(Guard {
            window,
            reduction,
            norms: Vec::new(),
        }));
        // SAFETY: `self.raw` is a live SNES; PETSc owns `guard` from here and frees it with
        // `destroy_guard`, unless the call fails.
        let ierr = unsafe {
            sys::SNESSetConvergenceTest(
                self.raw,
                Some(guarded_convergence),
                guard.cast(),
                Some(destroy_guard),
            )
        };
        if ierr != 0 {
            // SAFETY: the call failed, so PETSc did not take `guard`: it is still the box above.
            drop(unsafe { Box::from_raw(guard) });
        }
        crate::__check(ierr, call)
    }

    /// Why the last solve stopped (`SNESGetConvergedReason`).
    pub fn converged_reason(&self) -> Result<ConvergedReason> {
        let mut code = 0;
        chk!(unsafe { sys::SNESGetConvergedReason(self.raw, &mut code) });
        let mut name: *const c_char = null();
        // SAFETY: a static string of PETSc.
        chk!(unsafe { sys::SNESGetConvergedReasonString(self.raw, &mut name) });
        Ok(ConvergedReason::new(code, name))
    }
}

/// The state of the convergence test of [`Snes::set_guarded_convergence_test`].
struct Guard {
    window: usize,
    reduction: f64,
    /// The norms of the residual of the iterations of the solve so far.
    norms: Vec<f64>,
}

/// The convergence test of [`Snes::set_guarded_convergence_test`].
unsafe extern "C" fn guarded_convergence(
    snes: sys::SNES,
    it: sys::PetscInt,
    xnorm: sys::PetscReal,
    snorm: sys::PetscReal,
    fnorm: sys::PetscReal,
    reason: *mut sys::SNESConvergedReason,
    ctx: sys::PetscCtx,
) -> sys::PetscErrorCode {
    // SAFETY: PETSc passes a valid SNES and reason, and the context of
    // `set_guarded_convergence_test`, which lives until `destroy_guard`.
    unsafe {
        let ierr = sys::SNESConvergedDefault(snes, it, xnorm, snorm, fnorm, reason, null_mut());
        if ierr != 0 {
            return ierr;
        }
        let guard = &mut *ctx.cast::<Guard>();
        if it == 0 {
            guard.norms.clear();
        }
        guard.norms.push(fnorm);
        if *reason == sys::SNES_CONVERGED_SNORM_RELATIVE {
            let mut search = null_mut();
            let mut lambda = 1.0;
            let ierr = sys::SNESGetLineSearch(snes, &mut search);
            if ierr != 0 {
                return ierr;
            }
            let ierr = sys::SNESLineSearchGetLambda(search, &mut lambda);
            if ierr != 0 {
                return ierr;
            }
            if lambda < 1.0 {
                *reason = sys::SNES_CONVERGED_ITERATING;
            }
        }
        let n = guard.norms.len();
        if *reason == sys::SNES_CONVERGED_ITERATING
            && n > guard.window
            && fnorm > guard.reduction * guard.norms[n - 1 - guard.window]
        {
            *reason = sys::SNES_DIVERGED_LOCAL_MIN;
        }
    }
    0
}

/// Frees the context of [`guarded_convergence`]; PETSc passes its address.
unsafe extern "C" fn destroy_guard(ctx: sys::PetscCtxRt) -> sys::PetscErrorCode {
    // SAFETY: the address of the context of `set_guarded_convergence_test`, freed once.
    unsafe {
        let guard = ctx.cast::<*mut c_void>();
        drop(Box::from_raw((*guard).cast::<Guard>()));
        *guard = null_mut();
    }
    0
}

impl Drop for Snes {
    fn drop(&mut self) {
        if alive() {
            crate::error::destroyed(unsafe { sys::SNESDestroy(&mut self.raw) }, "SNESDestroy");
        }
    }
}
