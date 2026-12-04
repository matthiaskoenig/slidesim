//! The global options database: single options, and options scoped to a prefix and a lifetime.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::ffi::{CStr, c_char};
use std::marker::PhantomData;
use std::ptr::{null, null_mut};

use crate::{Comm, Error, Result, alive, c_string, chk, sys};

/// The option of the algorithm of `MatPtAP` (see [`set_global_reproducible_ptap`]).
const PTAP_ALGORITHM: &str = "-matptap_via";

/// Makes every triple product `P^T A P` of a `MATMPIAIJ` matrix in this process sum in an order
/// fixed by the matrices, among them those by which algebraic multigrid (`PCGAMG`) makes the
/// operator of each coarser level, so that the operators, and with them the solves, are the
/// same bit for bit from run to run: on several processes PETSc's default algorithm of
/// `MatPtAP` for `MATMPIAIJ` matrices adds the entries of the rows of other processes into their
/// matrix as their messages arrive (`MatStashScatterGetMesg_BTS`, `MPI_Waitsome`), so an entry
/// with contributions from two or more other processes sums in the order of their arrival. The
/// algorithm `allatonce` receives them into places of their own (`PetscSF`, `MPI_REPLACE`) and
/// adds them in a fixed order. This sets `-matptap_via allatonce` in the global options
/// database, unless `-matptap_via` is set already (the command line wins), and only if `comm`
/// has several processes.
///
/// Process-global, and it stays: the products of `PCGAMG` are made inside its set-up with no
/// options prefix (`MatPtAP` reads the unprefixed option), so no scoped way exists in PETSc
/// 3.26.1, and the option holds for every `MatPtAP` of the process from then on. `MatPtAP` of a
/// `MATSEQAIJ` matrix knows no `allatonce` and would fail with it, which is why it is not set on
/// one process (there the products are `MATSEQAIJ`, summed in a fixed order). Not collective.
pub fn set_global_reproducible_ptap(comm: Comm<'_>) -> Result<()> {
    if comm.size() > 1 && get(PTAP_ALGORITHM)?.is_none() {
        set(PTAP_ALGORITHM, Some("allatonce"))?;
    }
    Ok(())
}

/// The value of the option `name` in the global options database (see [`crate::Petsc::option`]).
pub fn get(name: &str) -> Result<Option<String>> {
    crate::error::ensure_alive("PetscOptionsFindPair")?;
    let name = c_string(name, "PETSc option")?;
    let mut value: *const c_char = null();
    let mut set = false;
    // SAFETY: `value` points into the options database, and is copied before any other call.
    chk!(unsafe {
        sys::PetscOptionsFindPair(null_mut(), null(), name.as_ptr(), &mut value, &mut set)
    });
    Ok(set.then(|| lossy(value)))
}

/// Sets the option `name` in the global options database (see [`crate::Petsc::set_option`]).
pub(crate) fn set(name: &str, value: Option<&str>) -> Result<()> {
    if !name.starts_with('-') {
        return Err(Error::new(
            sys::PETSC_ERR_ARG_WRONG,
            format!("PETSc option {name:?} does not start with '-'"),
        ));
    }
    let name = c_string(name, "PETSc option")?;
    let value = value
        .map(|v| c_string(v, "PETSc option value"))
        .transpose()?;
    // SAFETY: PETSc copies both strings.
    chk!(unsafe {
        sys::PetscOptionsSetValue(
            null_mut(),
            name.as_ptr(),
            value.as_ref().map_or(null(), |v| v.as_ptr()),
        )
    });
    Ok(())
}

/// Removes the option `name` from the global options database.
pub(crate) fn clear(name: &str) -> Result<()> {
    let name = c_string(name, "PETSc option")?;
    chk!(unsafe { sys::PetscOptionsClearValue(null_mut(), name.as_ptr()) });
    Ok(())
}

/// Sets the option `name` back to `previous`, as [`get`] returned it.
pub(crate) fn restore(name: &str, previous: Option<&str>) -> Result<()> {
    match previous {
        None => clear(name),
        Some("") => set(name, None),
        Some(v) => set(name, Some(v)),
    }
}

/// A C string of PETSc as a `String` (empty for null).
fn lossy(s: *const c_char) -> String {
    if s.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}

thread_local! {
    /// The prefixes of the live [`OptionsScope`]s, in lower case (option names are case
    /// insensitive).
    static LIVE: RefCell<BTreeSet<String>> = const { RefCell::new(BTreeSet::new()) };
}

/// Options in the global options database under a prefix, for as long as the scope lives: the
/// options of the PETSc objects with that prefix (`TSSetOptionsPrefix` and the like), and of no
/// other object. The scope sets only options which are not in the database yet: an option
/// already there (from the command line of [`crate::Petsc::init`], or set by the caller) holds,
/// so the command line overrides the scope. Dropping the scope removes the options it set, and
/// leaves every other option as it is.
///
/// One scope per prefix lives at a time, so that objects of different scopes never read each
/// other's options.
#[derive(Debug)]
pub struct OptionsScope {
    /// The key of the prefix in [`LIVE`].
    key: String,
    /// The full names (`-prefix_name`) of the options the scope set, which were not in the
    /// database before.
    set: Vec<String>,
    /// The names of `set` the caller read through [`OptionsScope::get`], which PETSc does not
    /// count as used (`PetscOptionsFindPair` marks nothing), and which [`OptionsScope::unused`]
    /// therefore counts itself.
    read: RefCell<BTreeSet<String>>,
    _not_send: PhantomData<*const ()>,
}

impl OptionsScope {
    /// Sets the options of `texts` under `prefix`, each unless it is in the database already:
    /// each text is an options string as on the command line (for example `-ksp_type cg
    /// -ksp_monitor`, read by `PetscOptionsInsertString`, so `-options_file` works too), and a
    /// later text overrides the options of an earlier one. `-ksp_type cg` under the prefix `u_`
    /// sets `-u_ksp_type cg`, unless `-u_ksp_type` is set (option names are case insensitive).
    /// So the order of precedence, lowest first, is: the texts in order, then the options in
    /// the database (the command line).
    ///
    /// An option is set as it is written, so a name which already carries `prefix` lands under
    /// it twice (`-u_ksp_type` under `u_` sets `-u_u_ksp_type`), where nothing reads it. So does
    /// a misspelt name, one of another prefix, and one of a solver the options did not build.
    /// [`OptionsScope::unused_of`] is how the caller finds all of these, once its solvers have
    /// read their options.
    ///
    /// Errors: `prefix` does not start with a letter or has characters other than ASCII letters,
    /// digits and `_` (`PETSC_ERR_ARG_WRONG`); a scope of `prefix` is alive
    /// (`PETSC_ERR_ARG_WRONGSTATE`); PETSc cannot read a text. A refused text leaves the
    /// database and the prefix as they were.
    pub fn new(prefix: &str, texts: &[&str]) -> Result<OptionsScope> {
        let valid = prefix.starts_with(|c: char| c.is_ascii_alphabetic())
            && prefix
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !valid {
            return Err(Error::new(
                sys::PETSC_ERR_ARG_WRONG,
                format!(
                    "options prefix {prefix:?}: it must start with a letter and have ASCII \
                     letters, digits and '_' only"
                ),
            ));
        }
        let key = prefix.to_ascii_lowercase();
        if LIVE.with(|live| live.borrow().contains(&key)) {
            return Err(Error::new(
                sys::PETSC_ERR_ARG_WRONGSTATE,
                format!("options prefix {prefix:?} is in use by another scope"),
            ));
        }
        let options = parse(prefix, texts)?;
        LIVE.with(|live| live.borrow_mut().insert(key.clone()));
        let mut scope = OptionsScope {
            key,
            set: Vec::with_capacity(options.len()),
            read: RefCell::new(BTreeSet::new()),
            _not_send: PhantomData,
        };
        // On an error, dropping the scope removes the options set so far.
        for (name, value) in options {
            let name = format!("-{name}");
            if get(&name)?.is_some() {
                continue;
            }
            set(&name, value.as_deref())?;
            scope.set.push(name);
        }
        Ok(scope)
    }
}

impl OptionsScope {
    /// The value of the option `name` under the prefix of the scope (`-snes_rtol` for
    /// `-<prefix>snes_rtol`) in the global options database, whoever set it: the scope, or the
    /// command line. `None` if it is not set, `Some("")` if it is set without a value.
    ///
    /// Errors: `name` does not start with `-` (`PETSC_ERR_ARG_WRONG`).
    pub fn get(&self, name: &str) -> Result<Option<String>> {
        let Some(name) = name.strip_prefix('-') else {
            return Err(Error::new(
                sys::PETSC_ERR_ARG_WRONG,
                format!("PETSc option {name:?} does not start with '-'"),
            ));
        };
        let name = format!("-{}{name}", self.key);
        // PETSc marks nothing as used for a `PetscOptionsFindPair`, so the scope counts the
        // reads of its caller itself (see `OptionsScope::unused_of`). Lower case, as PETSc
        // matches option names: the scope's prefix keeps the case it was made with, and the
        // name the caller asks for need not have it.
        self.read.borrow_mut().insert(name.to_ascii_lowercase());
        get(&name)
    }

    /// The options of `text` which nothing has read, named as `text` writes them (without the
    /// prefix the scope adds), in the order the scope set them. An option lands in the database
    /// whatever its name says, so this is what tells a misspelt name (`-ksp_tyep`), a name which
    /// already carries the prefix (`-u_ksp_type` under `u_`, set as `-u_u_ksp_type`), a name of
    /// another prefix, and an option of a solver the options did not build (`-mg_coarse_pc_type`
    /// under `-pc_type jacobi`) from one which did its work.
    ///
    /// `text` is one of the texts the scope was made with, which is what restricts the answer to
    /// the options of one caller: a default the scope sets for every problem may be the option
    /// of one time integration or one preconditioner, and go unread wherever the options chose
    /// another. The options of `text` which the database held already are not the scope's and
    /// are left out.
    ///
    /// PETSc marks an option used where a solver reads it, which is in `SetFromOptions` for most
    /// and in `SetUp` for the ones a preconditioner builds, so call this once the solvers are
    /// set up and have taken a step; before that the options of the later readers are still
    /// unused. The reads through [`OptionsScope::get`] count as reads here.
    ///
    /// Collective on `comm`: an option one process read is read (`MPI_Allreduce`), so the
    /// processes cannot disagree about what to do next.
    ///
    /// Errors: PETSc cannot read `text` (`PETSC_ERR_ARG_WRONG`).
    pub fn unused_of(&self, text: &str, comm: &Comm<'_>) -> Result<Vec<String>> {
        let of_text: BTreeSet<String> = parse(&self.key, &[text])?
            .into_iter()
            .map(|(name, _)| name.to_ascii_lowercase())
            .collect();
        let read = self.read.borrow();
        let mut unused = Vec::new();
        for name in &self.set {
            // PETSc stores the names without the leading '-' (`PetscOptionsSetValue` strips it).
            let bare = name.trim_start_matches('-');
            let lower = bare.to_ascii_lowercase();
            if !of_text.contains(&lower) || read.contains(&format!("-{lower}")) {
                continue;
            }
            let mut used = false;
            let c = c_string(bare, "PETSc option")?;
            chk!(unsafe { sys::PetscOptionsUsed(null_mut(), c.as_ptr(), &mut used) });
            if comm.max_int(sys::PetscInt::from(used))? == 0 {
                // As the caller wrote it: the prefix is the scope's, and it keeps its length
                // whatever its case.
                unused.push(format!("-{}", &bare[self.key.len()..]));
            }
        }
        Ok(unused)
    }
}

impl Drop for OptionsScope {
    fn drop(&mut self) {
        if alive() {
            for name in &self.set {
                // Nothing to report an error to; the other options are still removed.
                let _ = clear(name);
            }
        }
        LIVE.with(|live| live.borrow_mut().remove(&self.key));
    }
}

/// The options of `texts` under `prefix` (names without the leading `-`, and values), as PETSc
/// reads them: into a database of their own, all of whose options are unused
/// (`PetscOptionsLeftGet`).
fn parse(prefix: &str, texts: &[&str]) -> Result<Vec<(String, Option<String>)>> {
    let prefix = c_string(prefix, "options prefix")?;
    let texts = texts
        .iter()
        .map(|t| c_string(t, "PETSc options"))
        .collect::<Result<Vec<_>>>()?;
    let mut db: sys::PetscOptions = null_mut();
    chk!(unsafe { sys::PetscOptionsCreate(&mut db) });
    let parsed = (|| {
        chk!(unsafe { sys::PetscOptionsPrefixPush(db, prefix.as_ptr()) });
        for text in &texts {
            chk!(unsafe { sys::PetscOptionsInsertString(db, text.as_ptr()) });
        }
        chk!(unsafe { sys::PetscOptionsPrefixPop(db) });
        let mut n = 0;
        let (mut names, mut values) = (null_mut(), null_mut());
        // SAFETY: `n` names and values (null for an option without a value), borrowed from
        // `db` until the restore.
        chk!(unsafe { sys::PetscOptionsLeftGet(db, &mut n, &mut names, &mut values) });
        let options = (0..n as usize)
            .map(|i| {
                let (name, value) = unsafe { (*names.add(i), *values.add(i)) };
                (lossy(name), (!value.is_null()).then(|| lossy(value)))
            })
            .collect();
        chk!(unsafe { sys::PetscOptionsLeftRestore(db, &mut n, &mut names, &mut values) });
        Ok(options)
    })();
    // Cannot fail: the prefix stack does not matter, and nothing was pushed.
    unsafe { sys::PetscOptionsDestroy(&mut db) };
    parsed
}
