//! The errors of the processes agreed on before a collective call: each process does its local
//! work in a closure (`mine`) and passes its result to [`agree`], so that a process whose local
//! work failed does not leave the others waiting in the collective calls after it.

use petsc::Comm;

use crate::{PdeError, Result};

/// The first error of the processes of `comm`, on every process: `local` where no process has
/// one, else the error of the lowest process with one, the same variant and text on every process
/// (a [`PdeError::Unsupported`] and a [`PdeError::Petsc`] as they are, any other error as its
/// message in a [`PdeError::Unsupported`]). Collective.
pub(crate) fn agree<T>(comm: &Comm, local: Result<T>) -> Result<T> {
    let (size, rank) = (comm.size(), comm.rank());
    // The lowest failing process has the largest `size - rank`.
    let first = comm.max_int(if local.is_err() {
        (size - rank) as petsc::sys::PetscInt
    } else {
        0
    })?;
    if first == 0 {
        return local;
    }
    let root = size - first as usize;
    // Every process takes the error from the bytes of the root, the root too.
    let mut bytes = match &local {
        Err(e) if rank == root => encode(e),
        _ => Vec::new(),
    };
    comm.broadcast_bytes(root, &mut bytes)?;
    Err(decode(&bytes))
}

/// The kinds of errors [`agree`] sends.
const PETSC: u8 = 1;
const UNSUPPORTED: u8 = 2;

/// `e` as bytes for [`decode`]: its kind, a PETSc error's code, the message.
fn encode(e: &PdeError) -> Vec<u8> {
    let mut bytes = Vec::new();
    match e {
        PdeError::Petsc(e) => {
            bytes.push(PETSC);
            bytes.extend(e.code.to_le_bytes());
            bytes.extend(e.message.as_bytes());
        }
        PdeError::Unsupported(message) => {
            bytes.push(UNSUPPORTED);
            bytes.extend(message.as_bytes());
        }
        e => {
            bytes.push(UNSUPPORTED);
            bytes.extend(e.to_string().as_bytes());
        }
    }
    bytes
}

/// The error of the bytes of [`encode`].
fn decode(bytes: &[u8]) -> PdeError {
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    match bytes.first() {
        Some(&PETSC) => {
            let (code, message) = bytes[1..].split_at(size_of::<i32>());
            PdeError::Petsc(petsc::Error {
                code: i32::from_le_bytes(code.try_into().expect("4 bytes")),
                message: text(message),
            })
        }
        Some(&UNSUPPORTED) => PdeError::Unsupported(text(&bytes[1..])),
        kind => unreachable!("an error of the kind {kind:?}"),
    }
}

#[cfg(test)]
mod tests {
    use petsc::Petsc;

    use super::*;

    /// Each kind of error as it was, any other error as its message, through the bytes.
    #[test]
    fn errors_survive_their_bytes() {
        for code in [63, i32::MIN, i32::MAX, -1] {
            let e = decode(&encode(&PdeError::Petsc(petsc::Error {
                code,
                message: "a failure".to_string(),
            })));
            assert!(
                matches!(&e, PdeError::Petsc(e) if e.code == code && e.message == "a failure"),
                "{e}"
            );
        }
        let e = decode(&encode(&PdeError::Unsupported("a patch".to_string())));
        assert!(
            matches!(&e, PdeError::Unsupported(m) if m == "a patch"),
            "{e}"
        );
        let other = PdeError::NoLevel {
            level: 3,
            levels: 2,
        };
        let e = decode(&encode(&other));
        assert!(
            matches!(&e, PdeError::Unsupported(m) if *m == other.to_string()),
            "{e}"
        );
    }

    /// The error of [`agree`] on 2 processes, the same variant and text on both: none where no
    /// process has one; that of the only process with one, a PETSc error on process 1 and on
    /// process 0; that of process 0 where both have one.
    #[test]
    fn error_agrees_on_2_processes() {
        const NAME: &str = "agree::tests::error_agrees_on_2_processes";
        if test_support::ranks() == 1 {
            test_support::parallel(2, &[NAME]);
            return;
        }
        let p = Petsc::init(&[]).unwrap();
        let comm = p.comm();
        let rank = comm.rank();
        const MESSAGE: &str = "a failure of PETSc";
        let petsc = || {
            PdeError::Petsc(petsc::Error {
                code: 63,
                message: MESSAGE.to_string(),
            })
        };
        let is_petsc =
            |e: &PdeError| matches!(e, PdeError::Petsc(e) if e.code == 63 && e.message == MESSAGE);
        assert_eq!(agree(&comm, Ok(rank)).unwrap(), rank);
        for root in [1, 0] {
            let local = if rank == root { Err(petsc()) } else { Ok(()) };
            let e = agree(&comm, local).unwrap_err();
            assert!(is_petsc(&e), "process {rank}, failure on {root}: {e}");
        }
        let local: Result<()> = Err(if rank == 0 {
            PdeError::Unsupported("a patch".to_string())
        } else {
            petsc()
        });
        let e = agree(&comm, local).unwrap_err();
        assert!(
            matches!(&e, PdeError::Unsupported(m) if m == "a patch"),
            "process {rank}: {e}"
        );
    }
}
