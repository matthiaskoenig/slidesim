//! What the build script (`build.rs`) makes of git's answers for the engine record: whether the
//! working tree is dirty, and whether a git checkout is the engine's own. Shared with the crate
//! for its tests.

use std::path::Path;

/// Whether `git status --porcelain` printed `porcelain` for a working tree with changes beyond
/// its commit: any line, a change or an untracked file (a new source file the build compiles).
pub fn dirty(porcelain: &str) -> bool {
    porcelain.lines().any(|line| !line.trim().is_empty())
}

/// Whether the git checkout of top level `toplevel` (`git rev-parse --show-toplevel`) holds the
/// crate of manifest directory `manifest`, both canonical: otherwise its commit is not the
/// engine's (a `GIT_DIR` of another repository, say).
pub fn is_own_checkout(toplevel: &Path, manifest: &Path) -> bool {
    manifest.starts_with(toplevel)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{dirty, is_own_checkout};

    #[test]
    fn a_tree_is_dirty_with_any_change_or_untracked_file() {
        assert!(!dirty(""));
        assert!(!dirty("\n"));
        assert!(dirty(" M crates/voxel/src/lib.rs\n"));
        assert!(dirty("M  crates/contracts/src/result_voxel.rs\n"));
        assert!(dirty("?? crates/voxel/src/new.rs\n"));
        assert!(dirty(" D crates/voxel/build.rs\n?? notes.txt\n"));
    }

    #[test]
    fn a_checkout_is_the_engines_own_only_where_it_holds_the_crate() {
        let manifest = Path::new("/work/slidesim/crates/voxel");
        assert!(is_own_checkout(Path::new("/work/slidesim"), manifest));
        assert!(is_own_checkout(
            Path::new("/work/slidesim/crates/voxel"),
            manifest
        ));
        assert!(!is_own_checkout(Path::new("/work/other"), manifest));
        assert!(!is_own_checkout(
            Path::new("/work/slidesim/crates/contracts"),
            manifest
        ));
        // A prefix of the name is no parent directory.
        assert!(!is_own_checkout(Path::new("/work/slide"), manifest));
    }
}
