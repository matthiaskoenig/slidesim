//! What the engine record of a run names of the build ([`voxel::provenance::engine_record`]):
//! the git commit of the source (`VOXEL_COMMIT`, 40 hex digits), whether the working tree had
//! changes beyond it (`VOXEL_DIRTY`, `true` or `false`), both empty outside a git checkout of
//! the engine or without git; the version of the Rust compiler (`VOXEL_RUSTC`, as
//! `rustc --version` gives it) and the build profile (`VOXEL_PROFILE`, `debug` or `release`).
//!
//! The commit and the dirty state are those of the tree at the build: the script runs again when
//! the checkout's `HEAD`, its log or the branch it names moves (a commit, a checkout), and when a
//! source of the engine changes (the crate and the workspace crates it is built from), so that an
//! uncommitted edit makes a build dirty. It does not watch the index: `git add` or a `git status`
//! that refreshes it would rebuild the engine and everything above it with no source changed. So
//! an edit outside the watched sources, or a revert by the index alone, can leave the dirty
//! state of the last run until one of those moves. It reads the status without refreshing the
//! index (`--no-optional-locks`).

use std::path::Path;
use std::process::Command;

// The decisions on git's answers, shared with the crate for their tests.
#[path = "src/provenance/git.rs"]
mod git;

/// The sources of the engine, relative to the crate: its own, its CUDA kernels and the workspace
/// crates it is built from.
const SOURCES: [&str; 6] = [
    "src",
    "kernels",
    "build.rs",
    "Cargo.toml",
    "../contracts/src",
    "../vessels/src",
];

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let manifest = Path::new(&manifest);
    let git = |args: &[&str]| -> Option<String> {
        let out = Command::new("git")
            .args(args)
            .current_dir(manifest)
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };

    // Only a checkout that holds the crate is the engine's: not one `GIT_DIR` points elsewhere.
    let canonical = |path: &Path| path.canonicalize().ok();
    let own = git(&["rev-parse", "--show-toplevel"]).is_some_and(|toplevel| {
        match (canonical(Path::new(&toplevel)), canonical(manifest)) {
            (Some(toplevel), Some(manifest)) => git::is_own_checkout(&toplevel, &manifest),
            _ => false,
        }
    });
    let commit = own
        .then(|| git(&["rev-parse", "--verify", "HEAD"]))
        .flatten()
        .filter(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()));
    let dirty = commit
        .as_ref()
        .and_then(|_| git(&["--no-optional-locks", "status", "--porcelain"]))
        .map(|status| git::dirty(&status));
    for source in SOURCES {
        let path = manifest.join(source);
        // A path that does not exist would run the script on every build.
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    // A worktree keeps its `HEAD` and log in its own git directory, the branches in the common
    // one. Not its index (see the module documentation).
    if let Some(dir) = git(&["rev-parse", "--absolute-git-dir"]) {
        for file in ["HEAD", "logs/HEAD"] {
            println!("cargo:rerun-if-changed={dir}/{file}");
        }
    }
    if let (Some(common), Some(branch)) = (
        git(&["rev-parse", "--path-format=absolute", "--git-common-dir"]),
        git(&["symbolic-ref", "-q", "HEAD"]),
    ) {
        let reference = Path::new(&common).join(&branch);
        // A packed branch has no file of its own: its moves rewrite the file of packed refs.
        let reference = if reference.exists() {
            reference
        } else {
            Path::new(&common).join("packed-refs")
        };
        println!("cargo:rerun-if-changed={}", reference.display());
    }
    println!(
        "cargo:rustc-env=VOXEL_COMMIT={}",
        commit.unwrap_or_default()
    );
    println!(
        "cargo:rustc-env=VOXEL_DIRTY={}",
        dirty.map(|d| d.to_string()).unwrap_or_default()
    );

    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let version = Command::new(&rustc)
        .arg("--version")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_else(|| "rustc unknown".into());
    println!("cargo:rustc-env=VOXEL_RUSTC={version}");

    let profile = std::env::var("PROFILE").expect("cargo sets PROFILE");
    println!("cargo:rustc-env=VOXEL_PROFILE={profile}");
}
