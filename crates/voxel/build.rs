//! What the engine record of a run names of the build ([`voxel::provenance::engine_record`]):
//! the git commit of the source (`VOXEL_COMMIT`, 40 hex digits), whether the working tree had
//! changes beyond it (`VOXEL_DIRTY`, `true` or `false`), both empty outside a git checkout or
//! without git; the version of the Rust compiler (`VOXEL_RUSTC`, as `rustc --version` gives it)
//! and the build profile (`VOXEL_PROFILE`, `debug` or `release`).
//!
//! The commit is read again when the checkout's `HEAD`, its log or the branch it names moves (a
//! commit, a checkout). The dirty state is the tree's when the script last ran: an edit alone
//! does not run it again, which would rebuild the engine on every build.

use std::path::Path;
use std::process::Command;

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

    let commit = git(&["rev-parse", "--verify", "HEAD"])
        .filter(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()));
    // Untracked files count: a new source file the build compiles is a change beyond the commit.
    let dirty = commit
        .as_ref()
        .and_then(|_| git(&["status", "--porcelain"]))
        .map(|status| !status.is_empty());
    // A worktree keeps its `HEAD` and log in its own git directory, the branches in the common one.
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
