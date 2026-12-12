//! What the run information of a store names of the build (`contracts::RunInfo`): the git commit
//! of the source (`VOXSTRATA_COMMIT`, 12 hex digits, `unknown` outside a git checkout or without
//! git) and the version of sbmlsim-core in the workspace's `Cargo.lock` (`SBMLSIM_CORE_VERSION`,
//! the version of its crate `sbmlsim-abi`, `unknown` without it). The commit is read again when
//! the checkout's `HEAD` or its log moves (a commit, a checkout).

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
    let commit = git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    if let Some(dir) = git(&["rev-parse", "--absolute-git-dir"]) {
        for file in ["HEAD", "logs/HEAD"] {
            println!("cargo:rerun-if-changed={dir}/{file}");
        }
    }
    println!("cargo:rustc-env=VOXSTRATA_COMMIT={commit}");

    let lock = manifest.join("../../Cargo.lock");
    println!("cargo:rerun-if-changed={}", lock.display());
    let text = std::fs::read_to_string(&lock).unwrap_or_default();
    let version = text
        .split("[[package]]")
        .find(|block| block.contains("name = \"sbmlsim-abi\""))
        .and_then(|block| {
            block
                .lines()
                .find_map(|line| line.strip_prefix("version = \""))
                .map(|v| v.trim_end_matches('"').to_string())
        })
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=SBMLSIM_CORE_VERSION={version}");
}
