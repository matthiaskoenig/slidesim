//! Helpers of the tests of the browser build: the artifacts of `scripts/wasm/build.sh` and the
//! test data.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use voxstrata_host::{Outputs, run};

/// The repository.
pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The artifacts of `scripts/wasm/build.sh`.
pub struct Artifacts {
    pub voxstrata_wasm: PathBuf,
    pub voxstrata_native: PathBuf,
    /// `voxstrata.wasm` with the export `voxstrata_cells_probe`.
    pub probe_wasm: PathBuf,
    /// The example `cells_probe` of `crates/voxstrata`, natively.
    pub probe_native: PathBuf,
    pub mathlib: PathBuf,
    pub kernels: PathBuf,
}

impl Artifacts {
    pub fn load() -> Artifacts {
        let path = root().join("target/wasm/artifacts.env");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{}: {e}; run scripts/wasm/build.sh", path.display()));
        let values: BTreeMap<&str, &str> = text
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split_once('='))
            .collect();
        let get = |key: &str| PathBuf::from(values.get(key).unwrap_or_else(|| panic!("{key}")));
        Artifacts {
            voxstrata_wasm: get("VOXSTRATA_WASM"),
            voxstrata_native: get("VOXSTRATA_NATIVE"),
            probe_wasm: get("VOXSTRATA_PROBE_WASM"),
            probe_native: get("CELLS_PROBE_NATIVE"),
            mathlib: get("SBMLSIM_MATHLIB"),
            kernels: get("SBMLSIM_KERNELS"),
        }
    }

    /// The kernel of the SPT cell model, its linked species `S_ext` and `P_ext` driven.
    pub fn spt_kernel(&self) -> PathBuf {
        self.kernels.join("spt_liver_cell")
    }

    /// Runs `inputs` in `voxstrata.wasm` with the SPT kernel.
    pub fn run_wasm(&self, inputs: &Value, max_pages: Option<u64>) -> anyhow::Result<Outputs> {
        run(
            &self.voxstrata_wasm,
            &self.spt_kernel(),
            &self.mathlib,
            &inputs.to_string(),
            max_pages,
        )
    }

    /// Runs the native `voxstrata` with `args`, on one process.
    pub fn native(&self, args: &[&Path]) {
        let output = Command::new(&self.voxstrata_native)
            .args(args)
            // OpenMPI's hwloc probes X displays without this.
            .env("HWLOC_COMPONENTS", "-gl")
            .output()
            .expect("the native voxstrata runs");
        assert!(
            output.status.success(),
            "voxstrata {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// The JSON file `path`.
pub fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}
