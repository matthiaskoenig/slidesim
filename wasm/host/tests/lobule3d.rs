//! A 3D lobule in the browser build: `slidesim.wasm` in wasmtime ([`slidesim_host::run`]) meshes
//! the small 3D lobule scene (Mmg in wasm32) and then stops at the solvers, which are 2D only.
//! The artifacts are those of `scripts/wasm/build.sh`, as for `agreement.rs`.

mod common;

use common::{Artifacts, read_json, root};
use serde_json::json;

/// `create` with the tracer study of the small 3D lobule scene and the scene: an error, which
/// is the solver's, so the scene was meshed in wasm.
#[test]
fn lobule_3d_meshes_in_wasm_then_stops_at_the_solver() {
    let a = Artifacts::load();
    let dir = root().join("testdata/studies/lobules3d");
    let inputs = json!({
        "scene": read_json(&dir.join("small.scene.json")),
        "study": read_json(&dir.join("small.study.json")),
    });
    let e = a.run_wasm(&inputs, None).unwrap_err();
    let message = format!("{e:#}");
    assert!(
        message.contains("meshes of dimension 3 (only dimension 2 is supported)"),
        "{message}"
    );
}
