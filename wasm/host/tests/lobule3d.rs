//! A 3D lobule in the browser build: `slidesim.wasm` in wasmtime ([`slidesim_host::run`]) meshes
//! the small 3D lobule scene (Mmg in wasm32), solves the Darcy flow on tetrahedra (the pressure
//! and its conservative flux) and then stops at the result arrays, which hold triangles
//! (`result/1`): the browser shows 2D runs only.
//! The artifacts are those of `scripts/wasm/build.sh`, as for `agreement.rs`.

mod common;

use common::{Artifacts, read_json, root};
use serde_json::json;

/// `create` with the tracer study of the small 3D lobule scene and the scene: an error, which
/// is the result layout's, so the scene was meshed in wasm and its flow solved.
#[test]
fn lobule_3d_runs_in_wasm_then_stops_at_the_result_layout() {
    let a = Artifacts::load();
    let dir = root().join("testdata/studies/lobules3d");
    let inputs = json!({
        "scene": read_json(&dir.join("small.scene.json")),
        "study": read_json(&dir.join("small.study.json")),
    });
    let e = a.run_wasm(&inputs, None).unwrap_err();
    let message = format!("{e:#}");
    assert!(
        message.contains("no result layout for a 3D mesh (result/1 holds triangles)"),
        "{message}"
    );
}
