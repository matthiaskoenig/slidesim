//! A 3D lobule in the browser build: `slidesim.wasm` in wasmtime ([`slidesim_host::run`]) refuses
//! a 3D scene before it meshes it, since its result (`result/1`) holds triangles: the browser
//! shows 2D runs only.
//! The artifacts are those of `scripts/wasm/build.sh`, as for `agreement.rs`.

mod common;

use common::{Artifacts, read_json, root};
use serde_json::json;

/// `create` with the tracer study of the small 3D lobule scene and the scene: the error of the
/// checks of the inputs, not that of the result layout after the mesh and the flow.
#[test]
fn lobule_3d_is_refused_before_meshing() {
    let a = Artifacts::load();
    let dir = root().join("testdata/studies/lobules3d");
    let inputs = json!({
        "scene": read_json(&dir.join("small.scene.json")),
        "study": read_json(&dir.join("small.study.json")),
    });
    let e = a.run_wasm(&inputs, None).unwrap_err();
    let message = format!("{e:#}");
    assert!(
        message.contains("a 3D scene: the browser build runs 2D scenes only"),
        "{message}"
    );
    assert!(!message.contains("result layout"), "{message}");
}
