//! Regenerate `schemas/*.schema.json`: `cargo run -p contracts --example write-schemas`. A schema
//! there which is not generated (of an earlier version of a contract) is removed.
use std::path::Path;

fn main() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas");
    std::fs::create_dir_all(&dir).expect("create schemas dir");
    let schemas = [
        ("scene-1.schema.json", contracts::schema_scene()),
        ("polygons-1.schema.json", contracts::schema_polygons()),
        ("study-1.schema.json", contracts::schema_study()),
        ("result-4.schema.json", contracts::schema_result()),
        ("result-4-run.schema.json", contracts::schema_run()),
        ("summary.schema.json", contracts::schema_summary()),
        ("result-5.schema.json", contracts::schema_result_voxel()),
        ("image-info.schema.json", contracts::schema_image_info()),
        (
            "voxel-summary-2.schema.json",
            contracts::schema_voxel_summary(),
        ),
    ];
    for entry in std::fs::read_dir(&dir).expect("read schemas dir") {
        let path = entry.expect("read schemas dir").path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name.ends_with(".schema.json") && !schemas.iter().any(|(n, _)| *n == name) {
            std::fs::remove_file(&path).expect("remove an earlier schema");
        }
    }
    for (name, schema) in schemas {
        let text = serde_json::to_string_pretty(&schema).expect("serialize") + "\n";
        std::fs::write(dir.join(name), text).expect("write schema");
    }
}
