//! Bindings of Mmg's 3D library and the shim, against the PETSc installation in `PETSC_DIR`
//! (`deps/install/<config>/env.sh` sets it), whose `include/mmg` has Mmg's headers.
//!
//! No library is linked here: `petsc-sys` links PETSc, which carries Mmg (natively `libpetsc.so`
//! exports Mmg's symbols, in wasm32-wasip1 PETSc's static link line has `-lmmg`).
//!
//! bindgen uses wasi-sdk's libclang and its resource directory, as petsc-sys does
//! (`crates/petsc-sys/wasi_sdk.rs`); for wasm32-wasip1 bindgen parses the headers and wasi-sdk's
//! clang compiles the shim for the target with its sysroot ([`wasi_sdk::wasi_c_flags`]), bindgen
//! with `-fvisibility=default` (clang defaults to hidden visibility for wasm, and bindgen skips
//! hidden declarations).

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "../petsc-sys/wasi_sdk.rs"]
mod wasi_sdk;

/// C flags of every C file in voxstrata (reproducible floating point on every target).
const C_FLAGS: [&str; 2] = ["-ffp-contract=off", "-fno-fast-math"];

fn run(cmd: &str, args: &[&str]) -> String {
    let out = Command::new(cmd)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("cannot run {cmd}: {e}"));
    assert!(
        out.status.success(),
        "{cmd} {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8 output")
}

/// `shim.c`: the variadic calls of Mmg with a fixed argument list.
fn compile_shim(include_dir: &Path, wasi_sdk: Option<&Path>) {
    println!("cargo:rerun-if-changed=shim.c");
    let mut build = cc::Build::new();
    if let Some(sdk) = wasi_sdk {
        build
            .compiler(wasi_sdk::clang(sdk))
            .archiver(wasi_sdk::archiver(sdk));
        for flag in wasi_sdk::wasi_c_flags(sdk) {
            build.flag(flag);
        }
    }
    build
        .file("shim.c")
        .include(include_dir)
        .opt_level(3)
        .define("NDEBUG", None)
        .warnings(true);
    for flag in C_FLAGS {
        build.flag(flag);
    }
    build.compile("mmg_sys_shim");
}

fn generate_bindings(target: &str, sdk: &Path, include_dir: &Path, wasm: bool) {
    // SAFETY: the build script is single threaded; clang-sys reads it when loading libclang.
    unsafe { env::set_var("LIBCLANG_PATH", sdk.join("lib")) };
    let clang = sdk.join("bin/clang");
    let resource_dir = run(clang.to_str().unwrap(), &["-print-resource-dir"]);
    let mut clang_args = vec![format!("-resource-dir={}", resource_dir.trim())];
    if wasm {
        clang_args.extend(wasi_sdk::wasi_c_flags(sdk));
        clang_args.push("-fvisibility=default".to_string());
    } else {
        // wasi-sdk's libclang defaults to target wasm32-wasip1 and the wasi sysroot (bindgen
        // only passes --target when cross compiling).
        clang_args.extend([format!("--target={target}"), "--sysroot=/".to_string()]);
    }
    clang_args.push(format!("-I{}", include_dir.display()));

    let bindings = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_args(&clang_args)
        // Mmg's 3D API (`MMG3D_*`), its types and constants (`MMG5_*`, `MG_*`), and the shim with
        // `mmg_sys_int` (`MMG5_int`).
        .allowlist_function("MMG3D_.*")
        .allowlist_function("MMG5_.*")
        .allowlist_type("MMG3D_.*")
        .allowlist_type("MMG5_.*")
        .allowlist_var("MMG3D_.*")
        .allowlist_var("MMG5_.*")
        .allowlist_var("MG_.*")
        .allowlist_function("mmg_sys_.*")
        .allowlist_type("mmg_sys_.*")
        .prepend_enum_name(false)
        .layout_tests(false)
        .generate_comments(false)
        .merge_extern_blocks(true)
        .rust_edition(bindgen::RustEdition::Edition2024)
        .generate()
        .expect("bindgen failed");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("bindings.rs");
    bindings.write_to_file(out).expect("cannot write bindings");
}

fn main() {
    for var in ["PETSC_DIR", "WASI_SDK_PATH"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=wrapper.h");

    let target = env::var("TARGET").unwrap();
    let wasm = target == wasi_sdk::WASI_TARGET;
    assert!(
        wasm || !target.starts_with("wasm32"),
        "mmg-sys: target {target} is not supported; of wasm targets {} is (see build.rs)",
        wasi_sdk::WASI_TARGET
    );
    let petsc_dir = PathBuf::from(
        env::var("PETSC_DIR").expect("PETSC_DIR unset: source deps/install/<config>/env.sh"),
    );
    let sdk = wasi_sdk::locate(env::var_os(wasi_sdk::VAR), env::var_os("HOME"))
        .unwrap_or_else(|e| panic!("{e}"));

    let include_dir = petsc_dir.join("include");
    let header = include_dir.join("mmg/mmg3d/libmmg3d.h");
    assert!(
        header.is_file(),
        "mmg-sys: no {} (PETSc built without Mmg? see scripts/deps/build-native.sh)",
        header.display()
    );
    // Mmg's headers (libmmg3d.h and those it includes): a rebuilt Mmg regenerates the bindings
    // (Cargo scans a directory for a change of any file in it).
    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("mmg").display()
    );
    compile_shim(&include_dir, wasm.then_some(sdk.as_path()));
    generate_bindings(&target, &sdk, &include_dir, wasm);
}
