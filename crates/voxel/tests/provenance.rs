//! What a run's record names of the engine and of the machine it ran on
//! ([`voxel::provenance`]): the build of the engine, and the host of a run on the CPU.

use voxel::provenance::{engine_record, infrastructure};

#[test]
fn the_engine_record_names_this_build() {
    let engine = engine_record();
    eprintln!("{engine:?}");
    assert_eq!(engine.version, env!("CARGO_PKG_VERSION"));
    if let Some(commit) = &engine.commit {
        assert_eq!(commit.len(), 40, "{commit}");
        assert!(
            commit
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "{commit}"
        );
    } else {
        assert_eq!(engine.dirty, None, "no commit, no dirty state");
    }
    assert!(
        ["debug", "release"].contains(&engine.profile.as_str()),
        "{}",
        engine.profile
    );
    assert!(engine.rustc.starts_with("rustc "), "{}", engine.rustc);
    assert!(engine.cuda);
}

#[test]
fn the_infrastructure_of_a_cpu_run_has_no_devices() {
    let machine = infrastructure(&[]);
    eprintln!("{machine:?}");
    assert!(!machine.host.is_empty());
    assert!(!machine.os.is_empty());
    assert!(!machine.kernel.is_empty());
    assert!(!machine.cpu.is_empty());
    assert!(machine.cores >= 1, "{}", machine.cores);
    assert!(machine.memory_bytes > 0, "{}", machine.memory_bytes);
    assert!(machine.devices.is_empty());
}
