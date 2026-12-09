//! What a run's record names of the engine and of the machine the run runs on
//! (`contracts::EngineRecord`, `contracts::InfrastructureRecord`): the build of the engine, read
//! when it was compiled (`build.rs`), and the host and its CUDA devices, read where the run runs.

#[cfg(test)]
mod git;
mod host;

use contracts::{DeviceRecord, EngineRecord, InfrastructureRecord};

use crate::CudaDevice;

/// The engine as it was built: its version, the git commit and dirty state of its source
/// (`None` outside a git checkout), its build profile and its Rust compiler. The engine is always
/// built with CUDA: it loads the driver and NVRTC at run time, where they are.
pub fn engine_record() -> EngineRecord {
    let commit = Some(env!("VOXEL_COMMIT")).filter(|c| !c.is_empty());
    let dirty = match env!("VOXEL_DIRTY") {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    };
    EngineRecord {
        version: env!("CARGO_PKG_VERSION").to_string(),
        commit: commit.map(str::to_string),
        dirty,
        profile: env!("VOXEL_PROFILE").to_string(),
        rustc: env!("VOXEL_RUSTC").to_string(),
        cuda: true,
    }
}

/// The machine a run runs on: the host's name, operating system, kernel, CPU, cores and memory,
/// and the CUDA devices `devices` of the run (none for a run on the CPU). What cannot be read is
/// `"unknown"`, or 0, never an error: a record that misses a fact of the machine still records
/// the run.
pub fn infrastructure(devices: &[&CudaDevice]) -> InfrastructureRecord {
    let host = host::Host::read();
    InfrastructureRecord {
        host: host.name,
        os: host.os,
        kernel: host.kernel,
        cpu: host.cpu,
        cores: host.cores,
        memory_bytes: host.memory_bytes,
        devices: devices.iter().map(|device| device_record(device)).collect(),
    }
}

/// The record of `device`: its ordinal, name, compute capability and memory, and the versions of
/// the CUDA driver, runtime and NVRTC ([`CudaDevice::versions`]).
fn device_record(device: &CudaDevice) -> DeviceRecord {
    let (major, minor) = device.compute_capability();
    let (driver, cuda_runtime, nvrtc) = device.versions();
    DeviceRecord {
        index: device.ordinal(),
        name: device.name().to_string(),
        compute_capability: [major, minor],
        memory_bytes: device.total_memory(),
        driver,
        cuda_runtime,
        nvrtc,
    }
}
