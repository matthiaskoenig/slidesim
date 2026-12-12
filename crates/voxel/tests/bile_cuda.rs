//! The bile's pressure solve and the blood's with the sink of the secreted water, and the
//! transport of a field of the bile phase, on a CUDA device against the CPU reference in double
//! precision.
//!
//! Each test needs a CUDA device: without one it prints `SKIP: no CUDA device` and passes, and
//! fails where `VOXSTRATA_REQUIRE_CUDA=1` ([`voxel::testing::cuda_or_skip`]).

use contracts::{Precision, VoxelOptions};
use voxel::Device;
use voxel::testing::{self, cuda_or_skip};
use voxel::transport::{Transport, TransportPlan};

mod common;

use common::assert_matches;
use common::bile::{ONE, bile_field, on_threads, set_10_bile, set_10_phases, solve};
use common::sweep::{on_cuda, results};

#[test]
fn the_bile_solve_on_the_gpu_in_double_matches_the_cpu() {
    let Some(dev) = cuda_or_skip() else { return };
    let (_, _, bile, _) = set_10_bile(1000.0);
    let phases = set_10_phases(1000.0, bile.secretion_per_s);
    let what = "the bile of set 10 at 1000 um, double";
    let cpu = solve(
        &format!("{what}, CPU"),
        &phases.bile,
        &ONE,
        Precision::Double,
    );
    let gpu = Device::Cuda(dev);
    let on_gpu = solve(
        &format!("{what}, GPU"),
        &phases.bile,
        &gpu,
        Precision::Double,
    );
    assert_matches(&on_gpu, &cpu, 1e-10, what);
    assert!(on_gpu.volume_source.is_some());
    assert_eq!(on_gpu.volume_source, cpu.volume_source);
}

#[test]
fn the_blood_solve_with_its_sink_on_the_gpu_matches_the_cpu() {
    let Some(dev) = cuda_or_skip() else { return };
    let (_, _, bile, _) = set_10_bile(1000.0);
    let phases = set_10_phases(1000.0, bile.secretion_per_s);
    let what = "the blood of set 10 at 1000 um with its sink, double";
    let cpu = solve(
        &format!("{what}, CPU"),
        &phases.blood,
        &ONE,
        Precision::Double,
    );
    let gpu = Device::Cuda(dev);
    let on_gpu = solve(
        &format!("{what}, GPU"),
        &phases.blood,
        &gpu,
        Precision::Double,
    );
    assert_matches(&on_gpu, &cpu, 1e-10, what);
    assert!(on_gpu.volume_source.is_some());
    assert_eq!(on_gpu.volume_source, cpu.volume_source);
}

#[test]
fn the_device_imbalance_with_the_secretion_equals_the_host_imbalance() {
    // At the CPU's solution of each phase, the imbalance (the volume source's total among the
    // flows across the boundary) and the magnitudes `S` the GPU's check takes have the bits of
    // the CPU's.
    let Some(dev) = cuda_or_skip() else { return };
    let (_, _, bile, _) = set_10_bile(1000.0);
    let phases = set_10_phases(1000.0, bile.secretion_per_s);
    for (what, problem) in [("blood", &phases.blood), ("bile", &phases.bile)] {
        let cpu = solve(what, problem, &ONE, Precision::Double);
        let host = on_threads(1, || testing::perfusion_check(problem, &cpu, None)).unwrap();
        let device = testing::perfusion_check(problem, &cpu, Some(&dev)).unwrap();
        eprintln!("{what}: host {host:?}, device {device:?}");
        assert!(host.0 > 0.0 && host.1 > 0.0, "{what}: {host:?}");
        assert_eq!(
            [host.0.to_bits(), host.1.to_bits()],
            [device.0.to_bits(), device.1.to_bits()],
            "{what}: host {host:?}, device {device:?}"
        );
    }
}

#[test]
fn gpu_double_bile_field_equals_the_cpu_bit_for_bit() {
    // The bile field at 1 mM over the bile's flows of set 10 at 1000 um, 60 steps of 1 s in
    // double, on the device's flows built from the bile's solve and on the CPU: the state, the
    // amounts and the boundary's totals bit for bit, the excreted amount above 0.
    let Some(dev) = cuda_or_skip() else { return };
    let (_, _, bile, _) = set_10_bile(1000.0);
    let phases = set_10_phases(1000.0, bile.secretion_per_s);
    let flow = solve("bile", &phases.bile, &ONE, Precision::Double);
    let (field, options, dt) = (bile_field(1.0), VoxelOptions::default(), 1.0);
    let plan = on_threads(1, || {
        TransportPlan::new(&phases.bile, &flow, &field, &options).and_then(|p| p.with_step(dt))
    })
    .unwrap();
    let mut cpu = Transport::new(plan, 1).unwrap();
    let mut gpu = on_cuda(
        &phases.bile,
        &flow,
        &field,
        &options,
        dt,
        &dev,
        Precision::Double,
    );
    for k in 1..=60 {
        let t = f64::from(k) * dt;
        cpu.advance(t).unwrap();
        gpu.advance(t).unwrap();
    }
    assert_eq!(gpu.boundaries(), cpu.boundaries());
    assert!(cpu.boundary().unwrap().outflow[0] > 0.0);
    assert!(results(&gpu) == results(&cpu), "the device's bits differ");
}
