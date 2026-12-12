//! Ignored CUDA P1 operator benchmark. Run one dimension per process with
//! `VOXSTRATA_BENCH_DIM=2|3 CUDA_VISIBLE_DEVICES=<one GPU>` and the test harness `--nocapture`.
//! The JSON line reports wall times including the final CUDA fence of each batch.

#[path = "../../tests/common/mod.rs"]
mod common;

use std::time::Instant;

use super::*;
use ceed::{Ceed, MemType};
use petsc::{MemoryType, Petsc};
use serde_json::json;

fn fence(vector: &Vector) -> Result<()> {
    vector.with_raw_read(|_, _, location| assert_eq!(location, MemoryType::Cuda))?;
    Ok(())
}

/// The same global P1 application as Transport::mult_global, restricted to the pure Galerkin
/// operator constructed below (zero lumped reaction and backflow, no low-order graph terms).
fn apply_galerkin(op: &Transport, x: &Vector, y: &mut Vector) -> Result<()> {
    let mut work = op.work.borrow_mut();
    let Work {
        x: local_x,
        y: local_y,
    } = &mut *work;
    let dm = &op.shared.dm;
    op.update_context()?;
    local_x.zero()?;
    dm.global_to_local(x, local_x)?;
    local_x.with_raw_read(|src, n, location| {
        assert_eq!(location, MemoryType::Cuda);
        // SAFETY: both libraries use the sole visible CUDA device. Separate PETSc vectors
        // own both arrays through the call and its enclosing device fences.
        unsafe {
            local_y.with_raw_write(|dst, m, location| {
                assert_eq!(location, MemoryType::Cuda);
                op.op
                    .apply_raw_arrays((src, n, MemType::Device), (dst, m, MemType::Device))
            })
        }
    })???;
    y.zero()?;
    dm.local_to_global(local_y, InsertMode::Add, y)?;
    Ok(())
}

#[test]
#[ignore = "CUDA operator benchmark; requires one visible GPU, CUDA PETSc and libCEED"]
fn assembled_vs_matrix_free_p1() -> Result<()> {
    let p = Petsc::init(&[
        "-dm_vec_type",
        "cuda",
        "-dm_mat_type",
        "aijcusparse",
        "-mat_type",
        "aijcusparse",
        "-use_gpu_aware_mpi",
        "0",
    ])?;
    if petsc::cuda_device_count()? != 1 || p.comm().size() != 1 {
        return Err(PdeError::Unsupported(
            "benchmark requires one MPI rank and exactly one visible CUDA device".into(),
        ));
    }
    let dim: usize = std::env::var("VOXSTRATA_BENCH_DIM")
        .unwrap_or_else(|_| "2".into())
        .parse()
        .expect("benchmark dimension 2 or 3");
    let (mesh, level) = match dim {
        2 => (common::unit_square(&p, 7), 7),
        3 => (common::unit_cube(&p, 40, 0), 0),
        _ => panic!("benchmark dimension must be 2 or 3"),
    };
    let ceed = Ceed::new("/gpu/cuda/gen")?;
    let disc = Discretization::new(&mesh, level, &ceed, 1)?;
    let n = disc.num_quadrature_points();
    let mass: Vec<_> = (0..n).map(|i| 0.15 + (i % 5) as f64 / 128.).collect();
    let diffusion: Vec<_> = (0..n).map(|i| 0.5 + (i % 3) as f64 / 16.).collect();
    let data = PointData::isotropic(&disc, &mass, &vec![0.; n], &diffusion).with_velocity(vec![
        [
            1., 0.5, 0.25
        ];
        n
    ]);
    let mut op = Transport::new(&disc, Rc::new(data), Terms::Jacobian)?;
    op.shift = 3.;
    assert!(op.edges.is_none() && op.lumped.iter().all(|&r| r == 0.));
    let mut x = disc.global_vector()?;
    x.with_array_mut(|v| {
        for (i, u) in v.iter_mut().enumerate() {
            *u = (0.25 * i as f64).sin();
        }
    })?;
    fence(&x)?;
    let start = Instant::now();
    let assembled = op.assemble()?;
    assert!(assembled.supports_cuda_coo()?);
    fence(&x)?;
    let assembly_s = start.elapsed().as_secs_f64();
    let mut a = disc.global_vector()?;
    let mut b = a.duplicate()?;
    let mut batch = |matrix_free: bool, repetitions: usize| -> Result<f64> {
        let start = Instant::now();
        if matrix_free {
            for _ in 0..repetitions {
                apply_galerkin(&op, &x, &mut b)?;
            }
            fence(&b)?;
        } else {
            for _ in 0..repetitions {
                assembled.mult(&x, &mut a)?;
            }
            fence(&a)?;
        }
        Ok(start.elapsed().as_secs_f64())
    };
    let first = [batch(false, 1)?, batch(true, 1)?];
    batch(false, 5)?;
    batch(true, 5)?;
    let mut times = [Vec::new(), Vec::new()];
    let repetitions = 50;
    for round in 0..5 {
        for index in [round % 2, (round + 1) % 2] {
            times[index].push(batch(index == 1, repetitions)? / repetitions as f64);
        }
    }
    b.axpy(-1., &a)?;
    let error = b.norm2()? / a.norm2()?;
    let mut medians = times.clone();
    for series in &mut medians {
        series.sort_by(f64::total_cmp);
    }
    println!(
        "{}",
        json!({
            "dimension":dim,"cells":disc.dm().depth_stratum(dim)?.len(),"dofs":x.size()?,
            "ceed_resource":ceed.resource()?,"terms":"Galerkin shifted mass, diffusion and advection",
            "relative_l2":error,"assembly_s":assembly_s,"repetitions":repetitions,
            "assembled":{"first_s":first[0],"warm_seconds_per_apply":times[0],"median_s":medians[0][2]},
            "matrix_free":{"first_s":first[1],"warm_seconds_per_apply":times[1],"median_s":medians[1][2]}
        })
    );
    assert!(error < 1e-11, "relative L2 {error}");
    Ok(())
}
