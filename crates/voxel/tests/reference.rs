//! The frozen reference extracts of the explicit multirate transport (MUSCL faces, Heun's
//! method) under `testdata/voxels/explicit`: their format, and the generator that wrote them
//! while the explicit scheme still ran ([`common::reference`]).

use std::time::Instant;

use contracts::Precision;
use voxel::Device;
use voxel::transport::Transport;

mod common;

use common::reference::{
    CURVE_DT_S, Case, DIGITS, END_S, Extract, Regions, clean_commit, region_amounts, region_names,
};
use common::transport::{balance, plan_at_base_step, set_10_flow_on};

/// The production cases ([`Case::PRODUCTION`]) with a frozen extract: the bolus alone. The
/// infusion's run did not get the device memory it needed on hu-gpu and was dropped (the generator
/// still writes it when SLIDESIM_REFERENCE_CASES names it).
const FROZEN_PRODUCTION: [&str; 1] = ["set10_beads_100um_bolus"];

#[test]
fn the_frozen_extracts_cover_300_s_at_every_second() {
    let times: Vec<f64> = (0..=(END_S / CURVE_DT_S) as u32)
        .map(|k| f64::from(k) * CURVE_DT_S)
        .collect();
    let production = FROZEN_PRODUCTION.map(Case::named);
    for case in Case::ALL.into_iter().chain(production) {
        let path = Extract::path(&case);
        let extract = Extract::load(&path);
        let name = case.name();
        assert_eq!(extract.case, name, "{}", path.display());
        let precision = match case.precision() {
            Precision::Double => "double",
            Precision::Single => "single",
        };
        assert_eq!(extract.precision, precision, "{name}: the precision");
        assert_eq!(extract.times, times, "{name}: the times");
        assert_eq!(
            extract.regions,
            region_names(case.lumen()),
            "{name}: the regions"
        );
        assert_eq!(extract.regions.len(), if case.lumen() { 17 } else { 16 });
        assert_eq!(
            extract.amounts.len(),
            extract.regions.len(),
            "{name}: a row per region"
        );
        assert!(
            extract.base_dt_s > 0.0,
            "{name}: base step {}",
            extract.base_dt_s
        );
        for (region, row) in extract.regions.iter().zip(&extract.amounts) {
            assert_eq!(
                row.len(),
                times.len(),
                "{name}, {region}: an amount per time"
            );
            for (t, a) in times.iter().zip(row) {
                assert!(a.is_finite() && *a >= 0.0, "{name}, {region} at {t} s: {a}");
            }
            if !case.bolus {
                let last = row[row.len() - 1];
                assert!(last > 0.0, "{name}, {region} at {END_S} s: {last}");
            }
        }
    }
}

/// The CPU threads of the generator's runs.
const THREADS: usize = 32;

#[test]
#[ignore = "writes testdata: run on hu-gpu with SLIDESIM_WRITE_REFERENCE=1"]
fn write_the_frozen_explicit_reference_extracts() {
    // The extracts were written with this test on hu-gpu, in a checkout of the commit they name
    // (cargo test rather than nextest, whose default profile ends a test after 10 min):
    //
    //   SLIDESIM_WRITE_REFERENCE=1 SLIDESIM_REFERENCE_DEVICE=cuda CUDA_VISIBLE_DEVICES=2 \
    //     nice -n 10 taskset -c 0-31 cargo test -p voxel --test reference -- --ignored \
    //     --exact write_the_frozen_explicit_reference_extracts --nocapture
    //
    // Each case runs the explicit transport at its base step (TransportPlan::base_dt, the median
    // tissue cell at level 0) from the CPU's perfusion in double, advanced to every second. The run
    // stops at each whole second (Transport::advance): whole base steps, then the rest of the
    // second in one step or, between one and two base steps, in two equal halves; it is no
    // uninterrupted sequence of base steps. Set 10 trees at 400 um (base step 0.03711 s) takes 25
    // base steps and two of 0.03608 s each second, 27 in all. The cases ran at 1000 um on the CPU
    // in double on 32 threads, at 400 um (SLIDESIM_REFERENCE_DEVICE=cuda) on CUDA device 0 in
    // double, which the CPU's would take an hour per case for. On set 10 trees at 400 um with the
    // bolus the GPU's region amounts were within 1.4e-15 of the CPU's, relative, at every second to
    // 10 s. SLIDESIM_REFERENCE_DEVICE=cpu (the default) runs every case on the CPU;
    // SLIDESIM_REFERENCE_CASES (names, comma separated) keeps some cases, SLIDESIM_REFERENCE_END
    // (s) ends the runs early, SLIDESIM_REFERENCE_DIGITS writes more digits (17 keep the bits) and
    // SLIDESIM_REFERENCE_DIR writes elsewhere: the CPU's and the GPU's runs were compared so.
    //
    // The production cases (Case::PRODUCTION, set 10 beads at 100 um) run when
    // SLIDESIM_REFERENCE_CASES names them, on CUDA alone, in single precision (Case::precision:
    // double does not fit 24 GB), their balance to 1e-6; their perfusion on the CPU's 32 threads
    // (the same bits as on one). The bolus was written so, on a free RTX 4090 of hu-gpu (setup 262
    // s, transport 5866 s, 13800 base steps of 0.02213 s on 10 levels, 14.7 GB of the device):
    //
    //   SLIDESIM_WRITE_REFERENCE=1 SLIDESIM_REFERENCE_DEVICE=cuda CUDA_VISIBLE_DEVICES=<free> \
    //     SLIDESIM_REFERENCE_CASES=set10_beads_100um_bolus,set10_beads_100um_infusion \
    //     nice -n 10 taskset -c 0-31 cargo test -p voxel --release --test reference -- --ignored \
    //     --exact write_the_frozen_explicit_reference_extracts --nocapture
    //
    // The infusion, next in the same process, was refused with 10.2 GB free of the 14.7 GB it
    // needed (the bolus' device memory, it seems, not yet given back): run a case per process.
    if std::env::var("SLIDESIM_WRITE_REFERENCE").as_deref() != Ok("1") {
        eprintln!("SKIP: SLIDESIM_WRITE_REFERENCE is not 1");
        return;
    }
    let commit = clean_commit();
    let cuda = match std::env::var("SLIDESIM_REFERENCE_DEVICE").as_deref() {
        Ok("cuda") => Some(voxel::CudaDevice::open(0).unwrap()),
        Ok("cpu") | Err(_) => None,
        Ok(other) => panic!("SLIDESIM_REFERENCE_DEVICE is cpu or cuda, got {other}"),
    };
    let keep: Option<Vec<String>> = std::env::var("SLIDESIM_REFERENCE_CASES")
        .ok()
        .map(|c| c.split(',').map(|n| n.trim().to_string()).collect());
    let dir = std::env::var("SLIDESIM_REFERENCE_DIR").ok();
    let digits: usize =
        std::env::var("SLIDESIM_REFERENCE_DIGITS").map_or(DIGITS, |d| d.parse().unwrap());
    let end: f64 = std::env::var("SLIDESIM_REFERENCE_END").map_or(END_S, |e| e.parse().unwrap());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap();
    for case in Case::ALL.into_iter().chain(Case::PRODUCTION) {
        let name = case.name();
        let production = Case::PRODUCTION.contains(&case);
        let kept = keep.as_ref().map(|k| k.contains(&name));
        if kept == Some(false) || (production && kept.is_none()) {
            continue;
        }
        let precision = case.precision();
        assert!(
            precision == Precision::Double || cuda.is_some(),
            "{name}: single precision on CUDA alone (SLIDESIM_REFERENCE_DEVICE=cuda)"
        );
        let start = Instant::now();
        let threads = if production { THREADS } else { 1 };
        let (problem, flow, field) = set_10_flow_on(case.mode, case.voxel_um, threads);
        assert_eq!(field.initial, 0.0, "{name}: the field at 0 at time 0");
        let plan = pool.install(|| plan_at_base_step(&problem, &flow, &field, &case.options()));
        let regions = Regions::columns(&problem.grid, case.lumen());
        let (base_dt_s, levels) = (plan.dt(), u32::from(plan.levels().max));
        drop(flow);
        let setup = start.elapsed().as_secs_f64();
        let (device, label) = match &cuda {
            Some(dev) if case.voxel_um < 1000.0 => {
                (Device::Cuda(dev.clone()), format!("CUDA {}", dev.name()))
            }
            _ => (
                Device::Cpu { threads: THREADS },
                format!("CPU, {THREADS} threads"),
            ),
        };
        let mut transport = Transport::new(plan, &device, precision).unwrap();
        let steps = (end / CURVE_DT_S) as u32;
        let mut amounts = vec![Vec::new(); regions.names.len()];
        let mut times = Vec::new();
        for k in 0..=steps {
            let t = f64::from(k) * CURVE_DT_S;
            transport.advance(t).unwrap();
            let state = transport.state().unwrap();
            let row = region_amounts(&regions, transport.plan(), &state);
            for (r, a) in amounts.iter_mut().zip(row) {
                r.push(a);
            }
            times.push(t);
        }
        let balance = balance(&transport, 0.0);
        let closes = if precision == Precision::Double {
            1e-12
        } else {
            1e-6
        };
        assert!(balance.abs() <= closes, "{name}: balance {balance:e}");
        let precision = match precision {
            Precision::Double => "double",
            Precision::Single => "single",
        };
        let extract = Extract {
            scheme: "explicit multirate MUSCL, Heun".into(),
            commit: commit.clone(),
            case: name.clone(),
            device: label.clone(),
            precision: precision.into(),
            base_dt_s,
            levels,
            times,
            regions: regions.names.clone(),
            amounts,
        };
        let path = match &dir {
            Some(dir) => std::path::Path::new(dir).join(format!("{name}.json")),
            None => Extract::path(&case),
        };
        extract.write_to_digits(&path, digits);
        eprintln!(
            "{name}: {label} in {precision}, base step {base_dt_s:.4e} s, {levels} levels, {} base \
             steps, setup {setup:.1} s, transport {:.1} s, balance {balance:.2e}: {}",
            transport.steps(),
            start.elapsed().as_secs_f64() - setup,
            path.display()
        );
    }
}
