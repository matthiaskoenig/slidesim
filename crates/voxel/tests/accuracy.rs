//! The accuracy of the implicit sweep and its default step: its error falls at first order in
//! the step; at the default step ([`DEFAULT_DT`]) its time error against a run at a 16th of the
//! step stays within its gate and its amounts at 1000 um stay pinned; at 400 um the default step
//! meets every gate of the design ([`Gates::LIMITS`]) against the frozen explicit extracts.
//! Today's trees mode, the pieces swept as cells, is frozen on three cases before the delay trees
//! replace it ([`common::trees_pde`]).

use std::time::Instant;

use rayon::ThreadPoolBuilder;

mod common;

use common::reference::{
    CANDIDATES, Case, DEFAULT_DT, END_S, Extract, Gates, OUTPUTS, Perfused, compare, outputs_to,
    peaks, significant_regions,
};
use common::trees_pde::{PDE_CASES, PDE_THREADS, PdeExtract};

/// The CPU threads of the tests of the CI: the sweep at 1000 um runs no faster on more (Task 3,
/// one step of set 10 trees 16.3 ms on one thread, 6.6 ms on four, 7.6 ms on eight).
const CI_THREADS: usize = 4;

/// The CPU threads of each pair of a case and a step of the test at 400 um, 16 pairs at once
/// (hu-gpu, `taskset -c 0-31`): the sweep at 400 um runs little faster on more (on hu-gpu, one
/// step of set 10 trees about 650 ms on one thread, 400 ms on two, 260 ms on eight).
const JOB_THREADS: usize = 2;

/// The end of the runs of the time error at 1000 um in s, against the run at a 16th of the step:
/// the bolus of 20 s, its washout, and the front of the infusion. Shorter than the 300 s of the
/// runs against the frozen extracts, to keep the test of the CI within about 2 min.
const TIME_END_1000_S: f64 = 60.0;

/// The end of the runs of the time error at 400 um in s ([`TIME_END_1000_S`]).
const TIME_END_400_S: f64 = 60.0;

/// The gate of the time error of a mode's bolus at 1000 um at the default step, against the run
/// at a 16th of the step to [`TIME_END_1000_S`]: its value measured with the implicit diffusion
/// (2026-12-11, docs/methods/voxel/transport.md) plus 10 %, the trees' 1.6715 % and the beads'
/// 1.8056 % (the explicit diffusion's 1.6715 % and 1.8055 %).
fn time_gate_1000(case: &Case) -> f64 {
    match case.mode {
        "trees" => 0.0184,
        "beads" => 0.0199,
        mode => panic!("no time gate of the mode {mode}"),
    }
}

/// The gate of the time error of a case at 400 um at the default step, against the run at a 16th
/// of the step to [`TIME_END_400_S`], within the design's limit ([`Gates::LIMITS`]): its value
/// measured with the implicit diffusion (2026-12-11, docs/methods/voxel/transport.md) plus 10 %,
/// the trees' bolus 2.257 % and infusion 1.947 %, the beads' 1.441 % and 0.744 % (the explicit
/// diffusion's the same to the fourth digit).
fn time_gate_400(case: &Case) -> f64 {
    match (case.mode, case.bolus) {
        ("trees", true) => 0.0248,
        ("trees", false) => 0.0214,
        ("beads", true) => 0.0159,
        ("beads", false) => 0.0082,
        (mode, _) => panic!("no time gate of the mode {mode}"),
    }
}

/// `f` on a rayon pool of `threads` threads.
fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(f)
}

/// `e(dt) = max_r sum_t |a_r(t) - a_ref_r(t)| / P_r` of `run` against `reference` over every
/// second, over the regions whose reference peak `P_r` is at least 1e-3 of the largest.
fn front_error(run: &Extract, reference: &Extract) -> f64 {
    assert_eq!(run.times, reference.times, "the times");
    let peaks = peaks(reference);
    (significant_regions(&peaks).into_iter())
        .map(|r| {
            let (a, a_ref) = (&run.amounts[r], &reference.amounts[r]);
            let sum: f64 = a.iter().zip(a_ref).map(|(x, y)| (x - y).abs()).sum();
            sum / peaks[r]
        })
        .fold(0.0, f64::max)
}

/// The front errors ([`front_error`]) of `perfused`'s bolus to `end` s at `steps` against one
/// fine reference at `fine_dt`, and the orders between successive steps, asserted to be
/// 1.0 +- 0.15: first-order upwind backward Euler halves its error with the step.
fn assert_first_order(what: &str, perfused: &Perfused, end: f64, steps: &[f64], fine_dt: f64) {
    let errors: Vec<f64> = on_threads(CI_THREADS, || {
        let reference = perfused.run(fine_dt, end);
        (steps.iter())
            .map(|&dt| front_error(&perfused.run(dt, end), &reference))
            .collect()
    });
    let orders: Vec<f64> = errors.windows(2).map(|e| (e[0] / e[1]).log2()).collect();
    let shown: Vec<String> = errors.iter().map(|e| format!("{e:.4e}")).collect();
    eprintln!("{what}: e(dt) against {fine_dt} s at {steps:?} s: {shown:?}, orders {orders:.3?}");
    for (k, order) in orders.iter().enumerate() {
        assert!(
            (0.85..=1.15).contains(order),
            "{what}: the order from {} s to {} s is {order:.3}, not 1.0 +- 0.15 (errors {shown:?})",
            steps[k],
            steps[k + 1]
        );
    }
}

#[test]
fn the_front_error_halves_with_the_step() {
    // Set 10 trees at 1000 um with the bolus to 60 s. On the perfusion the design measured the
    // order on, before the calibration: the steps 1, 0.5 and 0.25 s against 1 / 64 s (the design:
    // order 1.0 +- 0.15).
    let case = Case::named("set10_trees_1000um_bolus");
    let end = 60.0;
    let recorded = on_threads(CI_THREADS, || Perfused::recorded(&case));
    assert_first_order(
        "set 10 trees, recorded perfusion",
        &recorded,
        end,
        &[1.0, 0.5, 0.25],
        1.0 / 64.0,
    );
    // On the shipped, calibrated study, whose slower flow is not yet asymptotic at 1 s (orders
    // 0.84 and 0.93 from 1 s): the steps 0.5, 0.25 and 0.125 s against 1 / 128 s, the same
    // ratios (orders 0.90 and 0.97).
    let shipped = on_threads(CI_THREADS, || Perfused::new(&case));
    assert_first_order(
        "set 10 trees, shipped study",
        &shipped,
        end,
        &[0.5, 0.25, 0.125],
        1.0 / 128.0,
    );
}

/// Asserts that the amounts of `run` equal those of `pin` to 1e-12 relative, at the same times
/// and regions.
fn assert_pinned(run: &Extract, pin: &Extract) {
    let name = &run.case;
    assert_eq!(pin.scheme, run.scheme, "{name}: the scheme of the pin");
    assert_eq!(pin.dt_s, run.dt_s, "{name}: the step of the pin");
    assert_eq!(pin.times, run.times, "{name}: the times");
    assert_eq!(pin.regions, run.regions, "{name}: the regions");
    for (r, region) in run.regions.iter().enumerate() {
        for (k, t) in run.times.iter().enumerate() {
            let (a, b) = (run.amounts[r][k], pin.amounts[r][k]);
            assert!(
                (a - b).abs() <= 1e-12 * b.abs(),
                "{name}, {region} at {t} s: {a:e}, pinned {b:e}"
            );
        }
    }
}

#[test]
fn the_default_step_keeps_its_time_error_and_its_pinned_amounts_at_1000_um() {
    // The four cases at 1000 um with the shipped studies at the default step to 300 s, their
    // amounts pinned to 1e-12 relative against the sweep's extracts (testdata/voxels/sweep, written
    // by write_the_sweep_extracts_at_the_default_step). The time error against the run at a 16th of
    // the step to TIME_END_1000_S within its mode's gate (`time_gate_1000`, the measured value plus
    // 10 %) on the bolus of each mode, the largest of its mode at 1000 um (trees 1.67 %, beads
    // 1.81 %; the infusions 1.61 % and 0.68 %): the runs at a 16th of all four would take the test
    // past 2 min. The agreement with the frozen explicit extracts, which no gate holds at 1000 um,
    // is the ignored test's below, so that this one runs only what it asserts.
    let cases = Case::ALL.into_iter().filter(|c| c.voxel_um == 1000.0);
    for case in cases {
        let name = case.name();
        let start = Instant::now();
        let (run, fine) = on_threads(CI_THREADS, || {
            let perfused = Perfused::new(&case);
            let run = perfused.run(DEFAULT_DT, END_S);
            let fine = (case.bolus).then(|| perfused.run(DEFAULT_DT / 16.0, TIME_END_1000_S));
            (run, fine)
        });
        let time = fine.map(|fine| {
            compare(
                &run.until(TIME_END_1000_S),
                &fine,
                &outputs_to(TIME_END_1000_S),
            )
        });
        let time_text = time.map_or("not measured".into(), |t| {
            format!("{:.3} %", 100.0 * t.amounts)
        });
        eprintln!(
            "{name} at {DEFAULT_DT} s: time {time_text} ({:.1} s)",
            start.elapsed().as_secs_f64()
        );
        if let Some(time) = time {
            let gate = time_gate_1000(&case);
            assert!(
                time.amounts <= gate,
                "{name}: the time error {:.3e} at {DEFAULT_DT} s against {} s to {TIME_END_1000_S} \
                 s, above its gate {gate:e}",
                time.amounts,
                DEFAULT_DT / 16.0
            );
        }
        assert_pinned(&run, &Extract::load(Extract::sweep_path(&case)));
    }
}

#[test]
#[ignore = "a record, no gate: about a minute on 4 threads"]
fn the_agreement_with_the_frozen_extracts_at_1000_um() {
    // The four cases at 1000 um at the default step to 300 s against the frozen explicit
    // extracts, from runs on the perfusion they were recorded with (Perfused::recorded): printed
    // for the record (docs/methods/voxel/transport.md, the default step), not gated, as
    // first-order upwind on the coarse grid is above the design's gates of 400 um.
    for case in Case::ALL.into_iter().filter(|c| c.voxel_um == 1000.0) {
        let recorded = on_threads(CI_THREADS, || {
            Perfused::recorded(&case).run(DEFAULT_DT, END_S)
        });
        let agreement = compare(&recorded, &Extract::load(Extract::path(&case)), &OUTPUTS);
        eprintln!(
            "{} at {DEFAULT_DT} s against the frozen extract: amounts {:.3} %, arrival {:.3} s, \
             peak {:.3} %",
            case.name(),
            100.0 * agreement.amounts,
            agreement.arrival_s,
            100.0 * agreement.peak,
        );
    }
}

/// The gates of a row of the table: the time error, the amounts and the peak in %, the arrival
/// in s.
fn row(gates: &Gates) -> String {
    format!(
        "time {:.3} %, amounts {:.3} %, arrival {:.3} s, peak {:.3} %",
        100.0 * gates.time,
        100.0 * gates.amounts,
        gates.arrival_s,
        100.0 * gates.peak
    )
}

#[test]
#[ignore = "heavy: hu-gpu CPU"]
fn the_default_step_meets_the_accuracy_gates_at_400_um() {
    // Each candidate step on each case at 400 um: the time error against the run at a 16th of the
    // step to TIME_END_400_S, and the agreement with the frozen explicit extract to 300 s. Prints
    // the table; the default step meets every gate on every case, and its time error its case's
    // gate (`time_gate_400`, the measured value plus 10 %). The 16 pairs of a case and a
    // step run at once, each on JOB_THREADS threads. On hu-gpu, with cargo test rather than
    // nextest, whose default profile ends a test after 10 min:
    //
    //   nice -n 10 taskset -c 0-31 cargo test -p voxel --release --test accuracy -- --ignored \
    //     --exact the_default_step_meets_the_accuracy_gates_at_400_um --nocapture
    let start = Instant::now();
    let cases: Vec<Case> = (Case::ALL.into_iter())
        .filter(|c| c.voxel_um == 400.0)
        .collect();
    let perfused: Vec<Perfused> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (cases.iter())
            .map(|case| scope.spawn(|| on_threads(1, || Perfused::recorded(case))))
            .collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    });
    eprintln!("setup {:.1} s", start.elapsed().as_secs_f64());
    let table: Vec<(f64, Case, Gates, String)> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (perfused.iter())
            .flat_map(|perfused| CANDIDATES.map(|dt| (perfused, dt)))
            .map(|(perfused, dt)| {
                scope.spawn(move || {
                    let name = perfused.case.name();
                    let frozen = Extract::load(Extract::path(&perfused.case));
                    let start = Instant::now();
                    let run = on_threads(JOB_THREADS, || perfused.run(dt, END_S));
                    let wall_run = start.elapsed().as_secs_f64();
                    let fine = on_threads(JOB_THREADS, || perfused.run(dt / 16.0, TIME_END_400_S));
                    let wall_fine = start.elapsed().as_secs_f64() - wall_run;
                    let outputs = outputs_to(TIME_END_400_S);
                    let time = compare(&run.until(TIME_END_400_S), &fine, &outputs);
                    let gates = Gates::of(&time, &compare(&run, &frozen, &OUTPUTS));
                    let line = format!(
                        "{name} at {dt} s: {}, misses {:?} (run {wall_run:.0} s, fine {wall_fine:.0} \
                         s)",
                        row(&gates),
                        gates.misses()
                    );
                    eprintln!("{line}");
                    (dt, perfused.case, gates, line)
                })
            })
            .collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    });
    eprintln!(
        "\nthe table at 400 um ({:.0} s):",
        start.elapsed().as_secs_f64()
    );
    for (_, _, _, line) in &table {
        eprintln!("{line}");
    }
    for (dt, case, gates, _) in &table {
        if *dt == DEFAULT_DT {
            let name = case.name();
            assert!(
                gates.misses().is_empty(),
                "{name}: the default step {DEFAULT_DT} s misses {:?}: {}",
                gates.misses(),
                row(gates)
            );
            let gate = time_gate_400(case);
            assert!(
                gates.time <= gate,
                "{name}: the time error {:.4} % at the default step is above its gate {:.4} %",
                100.0 * gates.time,
                100.0 * gate
            );
        }
    }
    assert!(
        (table.iter()).any(|(dt, ..)| *dt == DEFAULT_DT),
        "the default step is a candidate"
    );
}

#[test]
#[ignore = "writes testdata: run with VOXSTRATA_WRITE_SWEEP=1"]
fn write_the_sweep_extracts_at_the_default_step() {
    // The pins of the_default_step_keeps_its_time_error_and_its_pinned_amounts_at_1000_um: the
    // four cases at 1000 um at the default step to 300 s, their amounts to 17 digits (their bits),
    // in a checkout of the commit they name:
    //
    //   VOXSTRATA_WRITE_SWEEP=1 cargo nextest run -p voxel --test accuracy --run-ignored only \
    //     -E 'test(=write_the_sweep_extracts_at_the_default_step)' --no-capture
    if std::env::var("VOXSTRATA_WRITE_SWEEP").as_deref() != Ok("1") {
        eprintln!("SKIP: VOXSTRATA_WRITE_SWEEP is not 1");
        return;
    }
    let commit = common::reference::clean_commit();
    let cases = Case::ALL.into_iter().filter(|c| c.voxel_um == 1000.0);
    for case in cases {
        let mut run = on_threads(CI_THREADS, || Perfused::new(&case).run(DEFAULT_DT, END_S));
        run.commit = commit.clone();
        let path = Extract::sweep_path(&case);
        run.write_to_digits(&path, 17);
        eprintln!("{}: {}", case.name(), path.display());
    }
}

#[test]
#[ignore = "writes testdata: run with VOXSTRATA_WRITE_TREES_PDE=1"]
fn write_the_tree_pde_extracts() {
    // Today's trees mode (the pieces swept as cells) on the three cases of
    // common::trees_pde::PDE_CASES, written once before the delay trees replace it, in a checkout
    // of the commit they name, set 1000 from outside the repository:
    //
    //   VOXSTRATA_WRITE_TREES_PDE=1 VOXSTRATA_VESSELS_1000=.../Rectangle_quad_1000 \
    //     cargo nextest run -p voxel --test accuracy --run-ignored only \
    //     -E 'test(=write_the_tree_pde_extracts)' --no-capture
    if std::env::var("VOXSTRATA_WRITE_TREES_PDE").as_deref() != Ok("1") {
        eprintln!("SKIP: VOXSTRATA_WRITE_TREES_PDE is not 1");
        return;
    }
    let commit = common::reference::clean_commit();
    for case in PDE_CASES {
        let start = Instant::now();
        let mut extract = on_threads(PDE_THREADS, || case.run());
        extract.commit = commit.clone();
        let path = case.path();
        extract.write(&path);
        eprintln!(
            "{}: {} ({:.1} s)",
            case.name,
            path.display(),
            start.elapsed().as_secs_f64()
        );
    }
}

#[test]
fn the_tree_pde_extracts_cover_their_times() {
    // The frozen extracts of today's trees mode: every second from 0 to the case's end (the
    // infusions' 301 times to 300 s, the bolus's 61 to 60 s), every amount finite, the commit
    // and the step they were written at named.
    for case in PDE_CASES {
        let extract = PdeExtract::load(case.path());
        let name = case.name;
        assert_eq!(extract.case, name);
        assert_eq!(extract.commit.len(), 40, "{name}: the commit");
        assert_eq!(extract.dt_s, DEFAULT_DT, "{name}: the step");
        let times: Vec<f64> = (0..=case.end_s as u32).map(f64::from).collect();
        assert_eq!(extract.t, times, "{name}: the times");
        assert_eq!(
            extract.t.len(),
            [301, 61][usize::from(case.bolus)],
            "{name}"
        );
        for (what, series) in [
            ("tissue", &extract.tissue),
            ("lumen", &extract.lumen),
            ("v_out", &extract.v_out),
        ] {
            assert_eq!(series.len(), times.len(), "{name}: {what}");
            assert!(
                series.iter().all(|x| x.is_finite()),
                "{name}: {what} not finite"
            );
        }
    }
}
