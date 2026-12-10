//! The sweep of a partition emulated on the CPU: passes of every part until no value read across
//! a cut changes, which settle on the one-card sweep's bits.

mod common;

use common::transport::{plan_at, set_10_flow_at};
use contracts::Precision;
use rayon::ThreadPoolBuilder;
use voxel::partition::emulate::{Change, EmulatedState, PartedSweep, PassScratch, StepPasses};
use voxel::partition::{Axis, Partition, layer_weights};
use voxel::transport::Transport;

/// The steps of 0.25 s each test takes: the first 2 s, while the bolus enters.
const STEPS: usize = 8;

/// The steps of the fast twin in single.
const FEW_STEPS: usize = 3;

/// The study's step in s.
const DT: f64 = 0.25;

/// The partitions of set 10 at 400 um the tests cut: in the trees mode 2 to 5 slabs along x and
/// 3 slabs of 2 blocks along y, with beads 2 and 5 slabs along y.
fn partitions(mode: &str, dims: [usize; 3], weights: impl Fn(Axis) -> Vec<u64>) -> Vec<Partition> {
    let cut =
        |axis, cards, blocks| Partition::new(dims, axis, cards, blocks, &weights(axis)).unwrap();
    if mode == "beads" {
        return vec![cut(Axis::Y, 2, 1), cut(Axis::Y, 5, 1)];
    }
    let mut all: Vec<Partition> = (2..=5).map(|cards| cut(Axis::X, cards, 1)).collect();
    all.push(cut(Axis::Y, 3, 2));
    all
}

#[test]
fn the_parted_sweep_settles_on_the_one_card_bits_in_double() {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    for mode in ["trees", "beads"] {
        let (problem, flow, field) = set_10_flow_at(mode, 400.0);
        let plan = plan_at(&problem, &flow, &field, &Default::default(), DT);
        let dims = problem.grid.dims;
        let parted: Vec<Partition> =
            pool.install(|| partitions(mode, dims, |axis| layer_weights(&problem, axis)));
        pool.install(|| {
            let whole_partition = Partition::whole(dims);
            let whole = PartedSweep::new(&plan, &whole_partition, Precision::Double).unwrap();
            let sweeps: Vec<PartedSweep> = (parted.iter())
                .map(|p| PartedSweep::new(&plan, p, Precision::Double).unwrap())
                .collect();
            let mut state = whole.initial();
            let mut most = vec![0u32; sweeps.len()];
            for k in 0..STEPS {
                let t = k as f64 * DT;
                let (next, one, _) = whole.step(&state, t, DT).unwrap();
                assert_eq!(one.passes, 1, "{mode}: one part, step {k}");
                for (i, sweep) in sweeps.iter().enumerate() {
                    let (cut, passes, _) = sweep.step(&state, t, DT).unwrap();
                    assert!(
                        cut.same_bits(&next),
                        "{mode}: partition {i}, step {k}: not the one card's bits"
                    );
                    most[i] = most[i].max(passes.passes);
                }
                state = next;
            }
            assert!(
                most.iter().all(|&m| m > 1),
                "{mode}: the cuts were crossed: {most:?}"
            );
            // The one-card emulation is the CPU sweep.
            let mut transport = Transport::new(plan.clone(), 4).unwrap();
            transport.advance(STEPS as f64 * DT).unwrap();
            let reference = transport.state().unwrap();
            assert!(
                (reference.iter().zip(&state.u)).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{mode}: the one-card emulation is not the CPU sweep"
            );
        });
    }
}

/// Set 10 with trees at 400 um in single, cut into 3 slabs along x, `steps` steps: the parted
/// emulation settles on the one card's bits, in float values and fixed-point amounts, some step
/// crossing the cuts and some amount carrying a rounding of its value.
fn settles_on_the_one_card_bits_in_single(steps: usize) {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let (problem, flow, field) = set_10_flow_at("trees", 400.0);
    let plan = plan_at(&problem, &flow, &field, &Default::default(), DT);
    let dims = problem.grid.dims;
    let weights = pool.install(|| layer_weights(&problem, Axis::X));
    let partition = Partition::new(dims, Axis::X, 3, 1, &weights).unwrap();
    pool.install(|| {
        let whole_partition = Partition::whole(dims);
        let whole = PartedSweep::new(&plan, &whole_partition, Precision::Single).unwrap();
        let parted = PartedSweep::new(&plan, &partition, Precision::Single).unwrap();
        let mut state: EmulatedState = whole.initial();
        let mut most = 0;
        for k in 0..steps {
            let t = k as f64 * DT;
            let (next, _, _) = whole.step(&state, t, DT).unwrap();
            let (cut, passes, _) = parted.step(&state, t, DT).unwrap();
            assert!(cut.same_bits(&next), "step {k}");
            assert!(next.u.iter().all(|&u| u == u as f32 as f64), "float values");
            most = most.max(passes.passes);
            state = next;
        }
        assert!(most > 1, "the cuts were crossed: {most} passes");
        // The amounts in fixed point carry what the values' rounding to float leaves out: some
        // cell's amount is not the amount of its value.
        let of_values = whole.with_values(state.u.clone());
        assert!(
            state.amount != of_values.amount,
            "an amount carries a rounding of its value"
        );
    });
}

#[test]
fn the_parted_sweep_settles_on_the_one_card_bits_in_single() {
    settles_on_the_one_card_bits_in_single(STEPS);
}

/// The fast twin of the test in single: its first steps, while the bolus enters.
#[test]
fn the_parted_sweep_settles_on_the_one_card_bits_in_single_in_its_first_steps() {
    settles_on_the_one_card_bits_in_single(FEW_STEPS);
}

#[test]
fn the_passes_counted_where_values_differ_are_those_of_the_full_passes() {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let (problem, flow, field) = set_10_flow_at("trees", 400.0);
    let plan = plan_at(&problem, &flow, &field, &Default::default(), DT);
    let dims = problem.grid.dims;
    let weights = |axis| pool.install(|| layer_weights(&problem, axis));
    let cuts = [
        Partition::new(dims, Axis::X, 5, 1, &weights(Axis::X)).unwrap(),
        Partition::new(dims, Axis::Y, 3, 2, &weights(Axis::Y)).unwrap(),
    ];
    pool.install(|| {
        for precision in [Precision::Double, Precision::Single] {
            let whole_partition = Partition::whole(dims);
            let whole = PartedSweep::new(&plan, &whole_partition, precision).unwrap();
            let sweeps: Vec<PartedSweep> = (cuts.iter())
                .map(|p| PartedSweep::new(&plan, p, precision).unwrap())
                .collect();
            let slots = sweeps.iter().map(PartedSweep::slots).max().unwrap();
            let mut scratch = PassScratch::new(slots, plan.order().depth());
            let mut state = whole.initial();
            for k in 0..4 {
                let t = k as f64 * DT;
                // The passes count the sweep's, which the one-card sweep's values decide.
                let (swept, _) = whole.sweep(&state, t, DT).unwrap();
                for (i, sweep) in sweeps.iter().enumerate() {
                    let (_, full, _) = sweep.step(&state, t, DT).unwrap();
                    let counted = sweep.passes(&mut scratch, &state, &swept, t, DT).unwrap();
                    assert_eq!(counted, full, "{precision:?}: partition {i}, step {k}");
                    assert!(full.passes > 1, "{precision:?}: partition {i}, step {k}");
                }
                state = whole.step(&state, t, DT).unwrap().0;
            }
        }
    });
}

#[test]
fn a_tolerance_stops_after_the_first_pass_below_it() {
    let change = |rel: f64| Change { abs: rel, rel };
    let passes = StepPasses {
        passes: 4,
        changes: vec![change(1e-2), change(1e-9), change(1e-12), change(0.0)],
    };
    assert_eq!(passes.within(2f64.powi(-24)), 2);
    assert_eq!(passes.within(1e-13), 4);
    assert_eq!(passes.within(1.0), 1);
}

#[test]
fn an_emulated_step_returns_its_diffusion_and_books_it_nowhere() {
    // The emulated step of set 10 beads at 1000 um with the bolus, in double and in single: a
    // step taken twice from the same state gives the same state, the same diffusion and the same
    // held links' amounts (none booked between them), and its amounts are the step's alone.
    let (problem, flow, field) = common::transport::set_10_flow("beads");
    let case = *(common::reference::Case::ALL.iter())
        .find(|c| c.mode == "beads" && c.voxel_um == 1000.0 && c.bolus)
        .unwrap();
    let plan = plan_at(&problem, &flow, &field, &case.options(), DT);
    let whole = Partition::whole(problem.grid.dims);
    for precision in [Precision::Double, Precision::Single] {
        let sweep = PartedSweep::new(&plan, &whole, precision).unwrap();
        let mut state = sweep.initial();
        for k in 0..4 {
            state = sweep.step(&state, k as f64 * DT, DT).unwrap().0;
        }
        let t = 4.0 * DT;
        let (first, _, diffused) = sweep.step(&state, t, DT).unwrap();
        let (second, _, again) = sweep.step(&state, t, DT).unwrap();
        let diffused = diffused.expect("ged diffuses");
        assert!(first.same_bits(&second), "{precision:?}");
        assert_eq!(Some(&diffused), again.as_ref(), "{precision:?}");
        let moved: f64 = (diffused.totals.inflow.iter())
            .chain(&diffused.totals.outflow)
            .sum();
        assert!(
            moved > 0.0,
            "{precision:?}: the beads' links moved nothing: {diffused:?}"
        );
    }
}
