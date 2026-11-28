//! Tests of the driven coupling of the cells ([`Coupling::Driven`]): the linked species driven
//! along prescribed paths of the blood ([`CellSolver::advance_driven`]), the amounts the cells
//! exchanged as the result, the checkpoint and restore of the cells, on the engine and the
//! batched paths. The kernel path (the browser build) runs in wasm only: `wasm/host` tests it.
//!
//! The compiled models go to a cache directory of this test binary in the temporary directory
//! (`SBMLSIM_C_CACHE`), not to the cache of the user.

mod common;

use ceed::Ceed;
use cells::{BatchedCells, CellModel, CellSetup, CellSolver, CellsError, Coupling, EngineCells};
use common::{
    c_cache, ceed, finest, linear_spec, mesh, model, oscillator_model, parameter, spt_spec,
    testdata,
};
use contracts::{CellSolverKind, CellsSpec, Coefficient, Scene, SpeciesLink, Study};
use maps::Maps;
use petsc::Petsc;

/// The bound of the states and the exchanges of the batched path at the tolerances 1e-8 and
/// 1e-11 against the engine at 1e-12 and 1e-14, `RELATIVE |y| + ABSOLUTE`: the bound of
/// sbmlsim-core's driven QFunction against its stepper (`driven_matches_stepper`).
const RELATIVE: f64 = 4e-6;
const ABSOLUTE: f64 = 4e-9;

/// The length of an advance (s): 10 min of the SPT model.
const INTERVAL: f64 = 600.0;

/// SplitMix64, a seeded generator of uniform numbers in `[0, 1)`, as sbmlsim-c's tests have it.
struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.uniform()
    }

    /// Random paths of `n` values over an advance of `INTERVAL`, as sbmlsim-core's tests draw
    /// them: a value in `[0, 5]` mM and a slope which keeps the path positive over the advance.
    fn paths(&mut self, n: usize) -> Vec<[f64; 2]> {
        (0..n)
            .map(|_| {
                let value = self.between(0.0, 5.0);
                [value, self.between(-value, 5.0) / INTERVAL]
            })
            .collect()
    }
}

/// The cells of the SPT model on the first 50 coarse elements of `lobule_toy` with random
/// parameter sets (the pattern 7, the protein and the position of each cell, the volumes of its
/// element), the spec of the solver `solver` at the tolerances `rtol` and `atol`.
fn spt_cells(
    p: &Petsc,
    ceed: &Ceed,
    solver: CellSolverKind,
    rtol: f64,
    atol: f64,
) -> (CellSetup, CellsSpec) {
    let mesh = mesh(p, "lobule_toy.msh", 0);
    let fine = finest(&mesh, ceed);
    let study = Study::load(testdata("studies/lobule_toy/study.json")).unwrap();
    let scene = Scene::load(&study.scene).unwrap();
    let maps = Maps::read(&scene.maps, &["zonation"], mesh.local_bounds().unwrap()).unwrap();
    let spec = CellsSpec {
        rtol,
        atol,
        ..spt_spec(solver)
    };
    let porosity = Coefficient::Constant(0.15);
    let mut setup = CellSetup::new(&fine, &mesh, &spec, &maps, &porosity).unwrap();
    let n = 50;
    assert!(setup.cells.len() >= n, "{} cells", setup.cells.len());
    setup.cells.truncate(n);
    setup.parameters.truncate(n);
    setup.elements.truncate(n);
    setup.centroids.truncate(n);
    let mut random = Random(7);
    for cell in &mut setup.parameters {
        cell.retain(|(id, _)| id == "Vext" || id == "Vli");
        cell.extend([
            ("pattern".to_string(), 7.0),
            ("protein_ext".to_string(), random.uniform()),
            ("position".to_string(), random.uniform()),
        ]);
    }
    (setup, spec)
}

/// The driven cells of the SPT model ([`spt_cells`]) on the path `solver`.
fn driven_spt(
    p: &Petsc,
    ceed: &Ceed,
    solver: CellSolverKind,
    rtol: f64,
    atol: f64,
) -> Box<dyn CellSolver> {
    let (setup, spec) = spt_cells(p, ceed, solver, rtol, atol);
    let model = CellModel::new(
        &p.comm(),
        &spec,
        &model("spt_liver_cell.xml"),
        Coupling::Driven,
    )
    .unwrap();
    assert_eq!(model.coupling(), Coupling::Driven);
    match solver {
        CellSolverKind::Engine => Box::new(EngineCells::with_model(&setup, &spec, &model).unwrap()),
        CellSolverKind::Batched => {
            Box::new(BatchedCells::with_model(&setup, &spec, &model, ceed).unwrap())
        }
    }
}

/// The index of the state `id` of `cells`.
fn state(cells: &dyn CellSolver, id: &str) -> usize {
    cells.state_ids().iter().position(|s| s == id).unwrap()
}

/// The SPT model with `S_ext` and `P_ext` driven, 50 cells of random parameters, 6 advances of
/// 10 min along random paths: the batched path at the tolerances 1e-8 and 1e-11 agrees with the
/// engine at 1e-12 and 1e-14 within `4e-6 |y| + 4e-9`, every state (the accumulators
/// `X__exchange` included) and every exchange. The driven species are no states, their
/// accumulators are; both paths start from the same states.
#[test]
fn driven_paths_agree() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let ceed = ceed();
    let mut engine = driven_spt(&p, &ceed, CellSolverKind::Engine, 1e-12, 1e-14);
    let mut batched = driven_spt(&p, &ceed, CellSolverKind::Batched, 1e-8, 1e-11);
    let ids = engine.state_ids().to_vec();
    assert_eq!(batched.state_ids(), ids);
    for id in ["S_ext", "P_ext"] {
        assert!(!ids.iter().any(|s| s == id), "{id} is a state");
        assert!(
            ids.iter().any(|s| *s == format!("{id}__exchange")),
            "{ids:?}"
        );
    }
    assert_eq!(engine.states(), batched.states(), "the initial states");
    let n = engine.n_cells();
    let ns = ids.len();
    let mut random = Random(11);
    let ratio = |a: f64, b: f64| (a - b).abs() / (RELATIVE * b.abs() + ABSOLUTE);
    let (mut worst_state, mut worst_exchange) = (vec![0.0_f64; ns], 0.0_f64);
    let (mut uptake, mut release) = (0.0_f64, 0.0_f64);
    for k in 0..6 {
        let (t0, t1) = (INTERVAL * k as f64, INTERVAL * (k + 1) as f64);
        let path = random.paths(2 * n);
        let mut exchange = [vec![f64::NAN; 2 * n], vec![f64::NAN; 2 * n]];
        engine
            .advance_driven(t0, t1, &path, &mut exchange[0])
            .unwrap();
        batched
            .advance_driven(t0, t1, &path, &mut exchange[1])
            .unwrap();
        for (j, (a, b)) in batched.states().iter().zip(engine.states()).enumerate() {
            worst_state[j % ns] = worst_state[j % ns].max(ratio(*a, *b));
        }
        for (a, b) in exchange[1].iter().zip(&exchange[0]) {
            worst_exchange = worst_exchange.max(ratio(*a, *b));
        }
        // The exchanges are the accumulators after the advance.
        let (s, pe) = (
            state(engine.as_ref(), "S_ext__exchange"),
            state(engine.as_ref(), "P_ext__exchange"),
        );
        for i in 0..n {
            assert_eq!(exchange[0][2 * i], engine.states()[i * ns + s]);
            assert_eq!(exchange[0][2 * i + 1], engine.states()[i * ns + pe]);
        }
        uptake = uptake.min(exchange[0].iter().step_by(2).copied().fold(0.0, f64::min));
        release = release.max(
            exchange[0]
                .iter()
                .skip(1)
                .step_by(2)
                .copied()
                .fold(0.0, f64::max),
        );
    }
    eprintln!(
        "worst state per id (in multiples of the bound): {:?}; worst exchange {worst_exchange:.3}",
        ids.iter().zip(&worst_state).collect::<Vec<_>>()
    );
    // The cells took up substrate and released product.
    assert!(uptake < 0.0 && release > 0.0, "{uptake} {release}");
    for (id, worst) in ids.iter().zip(&worst_state) {
        assert!(*worst <= 1.0, "{id}: {worst} times the bound");
    }
    assert!(
        worst_exchange <= 1.0,
        "exchange: {worst_exchange} times the bound"
    );
}

/// What [`restore_repeats_bitwise`] compares of an advance: the states, the exchanges, the steps
/// and rejected steps, and the outputs.
#[derive(Debug, PartialEq)]
struct Advance {
    states: Vec<u64>,
    exchange: Vec<u64>,
    steps: (u64, u64),
    outputs: Vec<u64>,
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn advance(cells: &mut dyn CellSolver, k: usize, path: &[[f64; 2]]) -> Advance {
    let (t0, t1) = (INTERVAL * k as f64, INTERVAL * (k + 1) as f64);
    let mut exchange = vec![f64::NAN; path.len()];
    let stats = cells.advance_driven(t0, t1, path, &mut exchange).unwrap();
    let mut outputs = Vec::new();
    cells.outputs(&mut outputs);
    Advance {
        states: bits(cells.states()),
        exchange: bits(&exchange),
        steps: (stats.steps, stats.rejected),
        outputs: bits(&outputs),
    }
}

/// On both paths at the tolerances of the spec: after two advances a checkpoint; an advance
/// from it, a restore, an advance along other paths, a restore, and the first advance again:
/// the restores give back the checkpointed states bit for bit, and the repeated advance is the
/// first bit for bit (states, exchanges, steps, outputs), its step control included (the
/// batched path continues with the step of the advance before).
#[test]
fn restore_repeats_bitwise() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let ceed = ceed();
    for solver in [CellSolverKind::Engine, CellSolverKind::Batched] {
        let mut cells = driven_spt(&p, &ceed, solver, 1e-6, 1e-9);
        let n = cells.n_cells();
        match cells.restore().unwrap_err() {
            CellsError::Invalid(message) => assert!(message.contains("without a checkpoint")),
            e => panic!("{e:?}"),
        }
        let mut random = Random(3);
        for k in 0..2 {
            advance(cells.as_mut(), k, &random.paths(2 * n));
        }
        cells.checkpoint().unwrap();
        let kept = bits(cells.states());
        let (first, other) = (random.paths(2 * n), random.paths(2 * n));
        let a = advance(cells.as_mut(), 2, &first);
        cells.restore().unwrap();
        assert_eq!(bits(cells.states()), kept, "{solver:?}: restored states");
        let b = advance(cells.as_mut(), 2, &other);
        assert_ne!(a.states, b.states, "{solver:?}: other paths");
        cells.restore().unwrap();
        let again = advance(cells.as_mut(), 2, &first);
        assert_eq!(again, a, "{solver:?}: the repeated advance");
        // The cells go on from the advance after the checkpoint.
        advance(cells.as_mut(), 3, &random.paths(2 * n));
    }
}

/// The cells of `linear_uptake.xml` (its species `A_ext` driven; the output `uptake_rate =
/// k (A_ext - A)` reads the path) of the model `sbml` in the area `tissue` of `lobule_toy`, on
/// the path `solver`.
fn driven_linear(
    p: &Petsc,
    ceed: &Ceed,
    solver: CellSolverKind,
    sbml: &str,
) -> Box<dyn CellSolver> {
    let mesh = mesh(p, "lobule_toy.msh", 0);
    let fine = finest(&mesh, ceed);
    let spec = CellsSpec {
        solver,
        ..linear_spec(vec![parameter("k", Coefficient::Constant(0.1))])
    };
    let porosity = Coefficient::Constant(0.2);
    let setup = CellSetup::new(&fine, &mesh, &spec, &Maps::default(), &porosity).unwrap();
    let model = CellModel::new(&p.comm(), &spec, sbml, Coupling::Driven).unwrap();
    match solver {
        CellSolverKind::Engine => Box::new(EngineCells::with_model(&setup, &spec, &model).unwrap()),
        CellSolverKind::Batched => {
            Box::new(BatchedCells::with_model(&setup, &spec, &model, ceed).unwrap())
        }
    }
}

/// On both paths, a restore takes back the paths of the driven species too: the outputs of the
/// cells after a restore (a rule which reads the path, `uptake_rate`) are those at the
/// checkpoint bit for bit, not those of the advance taken back.
#[test]
fn restore_takes_back_the_paths() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let ceed = ceed();
    for solver in [CellSolverKind::Engine, CellSolverKind::Batched] {
        let mut cells = driven_linear(&p, &ceed, solver, &model("linear_uptake.xml"));
        let n = cells.n_cells();
        let mut exchange = vec![0.0; n];
        cells
            .advance_driven(0.0, 10.0, &vec![[1.0, 0.01]; n], &mut exchange)
            .unwrap();
        cells.checkpoint().unwrap();
        let mut at_checkpoint = Vec::new();
        cells.outputs(&mut at_checkpoint);
        cells
            .advance_driven(10.0, 20.0, &vec![[3.0, -0.02]; n], &mut exchange)
            .unwrap();
        let mut after = Vec::new();
        cells.outputs(&mut after);
        assert_ne!(bits(&after), bits(&at_checkpoint), "{solver:?}");
        cells.restore().unwrap();
        let mut restored = Vec::new();
        cells.outputs(&mut restored);
        assert_eq!(bits(&restored), bits(&at_checkpoint), "{solver:?}");
    }
}

/// The linked species of a driven model, which are no states, are among the outputs of the
/// cells: the concentration of their path at the time the cells reached, the blood they see (in
/// the blood compartment), on both paths; the rule `uptake_rate = k (A_ext - A)` reads the same
/// value.
#[test]
fn driven_species_are_outputs() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let ceed = ceed();
    for solver in [CellSolverKind::Engine, CellSolverKind::Batched] {
        let mut cells = driven_linear(&p, &ceed, solver, &model("linear_uptake.xml"));
        let n = cells.n_cells();
        let values = cells.output_values().to_vec();
        let column = |id: &str| values.iter().position(|v| v.id == id).unwrap();
        let (blood, a, rate) = (column("A_ext"), column("A"), column("uptake_rate"));
        assert_eq!(values[blood].compartment.as_deref(), Some("Vext"));
        assert!(!cells.state_ids().iter().any(|s| s == "A_ext"));
        let mut exchange = vec![0.0; n];
        cells
            .advance_driven(10.0, 30.0, &vec![[2.0, -0.05]; n], &mut exchange)
            .unwrap();
        let mut out = Vec::new();
        cells.outputs(&mut out);
        let no = values.len();
        for i in 0..n {
            let row = &out[i * no..(i + 1) * no];
            // 2 - 0.05 * 20 at the end of the advance.
            assert!(
                (row[blood] - 1.0).abs() <= 1e-14,
                "{solver:?}: {}",
                row[blood]
            );
            let k = 0.1;
            let expected = k * (row[blood] - row[a]);
            assert!(
                (row[rate] - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "{solver:?}: {} against {expected}",
                row[rate]
            );
        }
    }
}

/// A model with events (`linear_uptake.xml` whose event sets `A` to 0 at t = 1 s): the engine
/// path refuses it for the driven coupling when it is compiled, naming the events (its steppers
/// keep what events change, which a restore cannot take back), and refuses a checkpoint of its
/// cells in the split coupling, which still runs; the batched path refuses events anyway.
#[test]
fn engine_refuses_stateful_driven_models() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let ceed = ceed();
    let event = r#"<listOfEvents><event id="reset" useValuesFromTriggerTime="true"><trigger initialValue="false" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><gt/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol><cn>1</cn></apply></math></trigger><listOfEventAssignments><eventAssignment variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0</cn></math></eventAssignment></listOfEventAssignments></event></listOfEvents>"#;
    let sbml = model("linear_uptake.xml").replace("</model>", &format!("{event}</model>"));
    let spec = |solver| CellsSpec {
        solver,
        ..linear_spec(vec![parameter("k", Coefficient::Constant(0.1))])
    };
    let engine = spec(CellSolverKind::Engine);
    let e = CellModel::new(&p.comm(), &engine, &sbml, Coupling::Driven).unwrap_err();
    assert!(matches!(e, CellsError::Unrestorable { .. }), "{e:?}");
    assert!(
        e.to_string()
            .contains("cells.solver \"engine\" cannot restore the cells of a model with events"),
        "{e}"
    );
    let batched = spec(CellSolverKind::Batched);
    let e = CellModel::new(&p.comm(), &batched, &sbml, Coupling::Driven).unwrap_err();
    assert!(matches!(e, CellsError::Unsupported { .. }), "{e:?}");

    let mesh = mesh(&p, "lobule_toy.msh", 0);
    let fine = finest(&mesh, &ceed);
    let porosity = Coefficient::Constant(0.2);
    let setup = CellSetup::new(&fine, &mesh, &engine, &Maps::default(), &porosity).unwrap();
    let model = CellModel::new(&p.comm(), &engine, &sbml, Coupling::Split).unwrap();
    let mut cells = EngineCells::with_model(&setup, &engine, &model).unwrap();
    let e = cells.checkpoint().unwrap_err();
    assert!(matches!(e, CellsError::Unrestorable { .. }), "{e:?}");
    let mut blood = vec![1.0; cells.n_cells()];
    cells.advance(0.0, 2.0, &mut blood).unwrap();
}

/// On both paths: over every advance, the amounts of the substrate and the product in a cell
/// (`S` and `P`, which the conversion `S -> P + T` keeps in sum) change by minus the amounts the
/// cell exchanged of both (`S_ext` imported as `S`, `P` exported as `P_ext`; the exchange with
/// the body is off), to the rounding of the sums: what the cell takes from its blood is what it
/// has, and the sign of an exchange is the amount the cell gave (negative for the substrate it
/// took up).
#[test]
fn exchange_is_conserved() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let ceed = ceed();
    for solver in [CellSolverKind::Engine, CellSolverKind::Batched] {
        let mut cells = driven_spt(&p, &ceed, solver, 1e-6, 1e-9);
        let n = cells.n_cells();
        let ns = cells.state_ids().len();
        let (s, pp) = (state(cells.as_ref(), "S"), state(cells.as_ref(), "P"));
        let amounts = |cells: &dyn CellSolver| -> Vec<f64> {
            (0..n)
                .map(|i| cells.states()[i * ns + s] + cells.states()[i * ns + pp])
                .collect()
        };
        let mut random = Random(5);
        let mut worst = 0.0_f64;
        let mut took = 0.0_f64;
        for k in 0..6 {
            let before = amounts(cells.as_ref());
            let (t0, t1) = (INTERVAL * k as f64, INTERVAL * (k + 1) as f64);
            let mut exchange = vec![f64::NAN; 2 * n];
            cells
                .advance_driven(t0, t1, &random.paths(2 * n), &mut exchange)
                .unwrap();
            let after = amounts(cells.as_ref());
            for i in 0..n {
                let gained = after[i] - before[i];
                let given = exchange[2 * i] + exchange[2 * i + 1];
                let scale = before[i].abs().max(after[i].abs()).max(given.abs());
                worst = worst.max((gained + given).abs() / scale);
                took = took.min(exchange[2 * i]);
            }
        }
        eprintln!("{solver:?}: the largest imbalance is {worst:e} of the amounts");
        assert!(took < 0.0, "{solver:?}: no substrate taken up");
        assert!(worst <= 1e-12, "{solver:?}: {worst:e}");
    }
}

/// The couplings are not mixed: cells of a driven model refuse `advance`, cells of a split model
/// `advance_driven`, on both paths, without advancing or failing the cells (a right advance
/// works after it). Paths and exchanges not one per cell and species and paths which are not
/// finite are refused (and, as every refused advance, fail the cells: every later call, of
/// either coupling and a checkpoint, gives the same error). A driven model checks the
/// compartments of its linked species as a split one does (on the model without driven
/// species).
#[test]
fn couplings_are_not_mixed() {
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let ceed = ceed();
    let sbml = model("spt_liver_cell.xml");
    let invalid = |e: CellsError, expected: &str| match e {
        CellsError::Invalid(message) => assert!(message.contains(expected), "{message}"),
        e => panic!("{e:?}"),
    };
    for solver in [CellSolverKind::Engine, CellSolverKind::Batched] {
        let (setup, spec) = spt_cells(&p, &ceed, solver, 1e-6, 1e-9);
        let n = setup.cells.len();
        let models = [Coupling::Split, Coupling::Driven].map(|coupling| {
            let model = CellModel::new(&p.comm(), &spec, &sbml, coupling).unwrap();
            assert_eq!(model.coupling(), coupling);
            model
        });
        let cells = |coupling: Coupling| -> Box<dyn CellSolver> {
            let model = &models[usize::from(coupling == Coupling::Driven)];
            match solver {
                CellSolverKind::Engine => {
                    Box::new(EngineCells::with_model(&setup, &spec, model).unwrap())
                }
                CellSolverKind::Batched => {
                    Box::new(BatchedCells::with_model(&setup, &spec, model, &ceed).unwrap())
                }
            }
        };
        let mut blood = vec![1.0; 2 * n];
        let path = vec![[1.0, 0.0]; 2 * n];
        let mut exchange = vec![0.0; 2 * n];

        let mut split = cells(Coupling::Split);
        let e = split
            .advance_driven(0.0, 60.0, &path, &mut exchange)
            .unwrap_err();
        invalid(
            e,
            "an advance of the driven coupling (advance_driven) on cells whose model is \
             compiled for the split coupling (advance)",
        );
        split.advance(0.0, 60.0, &mut blood).unwrap();

        let mut driven = cells(Coupling::Driven);
        let e = driven.advance(0.0, 60.0, &mut blood).unwrap_err();
        invalid(
            e,
            "an advance of the split coupling (advance) on cells whose model is compiled for \
             the driven coupling (advance_driven)",
        );
        driven
            .advance_driven(0.0, 60.0, &path, &mut exchange)
            .unwrap();
        assert!(exchange.iter().all(|e| e.is_finite() && *e != 0.0));

        let mut failed = cells(Coupling::Driven);
        let e = failed
            .advance_driven(0.0, 60.0, &path[1..], &mut exchange)
            .unwrap_err();
        invalid(e, &format!("{} path values for {n} cells", 2 * n - 1));
        // Failed cells give their kept error, before any check of a later call.
        let e = failed.advance(0.0, 60.0, &mut blood).unwrap_err();
        invalid(e, &format!("{} path values for {n} cells", 2 * n - 1));
        let e = failed.checkpoint().unwrap_err();
        invalid(e, &format!("{} path values for {n} cells", 2 * n - 1));
        let e = cells(Coupling::Driven)
            .advance_driven(0.0, 60.0, &path, &mut exchange[1..])
            .unwrap_err();
        invalid(e, &format!("{} exchange values for {n} cells", 2 * n - 1));
        let mut bad = path.clone();
        bad[3][1] = f64::NAN;
        let e = cells(Coupling::Driven)
            .advance_driven(0.0, 60.0, &bad, &mut exchange)
            .unwrap_err();
        invalid(e, "a path of the blood which is not finite");

        // `S` lies in the cells, not in the blood.
        let mut inside = spec.clone();
        inside.species[0] = SpeciesLink {
            species: "S".to_string(),
            field: "S".to_string(),
        };
        let e = CellModel::new(&p.comm(), &inside, &sbml, Coupling::Driven).unwrap_err();
        assert!(
            e.to_string()
                .contains("cells.species 'S' is in the compartment 'Vli', not in the blood"),
            "{e}"
        );
    }
}

/// A run of [`balanced_cells_match_unbalanced`]: per advance the steps and rejected steps of
/// this process, then the states, the outputs and the exchanges of its cells.
struct BalancedRun {
    local: Vec<(u64, u64)>,
    states: Vec<f64>,
    outputs: Vec<f64>,
    exchange: Vec<f64>,
}

/// The oscillator model (`linear_uptake.xml` with an oscillator whose frequency sets the work of
/// a cell, 4 times higher on process 0) on every coarse element of `lobule_toy`, its species
/// `A_ext` driven along paths of the centroids, 3 advances of 10 s on the path `solver` with
/// the balance of the work `balance`.
fn balanced_run(p: &Petsc, ceed: &Ceed, solver: CellSolverKind, balance: bool) -> BalancedRun {
    let comm = p.comm();
    let mesh = mesh(p, "lobule_toy.msh", 0);
    let fine = finest(&mesh, ceed);
    let spec = CellsSpec {
        areas: None,
        balance,
        solver,
        ..linear_spec(vec![
            parameter("k", Coefficient::Constant(0.1)),
            parameter("w", Coefficient::Constant(1.0)),
        ])
    };
    let mut setup = CellSetup::new(
        &fine,
        &mesh,
        &spec,
        &Maps::default(),
        &Coefficient::Constant(0.2),
    )
    .unwrap();
    let factor = if comm.rank() == 0 { 4.0 } else { 1.0 };
    for (cell, [x, y]) in setup.parameters.iter_mut().zip(&setup.centroids) {
        let w = factor * (0.5 + 0.4 * (0.01 * x + 0.02 * y).sin());
        cell.iter_mut().find(|(id, _)| id == "w").unwrap().1 = w;
    }
    let model = CellModel::new(&comm, &spec, &oscillator_model(), Coupling::Driven).unwrap();
    let mut cells: Box<dyn CellSolver> = match solver {
        CellSolverKind::Engine => Box::new(EngineCells::with_model(&setup, &spec, &model).unwrap()),
        CellSolverKind::Batched => {
            Box::new(BatchedCells::with_model(&setup, &spec, &model, ceed).unwrap())
        }
    };
    let mut exchange = vec![0.0; setup.cells.len()];
    let local = (0..3)
        .map(|k| {
            let (t0, t1) = (10.0 * k as f64, 10.0 * (k + 1) as f64);
            let path: Vec<[f64; 2]> = setup
                .centroids
                .iter()
                .map(|[x, _]| [1.0 + 0.001 * x + 0.1 * k as f64, 0.01 * (0.01 * x).sin()])
                .collect();
            let stats = cells.advance_driven(t0, t1, &path, &mut exchange).unwrap();
            (stats.steps, stats.rejected)
        })
        .collect();
    let mut outputs = Vec::new();
    cells.outputs(&mut outputs);
    BalancedRun {
        local,
        states: cells.states().to_vec(),
        outputs,
        exchange,
    }
}

/// On 2 and 3 processes, the driven cells of both paths advance alike with and without the
/// balance of their work (`cells.balance`: the cells a process advances for another carry their
/// paths): the states, the outputs and the exchanges of every cell bit for bit equal, and the
/// steps and rejected steps of every advance, summed over the processes. The balance moved work.
#[test]
fn balanced_cells_match_unbalanced() {
    for ranks in [2, 3] {
        test_support::parallel(ranks, &["balanced_cells_match_unbalanced"]);
    }
    c_cache();
    let p = Petsc::init(&[]).unwrap();
    let comm = p.comm();
    let ceed = ceed();
    for solver in [CellSolverKind::Engine, CellSolverKind::Batched] {
        let off = balanced_run(&p, &ceed, solver, false);
        let on = balanced_run(&p, &ceed, solver, true);
        assert_eq!(bits(&off.states), bits(&on.states), "{solver:?}");
        assert_eq!(bits(&off.outputs), bits(&on.outputs), "{solver:?}");
        assert_eq!(bits(&off.exchange), bits(&on.exchange), "{solver:?}");
        let sum = |x: u64| comm.sum_int(x.try_into().unwrap()).unwrap();
        for (a, b) in off.local.iter().zip(&on.local) {
            assert_eq!((sum(a.0), sum(a.1)), (sum(b.0), sum(b.1)), "{solver:?}");
        }
        let moved = off.local.iter().zip(&on.local).any(|(a, b)| a != b);
        let moved = comm.max_int(moved.into()).unwrap() > 0;
        println!(
            "{solver:?} on {} processes: work moved {moved}, {:?} against {:?}",
            comm.size(),
            on.local,
            off.local
        );
        assert_eq!(moved, comm.size() > 1, "{solver:?}");
    }
}
