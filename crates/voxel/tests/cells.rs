//! The cells of a voxel run on the CPU ([`voxel::cells::Cells`]): the gadoxetate cell model in
//! every tissue voxel, coupled to the voxel's blood by Strang splitting. A closed voxel follows
//! sbmlsim-core's engine; the step conserves each voxel's total; no state goes negative, a voxel
//! without agent stays without it, voxels without tissue hold no cell; a failing cell model
//! names its voxel; and the step is the same bit for bit on any number of threads. On the 2D
//! lobule the cell parameters of tables over the zonation, and their replaces, take a value per
//! voxel at its zonation.

mod common;

use std::sync::Arc;

use common::cells::{
    BILE, BILE_SHARES, CUBIC_FAILING, POROSITY, SHARES, VOXEL_UM, bile_cells, bile_of, cubic_model,
    engine_states, fields, gadoxetate, inline_model, inner, size, spt_model_with, still_bile,
    still_field, tissue_box, tissue_fractions, two_links,
};
use common::reference::Case;
use common::sweep::random_state;
use common::transport::{field, plan_at, set_10_flow};
use contracts::{
    CellParameter, Coefficient, PERFUSION_RTOL, Precision, Replace, Table, VoxelOptions,
};
use voxel::cells::coupling::{
    CellReal, CellScratch, CellState, HostIntegrator, LinkState, Voxel, couple,
};
use voxel::cells::{
    CELL_MAX_STEPS, CellCompartment, CellInitial, CellModel, CellParameterValue, Cells,
    PhaseShares, physical,
};
use voxel::lobule::LobuleVoxels;
use voxel::perfusion::{self, PerfusionSolution};
use voxel::transport::Transport;
use voxel::{Device, PerfusionProblem, VoxelError};

/// The split step in s of the shipped studies.
const SPLIT: f64 = 5.0;

/// The transport of `problem` with its perfusion `flow` on `threads` threads of a field that
/// neither flows nor diffuses, at `initial` mM: every voxel closed but for its cell.
fn closed(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    initial: f64,
    threads: usize,
) -> Transport {
    let plan = plan_at(
        problem,
        flow,
        &still_field(initial),
        &VoxelOptions::default(),
        SPLIT,
    );
    Transport::new(plan, threads).unwrap()
}

/// Set 10 beads at 1000 um, as `change` leaves its problem, with the bolus of the extracts (0.5
/// mM for 20 s at both inflow tags): the transport of the study's field on `threads` threads in
/// steps of 0.25 s, and the problem.
fn set_10_bolus(
    threads: usize,
    change: impl FnOnce(&mut PerfusionProblem),
) -> (Transport, PerfusionProblem) {
    let (mut problem, flow, ged) = set_10_flow("beads");
    change(&mut problem);
    let case = (Case::ALL.iter())
        .find(|c| c.mode == "beads" && c.voxel_um == 1000.0 && c.bolus)
        .unwrap();
    let plan = plan_at(&problem, &flow, &ged, &case.options(), 0.25);
    (Transport::new(plan, threads).unwrap(), problem)
}

/// One split step of `tau` s from `t` s: the transport to the half, the cells over the whole
/// step, the transport to its end.
fn split_step(
    transport: &mut Transport,
    cells: &mut Cells,
    t: f64,
    tau: f64,
) -> Result<(), VoxelError> {
    transport.advance(t + tau / 2.0)?;
    cells.step(&mut [transport], t, t + tau)?;
    transport.advance(t + tau)
}

/// `sum_{k in law, k not linked} w_k y_k` of the stored states `stored` of `model` over the law
/// of its first link: that law's amount in the cell.
fn in_cell(model: &CellModel, stored: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &(k, w) in &model.laws[model.links[0].law.unwrap()].states {
        if !model.is_linked(k) {
            sum += w * stored[model.stored.iter().position(|&s| s == k).unwrap()];
        }
    }
    sum
}

/// The coefficient of the state `k` in the law `law` of `model`, 0 where it is not in it.
fn weight(model: &CellModel, law: usize, k: usize) -> f64 {
    (model.laws[law].states.iter())
        .find(|&&(s, _)| s == k)
        .map_or(0.0, |&(_, w)| w)
}

#[test]
fn a_closed_voxel_follows_the_cell_model() {
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let mut transport = closed(&problem, &flow, 0.5, 1);
    let (model, sbml) = gadoxetate();
    let model = Arc::new(model);
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut transport],
        0.0,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    for s in 0..360 {
        split_step(&mut transport, &mut cells, SPLIT * s as f64, SPLIT).unwrap();
    }
    let (_, ends) = engine_states(&model, &sbml, &fractions, 0.5, 1800.0);
    let blood = transport.tissue().unwrap();
    let states = cells.states().unwrap();
    let voxels = inner(&problem);
    // The blood's concentration, then that of each stored state, per voxel against the engine:
    // the largest difference over the voxels relative to the largest value there.
    let quantities = std::iter::once((model.links[0].state, &blood))
        .chain(model.stored.iter().copied().zip(states.iter()));
    let mut worst = (0.0f64, String::new());
    for (k, ours) in quantities {
        let (mut difference, mut scale) = (0.0f64, 0.0f64);
        for (i, &v) in voxels.iter().enumerate() {
            let engine = ends[i][k] / size(&model, k, fractions[i]);
            difference = difference.max((f64::from(ours[v]) - engine).abs());
            scale = scale.max(engine.abs());
        }
        let relative = match (difference, scale) {
            (0.0, _) => 0.0,
            (_, 0.0) => f64::INFINITY,
            _ => difference / scale,
        };
        let id = &model.source.state_ids[k];
        eprintln!("{id}: largest {scale:.6e}, worst relative difference {relative:.3e}");
        if relative >= worst.0 {
            worst = (relative, id.clone());
        }
    }
    eprintln!("worst: {:.3e} ({})", worst.0, worst.1);
    assert!(worst.0 <= 1e-5, "{worst:?}");
}

#[test]
fn the_cell_step_conserves_each_voxel_to_1e_12() {
    let (model, _) = gadoxetate();
    let volume = VOXEL_UM.powi(3);
    let fractions = tissue_fractions();
    // Each voxel alone through the step of the reference, `couple`: random blood and random
    // amounts of the species in the cell, one split step.
    let integrator = HostIntegrator::<f64>::new(&model).unwrap();
    let mut scratch = CellScratch::new(&model);
    let m = model.stored.len();
    let random = random_state(fractions.len() * (m + 1), 11);
    let mut worst = 0.0f64;
    for (i, &t) in fractions.iter().enumerate() {
        let mut u = random[i];
        let mut stored: Vec<f64> = (model.stored.iter().enumerate())
            .map(|(j, &k)| match model.species[k] {
                true => 0.1 * t * random[fractions.len() + i * m + j],
                false => 0.0,
            })
            .collect();
        let (mut register, mut h) = (0.0, 0.0);
        let storage = POROSITY * t * volume;
        let before = storage * u + volume * in_cell(&model, &stored);
        let voxel = Voxel {
            tissue: t as f32,
            shares: SHARES,
            volume,
            storage: [POROSITY * f64::from(t as f32) * volume, 0.0],
            mapped: &[],
        };
        let cell = CellState {
            links: vec![LinkState {
                u: &mut u,
                register: &mut register,
            }],
            stored: &mut stored,
            h: &mut h,
        };
        let coupled = couple(&model, &integrator, 0.0, SPLIT, voxel, cell, &mut scratch);
        assert_eq!(coupled.status, 0, "voxel {i}");
        let after = storage * u + volume * in_cell(&model, &stored);
        worst = worst.max(((after - before) / before).abs());
    }
    eprintln!("per voxel: worst relative change of the total {worst:.3e}");
    assert!(worst <= 1e-12, "{worst:e}");
    // All voxels of the box through the cells: the blood and the cells' amount of the law.
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let mut transport = closed(&problem, &flow, 0.0, 1);
    transport
        .set_state(&random_state(transport.cells(), 13))
        .unwrap();
    let mut cells = Cells::new(
        Arc::new(model),
        &mut [&mut transport],
        0.0,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    let total = |transport: &Transport, cells: &Cells| {
        transport.amounts().unwrap().tissue + cells.amounts().unwrap().coupled[0]
    };
    let before = total(&transport, &cells);
    split_step(&mut transport, &mut cells, 0.0, SPLIT).unwrap();
    let after = total(&transport, &cells);
    let relative = ((after - before) / before).abs();
    eprintln!("the box: relative change of the total {relative:.3e}");
    assert!(cells.amounts().unwrap().coupled[0] > 0.0);
    assert!(relative <= 1e-12, "{relative:e}");
}

#[test]
fn a_single_cell_step_closes_each_voxel_with_its_register() {
    // Each voxel alone through `couple` in single precision: random blood and random amounts in
    // the cell, two split steps (the second starting from the register the first left). The
    // voxel's total, `S u + R + H sum_{k in law, k != link} w_k y_k`, closes to the rounding of
    // double; without the register it would not.
    let (model, _) = gadoxetate();
    let volume = VOXEL_UM.powi(3);
    let fractions = tissue_fractions();
    let integrator = HostIntegrator::<f32>::new(&model).unwrap();
    let mut scratch = CellScratch::new(&model);
    let m = model.stored.len();
    let random = random_state(fractions.len() * (m + 1), 17);
    let (mut worst, mut without) = (0.0f64, 0.0f64);
    for (i, &t) in fractions.iter().enumerate() {
        let mut u = random[i] as f32;
        let mut stored: Vec<f32> = (model.stored.iter().enumerate())
            .map(|(j, &k)| match model.species[k] {
                true => (0.1 * t * random[fractions.len() + i * m + j]) as f32,
                false => 0.0,
            })
            .collect();
        let (mut register, mut h) = (0.0, 0.0f32);
        let storage = POROSITY * t * volume;
        let voxel = Voxel {
            tissue: t as f32,
            shares: SHARES,
            volume,
            storage: [POROSITY * f64::from(t as f32) * volume, 0.0],
            mapped: &[],
        };
        let in_cell = |stored: &[f32]| {
            let stored: Vec<f64> = stored.iter().map(|&y| f64::from(y)).collect();
            volume * in_cell(&model, &stored)
        };
        for s in 0..2 {
            let before = storage * f64::from(u) + register + in_cell(&stored);
            let cell = CellState {
                links: vec![LinkState {
                    u: &mut u,
                    register: &mut register,
                }],
                stored: &mut stored,
                h: &mut h,
            };
            let t0 = SPLIT * s as f64;
            let coupled = couple(
                &model,
                &integrator,
                t0,
                t0 + SPLIT,
                voxel,
                cell,
                &mut scratch,
            );
            assert_eq!(coupled.status, 0, "voxel {i}, split step {s}");
            let blood = storage * f64::from(u);
            let after = blood + register + in_cell(&stored);
            worst = worst.max(((after - before) / before).abs());
            without = without.max(((after - register - before) / before).abs());
        }
    }
    eprintln!("the total with the register {worst:.3e}, without it {without:.3e}");
    assert!(worst <= 1e-15, "{worst:e}");
    assert!(without > 1e-10, "the register holds nothing: {without:e}");
}

#[test]
fn no_state_goes_negative() {
    let (mut transport, _) = set_10_bolus(1, |_| {});
    let (mut model, _) = gadoxetate();
    model.rtol = 1e-4;
    let model = Arc::new(model);
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut transport],
        0.0,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    for s in 0..12 {
        split_step(&mut transport, &mut cells, SPLIT * s as f64, SPLIT).unwrap();
        let blood = transport.state().unwrap();
        assert!(
            blood.iter().all(|&u| u.is_finite() && u >= 0.0),
            "split step {s}: a blood value below 0"
        );
        for (j, values) in cells.states().unwrap().iter().enumerate() {
            let id = &model.source.state_ids[model.stored[j]];
            assert!(
                values.iter().all(|&y| y.is_nan() || y >= 0.0),
                "split step {s}: {id} below 0"
            );
            assert!(
                values.iter().any(|&y| y.is_finite()),
                "split step {s}: {id} has no value"
            );
        }
    }
}

#[test]
fn a_voxel_without_agent_stays_without_agent() {
    let fractions = tissue_fractions();
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let plan = plan_at(
        &problem,
        &flow,
        &field(0.0, true, &[], 0.0),
        &VoxelOptions::default(),
        0.25,
    );
    let mut transport = Transport::new(plan, 1).unwrap();
    let (model, _) = gadoxetate();
    let model = Arc::new(model);
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut transport],
        0.0,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    for s in 0..5 {
        split_step(&mut transport, &mut cells, SPLIT * s as f64, SPLIT).unwrap();
        assert!(transport.state().unwrap().iter().all(|&u| u == 0.0));
        let states = cells.states().unwrap();
        let amounts = cells.amounts().unwrap();
        assert_eq!(amounts.coupled, [0.0], "split step {s}");
        for (j, &k) in model.stored.iter().enumerate() {
            let id = &model.source.state_ids[k];
            let values: Vec<f32> = (inner(&problem).iter()).map(|&v| states[j][v]).collect();
            assert!(values.iter().all(|y| y.is_finite()), "split step {s}: {id}");
            if model.species[k] {
                assert!(values.iter().all(|&y| y == 0.0), "split step {s}: {id}");
            }
        }
        // An amount per species state the cells store, none for a state which is no species
        // (the model's time `tsim`).
        let species = (model.stored.iter()).filter(|&&k| model.species[k]).count();
        assert!(species < model.stored.len());
        assert_eq!(amounts.states, vec![0.0; species], "split step {s}");
    }
    assert_eq!(cells.stats().projection, 0.0);
    assert_eq!(cells.stats().split_steps, 5);
}

#[test]
fn voxels_without_tissue_hold_no_cell() {
    // A thin voxel beside an arterial bead, which the bolus reaches first, and a voxel all lumen.
    let (mut thin, mut lumen) = (0, 0);
    let (mut transport, problem) = set_10_bolus(1, |problem| {
        let grid = problem.grid;
        let beside_artery = |v: usize| {
            let ijk = grid.ijk(v);
            (0..3).any(|d| {
                (ijk[d] > 0
                    && problem.held_tag[v - [1, grid.dims[0], grid.dims[0] * grid.dims[1]][d]] == 1)
                    || (ijk[d] + 1 < grid.dims[d]
                        && problem.held_tag[v + [1, grid.dims[0], grid.dims[0] * grid.dims[1]][d]]
                            == 1)
            })
        };
        let tissue = |v: usize| problem.held_tag[v] == 0 && problem.fractions.tissue(v) > 0.0;
        thin = (0..grid.len())
            .find(|&v| tissue(v) && beside_artery(v))
            .unwrap();
        lumen = (0..grid.len()).rev().find(|&v| tissue(v)).unwrap();
        // The least tissue a voxel holds, a sample of its 64, and none.
        voxel::testing::set_lumen_samples(&mut problem.fractions, thin, 63);
        voxel::testing::set_lumen_samples(&mut problem.fractions, lumen, 64);
    });
    let beads = problem.held_tag.iter().filter(|&&b| b != 0).count();
    assert!(beads > 0);
    let (model, _) = gadoxetate();
    let mut cells = Cells::new(
        Arc::new(model),
        &mut [&mut transport],
        0.0,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    let mut largest = 0.0f32;
    for s in 0..12 {
        split_step(&mut transport, &mut cells, SPLIT * s as f64, SPLIT).unwrap();
        let blood = transport.tissue().unwrap();
        assert!(
            blood[thin].is_finite() && blood[thin] >= 0.0,
            "{}",
            blood[thin]
        );
        let states = cells.states().unwrap();
        for values in &states {
            for (v, &y) in values.iter().enumerate() {
                let cell = problem.held_tag[v] == 0 && problem.fractions.tissue(v) > 0.0;
                assert_eq!(y.is_nan(), !cell, "split step {s}, voxel {v}");
            }
            assert!(values[thin] >= 0.0, "split step {s}: {}", values[thin]);
            largest = largest.max(values[thin]);
        }
    }
    assert!(largest > 0.0, "the thin voxel took up nothing");
}

/// The error of the first split step of the closed box of tissue alone on `threads` threads with
/// the cell model `model`, the blood of the inner voxels `failing` at [`CUBIC_FAILING`] mM and
/// that of the others at 0.5 mM.
fn first_split_step(model: &Arc<CellModel>, failing: &[[usize; 3]], threads: usize) -> VoxelError {
    let (problem, flow) = tissue_box(|_| 1.0);
    let mut transport = closed(&problem, &flow, 0.5, threads);
    // The tissue cells are the inner voxels in their order; the box has no nodes.
    let cells = inner(&problem);
    let mut blood = transport.state().unwrap();
    for &ijk in failing {
        let at = problem.grid.index(ijk);
        blood[cells.iter().position(|&v| v == at).unwrap()] = CUBIC_FAILING;
    }
    transport.set_state(&blood).unwrap();
    let mut cells = Cells::new(
        Arc::clone(model),
        &mut [&mut transport],
        0.0,
        threads,
        Precision::Double,
        None,
    )
    .unwrap();
    split_step(&mut transport, &mut cells, 0.0, SPLIT).unwrap_err()
}

#[test]
fn a_failing_cell_model_names_its_voxel() {
    // A voxel of much blood fails, the others step on: with the budget of step attempts its step
    // falls below 1e-10 of the interval (after about 200 attempts), with 100 attempts it runs out
    // of them first (the others take about 30).
    for (max_steps, reason) in [
        (CELL_MAX_STEPS, "its step fell below 1e-10 of the interval"),
        (100, "it made 100 step attempts"),
    ] {
        let model = Arc::new(CellModel {
            max_steps,
            ..cubic_model("cells")
        });
        for threads in [1, 4] {
            for (failing, named) in [
                (vec![[3, 2, 2]], [3, 2, 2]),
                (vec![[3, 2, 2], [2, 1, 1]], [2, 1, 1]),
            ] {
                let error = first_split_step(&model, &failing, threads);
                let message = error.to_string();
                eprintln!("{threads} threads, failing {failing:?}: {message}");
                assert!(
                    matches!(&error, VoxelError::CellStep { voxel, t0, t1, reason: r }
                        if *voxel == named && *t0 == 0.0 && *t1 == SPLIT && r == reason),
                    "{error:?}"
                );
                assert_eq!(
                    message,
                    format!(
                        "the cell model of voxel {named:?} failed between 0 s and 5 s: {reason}"
                    )
                );
            }
        }
    }
}

#[test]
fn the_cell_step_is_bitwise_alike_on_one_and_four_threads() {
    let run = |threads: usize| {
        let (mut transport, _) = set_10_bolus(threads, |_| {});
        let (model, _) = gadoxetate();
        let mut cells = Cells::new(
            Arc::new(model),
            &mut [&mut transport],
            0.0,
            threads,
            Precision::Double,
            None,
        )
        .unwrap();
        for s in 0..12 {
            split_step(&mut transport, &mut cells, SPLIT * s as f64, SPLIT).unwrap();
        }
        let amounts = cells.amounts().unwrap();
        let stats = cells.stats();
        let mut bits: Vec<u64> = (transport.state().unwrap().iter())
            .map(|u| u.to_bits())
            .collect();
        bits.extend(amounts.states.iter().map(|x| x.to_bits()));
        bits.extend(amounts.coupled.iter().map(|x| x.to_bits()));
        for values in cells.states().unwrap() {
            bits.extend(values.iter().map(|y| u64::from(y.to_bits())));
        }
        bits.extend([stats.split_steps, stats.accepted, stats.rejected]);
        bits.push(stats.projection.to_bits());
        bits
    };
    assert!(run(1) == run(4), "the cells differ on one and four threads");
}

/// A cell model of the chain `S -> P -> Q`, each of mass action, at 100 per min of the blood's
/// concentration and 1e5 per min of the cells' in a voxel of tissue alone (rates `k V [S]` of the
/// amounts of 100 / 0.15 and 1e5 / 0.85 per min): the coupled species `S` (in `Vb`) goes into the
/// cells (`P` and `Q` in `Vc`), and both `S` and `P` fall to 0 within a split step. At rtol 1e-2
/// and atol 1e-4 of the amounts (`cells.atol` 1e-4 / 0.15 of the blood's concentration) Rodas3
/// overshoots below 0: without the clamp of the coupled step, `P` ends the first split step of
/// 0.5 mM at -1.3e-10 (measured).
fn chain_model() -> CellModel {
    let math = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;
    let species = |id: &str, c: &str| {
        format!(
            r#"<species id="{id}" compartment="{c}" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>"#
        )
    };
    let reference = |id: &str| {
        format!(r#"<speciesReference species="{id}" stoichiometry="1" constant="true"/>"#)
    };
    // Of the amount: `k V [from]` with `V` the compartment of `from`.
    let reaction = |id: &str, from: &str, to: &str, k: &str, v: &str| {
        format!(
            r#"<reaction id="{id}" reversible="false"><listOfReactants>{}</listOfReactants><listOfProducts>{}</listOfProducts><kineticLaw><math {math}><apply><times/><ci>{k}</ci><ci>{v}</ci><ci>{from}</ci></apply></math></kineticLaw></reaction>"#,
            reference(from),
            reference(to)
        )
    };
    let (k1, k2) = (100.0 / POROSITY, 1e5 / (1.0 - POROSITY));
    let sbml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="chain"><listOfCompartments><compartment id="Vb" size="1" constant="true"/><compartment id="Vc" size="1" constant="true"/></listOfCompartments><listOfSpecies>{}{}{}</listOfSpecies><listOfParameters><parameter id="k1" value="{k1:e}" constant="true"/><parameter id="k2" value="{k2:e}" constant="true"/></listOfParameters><listOfReactions>{}{}</listOfReactions></model></sbml>"#,
        species("S", "Vb"),
        species("P", "Vc"),
        species("Q", "Vc"),
        reaction("r1", "S", "P", "k1", "Vb"),
        reaction("r2", "P", "Q", "k2", "Vc"),
    );
    let mut model = inline_model("cells", "chain", &sbml);
    model.rtol = 1e-2;
    model.atol = 1e-4 / POROSITY;
    model
}

#[test]
fn a_state_overshooting_below_0_is_clamped_and_the_voxel_still_closes() {
    // One voxel through `couple`, 0.5 mM of fresh blood before each of six split steps: every
    // species state and the blood stay >= 0, and the voxel's total closes. Without the clamp the
    // overshoot either stays in a stored state or, in the coupled species, takes the blood's
    // amount below 0, which the blood drops.
    let model = chain_model();
    let integrator = HostIntegrator::<f64>::new(&model).unwrap();
    let mut scratch = CellScratch::new(&model);
    let volume = VOXEL_UM.powi(3);
    let storage = POROSITY * volume;
    let voxel = Voxel {
        tissue: 1.0,
        shares: SHARES,
        volume,
        storage: [POROSITY * volume, 0.0],
        mapped: &[],
    };
    let (mut u, mut register, mut h) = (0.0, 0.0, 0.0);
    let mut stored = vec![0.0; model.stored.len()];
    for s in 0..6 {
        u += 0.5;
        let before = storage * u + volume * in_cell(&model, &stored);
        let cell = CellState {
            links: vec![LinkState {
                u: &mut u,
                register: &mut register,
            }],
            stored: &mut stored,
            h: &mut h,
        };
        let t0 = SPLIT * s as f64;
        let coupled = couple(
            &model,
            &integrator,
            t0,
            t0 + SPLIT,
            voxel,
            cell,
            &mut scratch,
        );
        assert_eq!(coupled.status, 0, "split step {s}");
        let after = storage * u + volume * in_cell(&model, &stored);
        eprintln!("split step {s}: blood {u:e}, cell {stored:?}, total {after:e}");
        assert!(u >= 0.0, "split step {s}: the blood {u:e}");
        for (&k, &y) in model.stored.iter().zip(&stored) {
            if model.species[k] {
                let id = &model.source.state_ids[k];
                assert!(y >= 0.0, "split step {s}: {id} {y:e}");
            }
        }
        let relative = ((after - before) / before).abs();
        assert!(
            relative <= 1e-12,
            "split step {s}: the total changed by {relative:e}"
        );
    }
}

/// One split step of [`chain_model`] through `couple`, 0.5 mM of blood, the cell's kept step
/// `h`: its status and accepted step attempts.
fn split_step_from<R: CellReal>(model: &CellModel, h: f64) -> (i32, u64) {
    let integrator = HostIntegrator::<R>::new(model).unwrap();
    let mut scratch = CellScratch::new(model);
    let volume = VOXEL_UM.powi(3);
    let voxel = Voxel {
        tissue: 1.0,
        shares: SHARES,
        volume,
        storage: [POROSITY * volume, 0.0],
        mapped: &[],
    };
    let (mut u, mut register, mut h) = (R::of(0.5), 0.0, R::of(h));
    let mut stored = vec![R::default(); model.stored.len()];
    let cell = CellState {
        links: vec![LinkState {
            u: &mut u,
            register: &mut register,
        }],
        stored: &mut stored,
        h: &mut h,
    };
    let coupled = couple(model, &integrator, 0.0, SPLIT, voxel, cell, &mut scratch);
    (coupled.status, coupled.accepted)
}

#[test]
fn a_kept_step_below_the_smallest_step_of_the_split_step_still_steps() {
    // The step a cell keeps between split steps is passed back to the integrator as its first
    // step; one below the split step's smallest step (1e-10 of it, so after a shorter split
    // step or a small accepted step) starts at that smallest step (sbmlsim-core 0.72.3) instead
    // of failing the voxel before its first step. 1e-15 is below it in any time unit of the
    // model.
    let model = chain_model();
    assert!(1e-15 < 1e-10 * SPLIT / model.time_unit_s);
    for (precision, (status, accepted)) in [
        ("double", split_step_from::<f64>(&model, 1e-15)),
        ("single", split_step_from::<f32>(&model, 1e-15)),
    ] {
        eprintln!("{precision}: status {status}, accepted {accepted}");
        assert_eq!(status, 0, "{precision}");
        assert!(accepted > 0, "{precision}");
    }
}

/// The gadoxetate models with their phases: the plain model of set 10's study (blood 0.15, no
/// bile) and the variant of the bile phase (blood 0.15, bile 0.005).
fn gadoxetate_models() -> [(&'static str, CellModel, PhaseShares); 2] {
    let (bile_spec, dir) = bile_cells();
    let variant = CellModel::load(&bile_spec, &common::cells::fields(), &dir).unwrap();
    let with_bile = PhaseShares {
        blood: POROSITY,
        bile: 0.005,
    };
    [
        ("plain", gadoxetate().0, SHARES),
        ("bile variant", variant, with_bile),
    ]
}

/// What one voxel did through `couple` in `R`: per state its value at the end (the blood's
/// concentration, then each stored state's concentration in its compartment, a state of a
/// compartment of a fixed size its amount in units of the voxel's volume, another state its
/// value) and the accepted and rejected step attempts.
#[derive(Debug)]
struct OneVoxel {
    values: Vec<f64>,
    accepted: u64,
    rejected: u64,
}

/// One voxel of tissue 0.9 and `h` um of `model` with the phases `shares` through `couple` in
/// `R`: 0.5 mM of blood, the cell at its start, 30 min in split steps of 5 s, the cell's step
/// kept from one to the next.
fn one_voxel<R: CellReal>(model: &CellModel, shares: PhaseShares, h: f64) -> OneVoxel {
    let integrator = HostIntegrator::<R>::new(model).unwrap();
    let mut scratch = CellScratch::new(model);
    let tissue = 0.9f32;
    let (t, volume) = (f64::from(tissue), h.powi(3));
    let voxel = Voxel {
        tissue,
        shares,
        volume,
        storage: [shares.blood * t * volume, 0.0],
        mapped: &[],
    };
    let size = |k: usize| voxel::cells::size(model, shares, k, t, volume);
    let mut stored: Vec<R> = (model.stored.iter())
        .map(|&k| match model.initial[k] {
            CellInitial::Concentration(c) => R::of(c * size(k)),
            CellInitial::Value(v) => R::of(v),
        })
        .collect();
    let (mut u, mut register, mut h) = (R::of(0.5), 0.0, R::default());
    let (mut accepted, mut rejected) = (0, 0);
    for s in 0..360 {
        let cell = CellState {
            links: vec![LinkState {
                u: &mut u,
                register: &mut register,
            }],
            stored: &mut stored,
            h: &mut h,
        };
        let t0 = SPLIT * s as f64;
        let coupled = couple(
            model,
            &integrator,
            t0,
            t0 + SPLIT,
            voxel,
            cell,
            &mut scratch,
        );
        assert_eq!(coupled.status, 0, "split step {s}");
        accepted += coupled.accepted;
        rejected += coupled.rejected;
    }
    let values = std::iter::once(u.into())
        .chain((model.stored.iter().zip(&stored)).map(|(&k, &y)| {
            let y: f64 = y.into();
            match model.compartment[k] {
                CellCompartment::Fixed(_) => y,
                _ => y / size(k),
            }
        }))
        .collect();
    OneVoxel {
        values,
        accepted,
        rejected,
    }
}

/// The largest difference of `ours` from `theirs` relative to each value of `theirs` (0 where
/// both are 0), and the place of it.
fn worst_relative(ours: &[f64], theirs: &[f64]) -> (f64, usize) {
    (ours.iter().zip(theirs).enumerate())
        .map(|(i, (&a, &b))| match (a - b).abs() {
            0.0 => (0.0, i),
            d => (d / b.abs(), i),
        })
        .fold((0.0, 0), |worst, x| if x.0 > worst.0 { x } else { worst })
}

#[test]
fn the_cells_take_the_same_steps_at_any_voxel_size() {
    // The model's compartments are the voxel's phases in units of its volume, and `cells.atol`
    // is a concentration: a voxel of 100 um and one of 400 um (64 times its volume) take the
    // same steps to the same concentrations. A compartment of a fixed size holds its litres in
    // every voxel, so its state is compared as the amount per voxel volume, which is the same.
    for (name, model, shares) in gadoxetate_models() {
        let large = one_voxel::<f64>(&model, shares, 400.0);
        let small = one_voxel::<f64>(&model, shares, 100.0);
        let (worst, at) = worst_relative(&small.values, &large.values);
        eprintln!(
            "{name}: {} accepted, {} rejected; worst relative difference {worst:.3e} (value {at})",
            large.accepted, large.rejected
        );
        assert_eq!(
            (small.accepted, small.rejected),
            (large.accepted, large.rejected),
            "{name}"
        );
        // Exactly: the voxel's size enters no operation of the step.
        assert_eq!(
            small.values, large.values,
            "{name}: {worst:e} at value {at}"
        );
    }
}

#[test]
fn the_float_cells_hold_at_20_um() {
    // A voxel of 20 um (8e-12 L, the blood about 1e-12 L, its amounts about 1e-12 mmol) in
    // single precision at rtol 1e-4: its concentrations follow those in double to 1e-3, and it
    // takes the steps the voxel of 400 um takes in single.
    for (name, model, shares) in gadoxetate_models() {
        let single = CellModel {
            rtol: 1e-4,
            ..model.clone()
        };
        let small = one_voxel::<f32>(&single, shares, 20.0);
        let large = one_voxel::<f32>(&single, shares, 400.0);
        let double = one_voxel::<f64>(&model, shares, 20.0);
        let (worst, at) = worst_relative(&small.values, &double.values);
        eprintln!(
            "{name}: single {} accepted, {} rejected; worst relative difference from double \
             {worst:.3e} (value {at})",
            small.accepted, small.rejected
        );
        assert_eq!(
            (small.accepted, small.rejected),
            (large.accepted, large.rejected),
            "{name}"
        );
        assert!(worst <= 1e-3, "{name}: {worst:e} at value {at}");
    }
}

#[test]
fn a_bile_compartment_needs_a_bile_share_of_the_tissue() {
    // The variant's bile compartment is the bile's share of the tissue: cells without bile are
    // refused, and so are shares which leave the hepatocytes nothing.
    let (problem, flow) = tissue_box(|_| 1.0);
    let (spec, dir) = bile_cells();
    let model = Arc::new(CellModel::load(&spec, &common::cells::fields(), &dir).unwrap());
    for (bile, expected) in [
        (
            0.0,
            "the cell model's bile compartment 'Vbi' (cells.volumes.bile)",
        ),
        (0.85, "leave the hepatocytes no share of the tissue"),
        (1.0, "the bile's share of the tissue must be in [0, 1)"),
        (f64::NAN, "the bile's share of the tissue must be in [0, 1)"),
    ] {
        let mut transport = closed(&problem, &flow, 0.5, 1);
        let error = Cells::new(
            Arc::clone(&model),
            &mut [&mut transport],
            bile,
            1,
            Precision::Double,
            None,
        )
        .unwrap_err();
        let message = error.to_string();
        eprintln!("{bile}: {message}");
        assert!(
            matches!(error, VoxelError::Contract(_)) && message.contains(expected),
            "{message}"
        );
    }
    let mut transport = closed(&problem, &flow, 0.5, 1);
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut transport],
        0.005,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    split_step(&mut transport, &mut cells, 0.0, SPLIT).unwrap();
}

#[test]
fn two_links_keep_every_voxel_closed() {
    // The variant of the bile phase linked to the blood and the bile, each voxel alone through
    // `couple` in double: random blood, bile and amounts in the cell, one split step. The law of
    // the links' total in mmol, the blood's and the bile's amounts and the cell's states, is the
    // same after the step to 1e-15 of itself; and the bile's amount after is the model's bile
    // species as the integrator and the projection left it, `volume y[bile] T / s` (its
    // concentration that over its storage), bit for bit: the point integrated and projected here
    // as `couple` does it.
    let (spec, dir) = two_links();
    let model = CellModel::load(&spec, &fields(), &dir).unwrap();
    let (blood_link, bile_link) = (model.links[0].state, model.links[1].state);
    let law = model.links[0].law.unwrap();
    let volume = VOXEL_UM.powi(3);
    let fractions = tissue_fractions();
    let integrator = HostIntegrator::<f64>::new(&model).unwrap();
    let mut scratch = CellScratch::new(&model);
    let m = model.stored.len();
    let n = fractions.len();
    let random = random_state(n * (m + 2), 23);
    let atol = model.integration_atol(BILE_SHARES);
    // The law's total in mmol: its states in units of the voxel's volume, the links' from their
    // fields' amounts.
    let total = |amount: f64, bile: f64, stored: &[f64]| {
        let mut sum = weight(&model, law, blood_link) * amount / volume
            + weight(&model, law, bile_link) * bile / volume;
        for (j, &k) in model.stored.iter().enumerate() {
            sum += weight(&model, law, k) * stored[j];
        }
        physical(sum, volume)
    };
    let (mut worst, mut uptake) = (0.0f64, 0.0f64);
    for (i, &t) in fractions.iter().enumerate() {
        let t32 = t as f32;
        let (storage, bile_storage) = (
            POROSITY * f64::from(t32) * volume,
            BILE * f64::from(t32) * volume,
        );
        let (mut u, mut ub) = (random[i], random[n + i]);
        let mut stored: Vec<f64> = (model.stored.iter().enumerate())
            .map(|(j, &k)| match model.species[k] {
                true => 0.1 * t * random[2 * n + i * m + j],
                false => 0.0,
            })
            .collect();
        let before = total(storage * u, bile_storage * ub, &stored);
        // The point as `couple` integrates it.
        let mut y = vec![0.0; model.source.state_ids.len()];
        for (j, &k) in model.stored.iter().enumerate() {
            y[k] = stored[j];
        }
        y[blood_link] = storage * u / volume;
        y[bile_link] = bile_storage * ub / volume;
        let p: Vec<f64> = model
            .point(BILE_SHARES, f64::from(t32), volume, &[])
            .collect();
        let law_of = |y: &[f64]| -> f64 {
            (model.laws[law].states.iter())
                .map(|&(k, w)| w * y[k])
                .sum()
        };
        let law_total = law_of(&y);
        let mut h_of = 0.0;
        let span = SPLIT / model.time_unit_s;
        let run = integrator.integrate(
            [0.0, span],
            &mut y,
            &p,
            &mut h_of,
            model.rtol,
            atol,
            model.max_steps,
        );
        assert_eq!(run.status, 0, "voxel {i}");
        for (value, &species) in y.iter_mut().zip(&model.species) {
            if species && *value < 0.0 {
                *value = 0.0;
            }
        }
        let sum = law_of(&y);
        let projected = if sum > 0.0 {
            y[bile_link] * (law_total / sum)
        } else {
            y[bile_link]
        };
        let after_bile = volume * projected;
        let expected_ub = if after_bile <= 0.0 {
            0.0
        } else {
            after_bile / bile_storage
        };

        let (mut register, mut bile_register, mut h) = (0.0, 0.0, 0.0);
        let voxel = Voxel {
            tissue: t32,
            shares: BILE_SHARES,
            volume,
            storage: [storage, bile_storage],
            mapped: &[],
        };
        let cell = CellState {
            links: vec![
                LinkState {
                    u: &mut u,
                    register: &mut register,
                },
                LinkState {
                    u: &mut ub,
                    register: &mut bile_register,
                },
            ],
            stored: &mut stored,
            h: &mut h,
        };
        let coupled = couple(&model, &integrator, 0.0, SPLIT, voxel, cell, &mut scratch);
        assert_eq!(coupled.status, 0, "voxel {i}");
        assert_eq!(
            ub.to_bits(),
            expected_ub.to_bits(),
            "voxel {i}: the bile {ub:e}, the model's {expected_ub:e}"
        );
        assert!(
            u >= 0.0 && ub >= 0.0 && stored.iter().all(|&y| y >= 0.0),
            "voxel {i}"
        );
        let after = total(storage * u, bile_storage * ub, &stored);
        worst = worst.max(((after - before) / before).abs());
        uptake = uptake.max((bile_storage * ub - bile_storage * random[n + i]).abs());
    }
    eprintln!("per voxel: worst relative change of the law's total {worst:.3e}");
    assert!(uptake > 0.0, "the bile took nothing from the cells");
    assert!(worst <= 1e-15, "{worst:e}");

    // All voxels of the box through the cells, the blood's and the bile's fields closed but for
    // the cells: the law's amount, the blood's, the bile's and the cells', closes.
    let (problem, flow) = tissue_box(|i| fractions[i]);
    let mut blood = closed(&problem, &flow, 0.0, 1);
    blood.set_state(&random_state(blood.cells(), 13)).unwrap();
    let bile_problem = bile_of(&problem);
    let bile_plan = plan_at(
        &bile_problem,
        &flow,
        &still_bile(0.3),
        &VoxelOptions::default(),
        SPLIT,
    );
    let mut bile = Transport::new(bile_plan, 1).unwrap();
    let model = Arc::new(model);
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut [&mut blood, &mut bile],
        BILE,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    let all = |blood: &Transport, bile: &Transport, cells: &Cells| {
        blood.amounts().unwrap().tissue
            + model.link_weight(1) * bile.amounts().unwrap().tissue
            + cells.amounts().unwrap().coupled[0]
    };
    let before = all(&blood, &bile, &cells);
    let bile_before = bile.amounts().unwrap().tissue;
    for s in 0..3 {
        let t = SPLIT * s as f64;
        blood.advance(t + SPLIT / 2.0).unwrap();
        bile.advance(t + SPLIT / 2.0).unwrap();
        cells
            .step(&mut [&mut blood, &mut bile], t, t + SPLIT)
            .unwrap();
        blood.advance(t + SPLIT).unwrap();
        bile.advance(t + SPLIT).unwrap();
    }
    let after = all(&blood, &bile, &cells);
    let relative = ((after - before) / before).abs();
    let bile_after = bile.amounts().unwrap().tissue;
    eprintln!(
        "the box: relative change of the law's total {relative:.3e}; the bile's amount \
         {bile_before:.6e} -> {bile_after:.6e} mM um^3"
    );
    assert!(bile_after > bile_before, "the cells excreted nothing");
    assert!(relative <= 1e-12, "{relative:e}");
    // The cells step with the bile of their transport alone, and with a bile with a bile link.
    let error = cells.step(&mut [&mut blood], 15.0, 20.0).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("the cells step with the fields of the transports they were made for"),
        "{error}"
    );
}

/// The SPT model of the lobule studies, `S_ext` linked to `S` and `P_ext` to `P`.
fn spt_model() -> CellModel {
    spt_model_with(&[])
}

/// What [`projected`] gives of one voxel: the states after the integration and the projection,
/// the total of each law before, and the least species state the integration left (below 0 where
/// it undershot, before the clamp).
struct Projected {
    y: Vec<f64>,
    totals: Vec<f64>,
    least: f64,
}

/// One voxel of `model` through the integration and the projection of `couple` over `span_s` s,
/// in double: from its fields' amounts `amounts` (one per link) and its stored states `stored`,
/// the voxel `voxel`. The projection scales every state of a law but its closing link.
fn projected(
    model: &CellModel,
    integrator: &HostIntegrator<f64>,
    voxel: Voxel,
    amounts: &[f64],
    stored: &[f64],
    span_s: f64,
) -> Projected {
    let volume = voxel.volume;
    let mut y = vec![0.0; model.source.state_ids.len()];
    for (&k, &value) in model.stored.iter().zip(stored) {
        y[k] = value;
    }
    for (link, &amount) in model.links.iter().zip(amounts) {
        y[link.state] = amount / volume;
    }
    let totals: Vec<f64> = (model.laws.iter())
        .map(|law| law.states.iter().map(|&(k, w)| w * y[k]).sum())
        .collect();
    let p: Vec<f64> =
        (model.point(voxel.shares, f64::from(voxel.tissue), volume, voxel.mapped)).collect();
    let mut h = 0.0;
    let run = integrator.integrate(
        [0.0, span_s / model.time_unit_s],
        &mut y,
        &p,
        &mut h,
        model.rtol,
        model.integration_atol(voxel.shares),
        model.max_steps,
    );
    assert_eq!(run.status, 0);
    let mut least = f64::INFINITY;
    for (value, &species) in y.iter_mut().zip(&model.species) {
        if species {
            least = least.min(*value);
            if *value < 0.0 {
                *value = 0.0;
            }
        }
    }
    for (law, &total) in model.laws.iter().zip(&totals) {
        let sum: f64 = law.states.iter().map(|&(k, w)| w * y[k]).sum();
        let closing = law.closing.map(|c| model.links[c].state);
        if sum > 0.0 {
            for &(k, _) in &law.states {
                if Some(k) != closing {
                    y[k] *= total / sum;
                }
            }
        }
    }
    Projected { y, totals, least }
}

/// One closed voxel of the SPT model through `couple` in double over `span_s` s from the
/// fields `s` and `p` mM: the fields' concentrations after, the stored states after, what
/// [`projected`] gives of the same voxel, and the voxel.
fn spt_voxel(
    model: &CellModel,
    s: f64,
    p: f64,
    span_s: f64,
) -> ([f64; 2], Vec<f64>, Projected, Voxel<'_>) {
    let integrator = HostIntegrator::<f64>::new(model).unwrap();
    let mut scratch = CellScratch::new(model);
    let volume = VOXEL_UM.powi(3);
    let tissue = 0.9f32;
    let storage = POROSITY * f64::from(tissue) * volume;
    let voxel = Voxel {
        tissue,
        shares: SHARES,
        volume,
        storage: [storage, 0.0],
        mapped: &[],
    };
    let mut stored = started(model, voxel);
    let reference = projected(
        model,
        &integrator,
        voxel,
        &[storage * s, storage * p],
        &stored,
        span_s,
    );
    let (mut u_s, mut u_p, mut h) = (s, p, 0.0);
    let (mut r_s, mut r_p) = (0.0, 0.0);
    let cell = CellState {
        links: vec![
            LinkState {
                u: &mut u_s,
                register: &mut r_s,
            },
            LinkState {
                u: &mut u_p,
                register: &mut r_p,
            },
        ],
        stored: &mut stored,
        h: &mut h,
    };
    let coupled = couple(model, &integrator, 0.0, span_s, voxel, cell, &mut scratch);
    assert_eq!(coupled.status, 0);
    assert_eq!((r_s, r_p), (0.0, 0.0), "no registers in double");
    ([u_s, u_p], stored, reference, voxel)
}

/// The stored states of a cell of `model` at its start in the voxel `voxel` of the phases
/// [`SHARES`]: a species at its initial concentration times its compartment's size, another state
/// at its value.
fn started(model: &CellModel, voxel: Voxel) -> Vec<f64> {
    let t = f64::from(voxel.tissue);
    (model.stored.iter())
        .map(|&k| match model.initial[k] {
            CellInitial::Concentration(c) => {
                c * voxel::cells::size(model, SHARES, k, t, voxel.volume)
            }
            CellInitial::Value(v) => v,
        })
        .collect()
}

/// The law of the SPT model's links, `S_ext + S + P + P_ext`, in mM um^3 of the voxel `voxel`:
/// the fields `fields` (mM) in its blood and the stored states `stored`.
fn spt_law(model: &CellModel, voxel: Voxel, fields: [f64; 2], stored: &[f64]) -> f64 {
    let law = model.links[0].law.unwrap();
    let mut total = 0.0;
    for (l, &u) in fields.iter().enumerate() {
        total += weight(model, law, model.links[l].state) * voxel.storage[0] * u;
    }
    for (&k, &y) in model.stored.iter().zip(stored) {
        total += weight(model, law, k) * voxel.volume * y;
    }
    total
}

#[test]
fn two_blood_links_keep_each_field_and_the_law() {
    // One closed voxel of the SPT model, S 5 mM and P 0 in its blood, 120 s in double: the cells
    // take up S and give P back to the blood. The law of the two links, S_ext + S + P + P_ext,
    // holds to 1e-15 of itself; P, which does not close the law, takes the model's P_ext as it
    // is, `volume y[P_ext]` (its concentration that over its storage), bit for bit; S takes what
    // the law leaves.
    let model = spt_model();
    let (after, stored, Projected { y, totals, .. }, voxel) = spt_voxel(&model, 5.0, 0.0, 120.0);
    let before = spt_law(&model, voxel, [5.0, 0.0], &started(&model, voxel));
    let law = model.links[0].law.unwrap();
    assert!(
        ((totals[law] * voxel.volume - before) / before).abs() <= 1e-15,
        "the law's total before"
    );
    let after_law = spt_law(&model, voxel, after, &stored);
    let relative = ((after_law - before) / before).abs();
    eprintln!(
        "S {:.6e} mM, P {:.6e} mM after 120 s; the law {before:.9e} -> {after_law:.9e} \
         ({relative:.3e})",
        after[0], after[1]
    );
    assert!(after[1] > 0.0, "the cells gave no P to the blood");
    assert!(after[0] < 5.0, "the cells took no S");
    assert!(relative <= 1e-15, "{relative:e}");
    let p_ext = model.links[1].state;
    let expected = voxel.volume * y[p_ext] / voxel.storage[0];
    assert_eq!(
        after[1].to_bits(),
        expected.to_bits(),
        "P: {:e} against {expected:e}",
        after[1]
    );
}

#[test]
fn the_closing_link_at_0_keeps_the_law() {
    // Review Focus 2: no S in the voxel's blood and 5 mM of P, which the cells take up and give
    // back: the law's pool sits in P, and the remainder S_ext takes, `volume (T - S - P -
    // P_ext')`, is rounding about 0. It is at least -1e-15 of the pool, a remainder below 0 is
    // read as 0 (S's concentration 0, never below; its exchange, its amount before less after,
    // is then 0 - 0); the law holds to 1e-15 of the pool.
    let model = spt_model();
    let (after, stored, Projected { y, totals, .. }, voxel) = spt_voxel(&model, 0.0, 5.0, 120.0);
    let law = model.links[0].law.unwrap();
    let total = totals[law];
    let s_ext = model.links[0].state;
    let mut rest = 0.0;
    for &(k, w) in &model.laws[law].states {
        if k != s_ext {
            rest += w * y[k];
        }
    }
    let remainder = voxel.volume * (total - rest) / weight(&model, law, s_ext);
    eprintln!(
        "the remainder of S {remainder:.3e} mM um^3 against the pool {:.6e}; S after {:e} mM",
        voxel.volume * total,
        after[0]
    );
    assert!(
        remainder >= -1e-15 * voxel.volume * total,
        "{remainder:e} against {:e}",
        voxel.volume * total
    );
    assert!(after[0] >= 0.0, "{}", after[0]);
    let expected = if remainder <= 0.0 {
        0.0
    } else {
        remainder / voxel.storage[0]
    };
    assert_eq!(after[0].to_bits(), expected.to_bits(), "S: {:e}", after[0]);
    let before = spt_law(&model, voxel, [0.0, 5.0], &started(&model, voxel));
    let after_law = spt_law(&model, voxel, after, &stored);
    let relative = ((after_law - before) / before).abs();
    assert!(relative <= 1e-15, "{relative:e}");
}

#[test]
fn a_closing_link_drained_below_0_keeps_the_law() {
    // Important 1 of PR 1's review: S used up in the blood, the lobule's usual regime, and a
    // conversion fast enough (S2PT 100 mmol/min/l) that Rodas3 undershoots a species of the law
    // below 0 in one split step. The clamp raises the law's sum s above its total T. Were the
    // projection to scale only the cell's states, P_ext (a link that does not close) would keep
    // its share of the excess, S_ext's remainder (T S_ext - P_ext (s - T)) / s go below 0, and
    // its reading as 0 create P_ext (s - T) / s (1e-12 of the law). Each law state but the
    // closing link scaled by T / s leaves it T S_ext / s >= 0: the law holds to 1e-15.
    let model = spt_model_with(&[("S2PT_Vmax", 1e2)]);
    for s in [1e-5, 1e-4] {
        let (after, stored, projected, voxel) = spt_voxel(&model, s, 5.0, SPLIT);
        let before = spt_law(&model, voxel, [s, 5.0], &started(&model, voxel));
        let after_law = spt_law(&model, voxel, after, &stored);
        let relative = ((after_law - before) / before).abs();
        eprintln!(
            "S {s:e} mM: the least species {:.3e} mM, S after {:e} mM, the law {relative:.3e}",
            projected.least, after[0]
        );
        assert!(
            projected.least < 0.0,
            "S {s:e} mM: no species went below 0, the case does not test the clamp"
        );
        assert!(after[0] >= 0.0 && after[1] >= 0.0, "{after:?}");
        assert!(relative <= 1e-15, "S {s:e} mM: {relative:e}");
    }
}

/// The SPT study mapped to the 2D lobule at 10 um, its cell parameters as `change` leaves them:
/// the voxels, the cell model, and the transports of `S` and `P` (the study's fields at its step,
/// the lobule's perfusion in double) on one thread.
fn spt_lobule_at_10_um(
    change: impl FnOnce(&mut Vec<CellParameter>),
) -> (LobuleVoxels, Arc<CellModel>, Vec<Transport>) {
    let (_, voxels, problem, mut study) = common::lobule::spt_lobule(10.0);
    let cells = study.cells.as_mut().unwrap();
    change(&mut cells.parameters);
    let model = CellModel::load(cells, &study.fields, &common::lobule::lobules_dir()).unwrap();
    let cpu = Device::Cpu { threads: 1 };
    let flow = common::lobule::on_one_thread(|| {
        perfusion::solve(&problem, &cpu, Precision::Double, PERFUSION_RTOL).unwrap()
    });
    let transports = (study.fields.iter())
        .map(|f| {
            let plan = plan_at(&problem, &flow, f, &VoxelOptions::default(), study.time.dt);
            Transport::new(plan, 1).unwrap()
        })
        .collect();
    (voxels, Arc::new(model), transports)
}

/// The CPU cells of [`spt_lobule_at_10_um`] on one thread, over the voxels' zonation.
fn zonated_cells(change: impl FnOnce(&mut Vec<CellParameter>)) -> (LobuleVoxels, Cells) {
    let (voxels, model, mut transports) = spt_lobule_at_10_um(change);
    let mut linked: Vec<&mut Transport> = transports.iter_mut().collect();
    let cells = Cells::new(
        model,
        &mut linked,
        0.0,
        1,
        Precision::Double,
        Some(&voxels.zonation),
    )
    .unwrap();
    (voxels, cells)
}

/// The zonations of the voxels holding a cell, each with its voxel, checking that the values of
/// the mapped parameters `mapped` are NaN together in every other voxel.
fn zonation_of_cells(voxels: &LobuleVoxels, mapped: &[Vec<f64>]) -> Vec<(usize, f64)> {
    let mut held = Vec::new();
    for (v, &z) in voxels.zonation.iter().enumerate() {
        let nan = mapped.iter().filter(|m| m[v].is_nan()).count();
        assert!(nan == 0 || nan == mapped.len(), "voxel {v}: {nan} NaN");
        let free = voxels.held_tag[v] == 0 && voxels.fractions.tissue(v) > 0.0;
        assert_eq!(nan == 0, free, "voxel {v}: a cell where it is free tissue");
        if nan == 0 {
            held.push((v, f64::from(z)));
        }
    }
    held
}

#[test]
fn a_zonated_parameter_takes_its_table_at_each_voxel() {
    // The SPT study on the 2D lobule at 10 um: `pattern` 7, `position` the table [[0, 0], [1, 1]]
    // over the zonation and `protein_ext` [[0, 0.1], [1, 1]]. Each cell takes the tables at its
    // voxel's zonation (the lobules' position at its centre, the finite elements' element mean
    // taken at the voxel's own value): `position` the zonation itself, `protein_ext` 0.1 + 0.9 z;
    // a voxel without a cell (a vein's, or no tissue) holds none. The point of a voxel puts each
    // value in its parameter's place, beside the constant `pattern`.
    let (voxels, cells) = zonated_cells(|_| {});
    let model = cells.model();
    assert_eq!(model.parameters[0], CellParameterValue::Constant(7.0));
    assert!(matches!(
        model.parameters[1],
        CellParameterValue::Mapped { .. }
    ));
    let mapped = cells.mapped_values().unwrap();
    assert_eq!(mapped.len(), 2, "position and protein_ext");
    let held = zonation_of_cells(&voxels, &mapped);
    let (low, high) = held
        .iter()
        .fold((1.0f64, 0.0f64), |(lo, hi), &(_, z)| (lo.min(z), hi.max(z)));
    eprintln!("{} cells, zonation from {low} to {high}", held.len());
    assert!(held.len() > 1000 && low < 0.1 && high > 0.9, "{low} {high}");
    for &(v, z) in &held {
        assert_eq!(mapped[0][v].to_bits(), z.to_bits(), "position at voxel {v}");
        let protein = 0.1 + 0.9 * z;
        assert!(
            (mapped[1][v] - protein).abs() <= 1e-15,
            "protein_ext at voxel {v}: {} against {protein}",
            mapped[1][v]
        );
    }
    let shares = PhaseShares {
        blood: 0.15,
        bile: 0.0,
    };
    let point: Vec<f64> = model.point(shares, 1.0, 1e3, &[0.25, 0.75]).collect();
    let ids = &model.source.parameter_ids;
    let at = |id: &str| point[ids.iter().position(|p| p == id).unwrap()];
    assert_eq!(
        (at("pattern"), at("position"), at("protein_ext")),
        (7.0, 0.25, 0.75)
    );
}

#[test]
fn replace_takes_its_value_above_the_threshold_per_voxel() {
    // `protein_ext` replaced above the zonation 0.5 by the table [[0, 2], [1, 3]], and `pattern`,
    // a number, replaced above 0.75 by 9: a number with a replace is mapped too. Each cell takes
    // the replace where its voxel's zonation is above the threshold (the finite elements' `mean
    // > above`), the value elsewhere.
    let replace = |above: f64, value: Coefficient| {
        Some(Replace {
            map: "zonation".into(),
            above,
            value,
        })
    };
    let (voxels, cells) = zonated_cells(|parameters| {
        parameters[0].replace = replace(0.75, Coefficient::Constant(9.0));
        parameters[2].replace = replace(
            0.5,
            Coefficient::Table(Table {
                map: "zonation".into(),
                points: vec![[0.0, 2.0], [1.0, 3.0]],
            }),
        );
    });
    let mapped = cells.mapped_values().unwrap();
    assert_eq!(mapped.len(), 3, "pattern, position and protein_ext");
    let held = zonation_of_cells(&voxels, &mapped);
    let above = |a: f64| held.iter().filter(|&&(_, z)| z > a).count();
    eprintln!(
        "{} cells, {} above 0.5, {} above 0.75",
        held.len(),
        above(0.5),
        above(0.75)
    );
    assert!(above(0.75) > 0 && above(0.5) > above(0.75) && above(0.5) < held.len());
    for &(v, z) in &held {
        let pattern = if z > 0.75 { 9.0 } else { 7.0 };
        assert_eq!(mapped[0][v], pattern, "pattern at voxel {v}, zonation {z}");
        let protein = if z > 0.5 { 2.0 + z } else { 0.1 + 0.9 * z };
        assert!(
            (mapped[2][v] - protein).abs() <= 1e-15,
            "protein_ext at voxel {v}, zonation {z}: {} against {protein}",
            mapped[2][v]
        );
    }
}

#[test]
fn mapped_parameters_need_a_map_value_of_every_voxel() {
    // Cells of a model with tables over the zonation take its value per voxel of the grid: none,
    // or the values of another grid, are refused naming the parameters. A model without tables
    // takes none.
    let (voxels, model, mut transports) = spt_lobule_at_10_um(|_| {});
    let mut linked: Vec<&mut Transport> = transports.iter_mut().collect();
    let new = |linked: &mut [&mut Transport], map: Option<&[f32]>| {
        let double = Precision::Double;
        Cells::new(Arc::clone(&model), linked, 0.0, 1, double, map).unwrap_err()
    };
    let error = new(&mut linked, None).to_string();
    assert!(
        error.contains(
            "the cells' parameters 'position', 'protein_ext' are tables over a map: the cells \
             take its value in every voxel of the grid, got none"
        ),
        "{error}"
    );
    let short = &voxels.zonation[1..];
    let error = new(&mut linked, Some(short)).to_string();
    assert!(
        error.contains(&format!(
            "got {} values for {} voxels",
            short.len(),
            voxels.zonation.len()
        )),
        "{error}"
    );
    let (_, plain, _) = spt_lobule_at_10_um(|parameters| {
        parameters.retain(|p| matches!(p.value, Coefficient::Constant(_)));
    });
    let cells = Cells::new(plain, &mut linked, 0.0, 1, Precision::Double, None).unwrap();
    assert!(cells.mapped_values().unwrap().is_empty());
}

/// The SPT study mapped to the 2D lobule at 10 um with its cell parameters as `change` leaves
/// them, its cell model and its fields `S` at 5 mM and `P` at 0 mM, neither flowing nor
/// diffusing, on one thread: each cell exchanges with its own voxel alone.
fn closed_spt_lobule(
    change: impl FnOnce(&mut Vec<CellParameter>),
) -> (LobuleVoxels, Arc<CellModel>, Vec<Transport>) {
    let (_, voxels, problem, mut study) = common::lobule::spt_lobule(10.0);
    let cells = study.cells.as_mut().unwrap();
    change(&mut cells.parameters);
    let model = CellModel::load(cells, &study.fields, &common::lobule::lobules_dir()).unwrap();
    let cpu = Device::Cpu { threads: 1 };
    let flow = common::lobule::on_one_thread(|| {
        perfusion::solve(&problem, &cpu, Precision::Double, PERFUSION_RTOL).unwrap()
    });
    let transports = [("S", 5.0), ("P", 0.0)]
        .map(|(id, initial)| {
            let still = contracts::FieldSpec {
                id: id.into(),
                ..still_field(initial)
            };
            let plan = plan_at(&problem, &flow, &still, &VoxelOptions::default(), SPLIT);
            Transport::new(plan, 1).unwrap()
        })
        .into();
    (voxels, Arc::new(model), transports)
}

/// The stored states per voxel of the cells of `model` over `transports` after three split steps
/// of the study's 120 s, their mapped parameters at the value of `map` in each cell's voxel.
fn stepped_states(
    model: &Arc<CellModel>,
    transports: &mut [Transport],
    map: Option<&[f32]>,
) -> Vec<Vec<f64>> {
    let mut linked: Vec<&mut Transport> = transports.iter_mut().collect();
    let mut cells = Cells::new(
        Arc::clone(model),
        &mut linked,
        0.0,
        1,
        Precision::Double,
        map,
    )
    .unwrap();
    for s in 0..3 {
        let t = 120.0 * f64::from(s);
        for transport in linked.iter_mut() {
            transport.advance(t + 60.0).unwrap();
        }
        cells.step(&mut linked, t, t + 120.0).unwrap();
        for transport in linked.iter_mut() {
            transport.advance(t + 120.0).unwrap();
        }
    }
    cells.stored().unwrap()
}

#[test]
fn a_cell_steps_with_the_values_of_its_own_voxel() {
    // The SPT study on the 2D lobule at 10 um, its fields closed (no flow, no diffusion): each
    // cell steps with its own voxel's values of `position` and `protein_ext`. The cells of the
    // voxel of the lowest and of the highest zonation are each the bits of a cell whose two
    // parameters are the numbers of that voxel's values, after three split steps of 120 s; the two
    // voxels' cells differ. So the cells on the CPU read the values of their own voxel, not of
    // another cell's.
    let (voxels, mapped_model, mut transports) = closed_spt_lobule(|_| {});
    let mapped = {
        let mut linked: Vec<&mut Transport> = transports.iter_mut().collect();
        let map = Some(voxels.zonation.as_slice());
        let cells = Cells::new(
            Arc::clone(&mapped_model),
            &mut linked,
            0.0,
            1,
            Precision::Double,
            map,
        )
        .unwrap();
        cells.mapped_values().unwrap()
    };
    let states = stepped_states(&mapped_model, &mut transports, Some(&voxels.zonation));
    let cells = zonation_of_cells(&voxels, &mapped);
    let lowest = cells.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
    let highest = cells.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
    let at = |v: usize| -> Vec<u64> { states.iter().map(|s| s[v].to_bits()).collect() };
    for v in [lowest, highest] {
        let (position, protein) = (mapped[0][v], mapped[1][v]);
        let (_, constant_model, mut constant) = closed_spt_lobule(|parameters| {
            for parameter in parameters.iter_mut() {
                let value = match parameter.id.as_str() {
                    "position" => position,
                    "protein_ext" => protein,
                    _ => continue,
                };
                parameter.value = Coefficient::Constant(value);
            }
        });
        assert_eq!(constant_model.mapped_count(), 0, "numbers alone");
        let theirs = stepped_states(&constant_model, &mut constant, None);
        let bits: Vec<u64> = theirs.iter().map(|s| s[v].to_bits()).collect();
        eprintln!(
            "voxel {v}: zonation {}, position {position}, protein_ext {protein}: {:?}",
            voxels.zonation[v],
            states.iter().map(|s| s[v]).collect::<Vec<_>>()
        );
        assert_eq!(
            at(v),
            bits,
            "the cell of voxel {v} and the numbers of its voxel"
        );
    }
    assert_ne!(
        at(lowest),
        at(highest),
        "the lowest and the highest zonation"
    );
}

#[test]
fn the_cells_on_the_cpu_refuse_a_mapped_model_without_a_map() {
    // The CPU cells themselves, with no check of Cells::new before theirs: a model with tables
    // over the zonation and no map, or a map of another grid, is refused naming the parameters,
    // not a slice read past its end.
    let (voxels, model, transports) = closed_spt_lobule(|_| {});
    let linked: Vec<&Transport> = transports.iter().collect();
    let error = voxel::testing::cpu_cells_of(Arc::clone(&model), &linked, None).unwrap_err();
    assert!(matches!(error, VoxelError::Contract(_)), "{error}");
    assert!(
        error
            .to_string()
            .contains("'position', 'protein_ext' are tables over a map"),
        "{error}"
    );
    let short = &voxels.zonation[1..];
    let error = voxel::testing::cpu_cells_of(model, &linked, Some(short)).unwrap_err();
    assert!(error.to_string().contains("values for"), "{error}");
}
