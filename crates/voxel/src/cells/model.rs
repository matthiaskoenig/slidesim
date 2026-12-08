//! The cell model of a voxel run: the SBML model of the study's `cells` section as the CUDA
//! source of sbmlsim-core ([`sbmlsim_c::generate_cuda_model`]), a Rodas3 per point whose point
//! parameters are the model's compartments in units of the voxel's volume
//! ([`CellModel::point`]) and the study's parameters, with what the coupling needs to know of
//! its states.
//!
//! The compartments in units of the voxel's volume `h^3` give the concentrations of their sizes
//! in litres where every rate of the model is homogeneous of degree 1 in its compartments' sizes
//! and its amounts (scaling both by `c` scales the rates of its species by `c` and leaves those of
//! its other states), as a rate law proportional to its compartment's volume is: the load checks
//! it ([`CellModel::load`]).
//!
//! One species of the model, stored as its amount, is coupled to a field of the study: the
//! voxel's blood amount of the field is its state. The coupling keeps every voxel closed by the
//! conservation laws of the model: after the cells' step it projects each point back onto its
//! laws and gives the blood what the law holding the coupled species leaves for it. So that
//! species is in a law, and the laws are disjoint with coefficients `>= 0`, which makes each
//! projection a scaling of its own states.

use std::path::Path;
use std::sync::Arc;

use contracts::{CellParameter, CellsSpec, Coefficient, Precision};
use sbmlsim_abi::{Entity, EntityKind};
use sbmlsim_c::{BuildOptions, ConservationLaw, CudaSource, Library, generate_cuda_model};
use sbmlsim_ir::{Model, SelectionKind, SpeciesValue, Symbol};

use super::{LITRES_PER_UM3, PhaseShares};
use crate::VoxelError;

/// The most step attempts of the cell model of one voxel in one split step; more fail the
/// split step.
pub const CELL_MAX_STEPS: i32 = 10_000;

/// Where the value of a state of the cell model lives in a voxel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellCompartment {
    /// A species in the compartment `volumes.blood`, which is the voxel's blood.
    Blood,
    /// A species in the compartment `volumes.cells`, which is the voxel's hepatocytes.
    Cells,
    /// A species in the compartment `volumes.bile`, which is the voxel's bile.
    Bile,
    /// A species in another compartment, which no rule changes, of this size in litres (the
    /// model's default) in every voxel.
    Fixed(f64),
    /// A state which is no species (a parameter or a compartment of a rate rule, or a species
    /// stored as its concentration).
    None,
}

/// The value a state of the cell model starts at in a voxel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellInitial {
    /// A species starts at the concentration the model gives it at its defaults (its initial
    /// amount over its compartment's default size), in the voxel's compartment.
    Concentration(f64),
    /// Another state starts at this value.
    Value(f64),
}

/// The cell model of a voxel run, see the module documentation. The states are those of the
/// source, [`CudaSource::state_ids`], and so are their indices here; a law is a list of
/// `(state, coefficient)`, the states ascending.
#[derive(Debug, Clone)]
pub struct CellModel {
    /// The CUDA source, its point parameters `[volumes.blood, volumes.cells, volumes.bile (where
    /// the study gives it), the fixed compartments..., parameters' ids...]` ([`CellModel::point`]).
    pub source: CudaSource,
    /// The state of the coupled species.
    pub link: usize,
    /// The field the coupled species is.
    pub field: String,
    /// The conservation law holding `link`.
    pub law: Vec<(usize, f64)>,
    /// The other conservation laws.
    pub other_laws: Vec<Vec<(usize, f64)>>,
    /// Every state but `link`, ascending: the states a voxel stores.
    pub stored: Vec<usize>,
    /// Per state, whether it is the amount of a species.
    pub species: Vec<bool>,
    /// Per state, where it lives in a voxel.
    pub compartment: Vec<CellCompartment>,
    /// Per state, the value it starts at.
    pub initial: Vec<CellInitial>,
    /// Whether the model's bile compartment `volumes.bile` is a point parameter, the third.
    pub bile: bool,
    /// The sizes in litres (the model's defaults) of the compartments of a fixed size of the
    /// model's species, point parameters after the voxel's phases, in their order.
    pub fixed: Vec<f64>,
    /// The values of the study's parameters, in the order of `cells.parameters`.
    pub parameters: Vec<f64>,
    /// Seconds per time unit of the model.
    pub time_unit_s: f64,
    /// The relative tolerance of the integration.
    pub rtol: f64,
    /// The absolute tolerance of the integration as a concentration in mM, `cells.atol`: the
    /// integrator's is [`CellModel::integration_atol`].
    pub atol: f64,
    /// The most step attempts of the cell model of one voxel in one split step, more fail the
    /// split step; [`CELL_MAX_STEPS`] as loaded.
    pub max_steps: i32,
}

impl CellModel {
    /// The cell model of `spec`, its SBML model relative to `study_dir`: the CUDA source of the
    /// model with the point parameters `[volumes.blood, volumes.cells, volumes.bile (where
    /// given), the fixed compartments..., parameters' ids...]`, the fixed compartments those of
    /// the species of the model in no compartment of the voxel's phases, in the order of their
    /// first species.
    ///
    /// Refused ([`VoxelError::Cells`], naming the cause): a model the CUDA target refuses
    /// (events, delays, algebraic rules), with its message; a model a math of which reads the
    /// time ([`sbmlsim_abi::ModelDescription::time_dependent`]: the voxel engine integrates each
    /// split step from the model's time 0, so the model must be autonomous); a spec which
    /// couples other than one species or sets a parameter to other than a number (the guards of
    /// [`contracts::check_voxel_cells`], in its words); a coupled species which is no state, a
    /// state which stores its concentration or a species outside the blood compartment
    /// (`cells.volumes.blood`); a coupled species in no conservation law; laws with a negative
    /// coefficient or sharing a state; a species in a compartment other than those of the voxel
    /// which a rule changes or a parameter of the study sets (the voxel engine holds it at its
    /// default size); a species in a compartment of a default size which is no positive number;
    /// and a model a rate of which is not homogeneous of degree 1 in its compartments' sizes and
    /// amounts, naming the reaction or the rate rule: at a point of the voxel's phases (blood
    /// 0.15, hepatocytes 0.8, bile 0.05) and at the point of twice the compartments' sizes and
    /// amounts, the rate of each reaction and of each rate rule of an amount doubles, and that of
    /// any other rate rule stays (to rounding).
    pub fn load(spec: &CellsSpec, study_dir: &Path) -> Result<CellModel, VoxelError> {
        let path = study_dir.join(&spec.model);
        let sbml = std::fs::read_to_string(&path)
            .map_err(|e| refused(format!("cannot read {}: {e}", path.display())))?;
        // The guards of `contracts::check_voxel_cells`: the spec comes unchecked. The engine
        // couples one link, of the blood phase, until it runs the bile phase (a run refuses a
        // study with bile before it loads the model).
        let [coupled] = spec.species.as_slice() else {
            return Err(refused(format!(
                "cells.species: the voxel engine couples one species of the cell model with one \
                 field, got {}",
                spec.species.len()
            )));
        };
        let parameters = (spec.parameters.iter().enumerate())
            .map(|(i, p)| match (&p.value, &p.replace) {
                (Coefficient::Constant(value), None) => Ok(*value),
                _ => Err(refused(format!(
                    "cells.parameters[{i}] '{}': the voxel engine takes a number",
                    p.id
                ))),
            })
            .collect::<Result<Vec<f64>, VoxelError>>()?;
        let document = sbmlsim_sbml::read(&sbml).map_err(|e| refused(e.to_string()))?;
        let ir = sbmlsim_ir::build(&document).map_err(|e| refused(e.to_string()))?;
        let (blood, cells) = (&spec.volumes.blood, &spec.volumes.cells);
        let bile = spec.volumes.bile.as_ref();
        let phases: Vec<&String> = [blood, cells].into_iter().chain(bile).collect();
        let fixed_ids = fixed_compartments(&ir, &phases, &spec.parameters)?;
        let point_parameters: Vec<String> = (phases.iter().copied())
            .chain(&fixed_ids)
            .chain(spec.parameters.iter().map(|p| &p.id))
            .cloned()
            .collect();
        let source =
            generate_cuda_model(&ir, &point_parameters).map_err(|e| refused(e.to_string()))?;
        if source.description.time_dependent {
            return Err(refused(
                "the model reads the time: the voxel engine integrates each split step from the \
                 time 0 of the model, so no math of the model may read the time (a state of the \
                 rate rule 1 counts the time instead)"
                    .into(),
            ));
        }
        let states = &source.description.states;
        let link = link_state(states, &coupled.species, blood)?;
        let (law, other_laws) = laws(&source.conservation, link, &source.state_ids)?;
        let compartments = &source.description.parameters;
        let fixed = (fixed_ids.iter())
            .map(|c| default_size(compartments, c))
            .collect::<Result<Vec<f64>, VoxelError>>()?;
        let n = states.len();
        let (mut species, mut compartment, mut initial) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for state in states {
            let amount = amount_of(state);
            let place = match amount {
                None => CellCompartment::None,
                Some(c) if c == blood => CellCompartment::Blood,
                Some(c) if c == cells => CellCompartment::Cells,
                Some(c) if Some(c) == bile => CellCompartment::Bile,
                Some(c) => {
                    let at = fixed_ids.iter().position(|f| f == c);
                    CellCompartment::Fixed(fixed[at.expect("a fixed compartment of a species")])
                }
            };
            let start = match (amount, place) {
                (None, _) => CellInitial::Value(state.initial),
                (Some(_), CellCompartment::Fixed(size)) => {
                    CellInitial::Concentration(state.initial / size)
                }
                (Some(c), _) => match default_size(compartments, c) {
                    Ok(size) => CellInitial::Concentration(state.initial / size),
                    Err(_) => {
                        return Err(refused(format!(
                            "the species '{}' is in the compartment '{c}', which has no \
                             positive default size: a species of the cell model starts at its \
                             initial concentration",
                            state.id
                        )));
                    }
                },
            };
            species.push(amount.is_some());
            compartment.push(place);
            initial.push(start);
        }
        homogeneous(&ir, &source, [phases.len(), fixed_ids.len()], &parameters)?;
        Ok(CellModel {
            link,
            field: coupled.field.clone(),
            law,
            other_laws,
            stored: (0..states.len()).filter(|&k| k != link).collect(),
            species,
            compartment,
            initial,
            bile: bile.is_some(),
            fixed,
            parameters,
            time_unit_s: spec.time_unit_s,
            rtol: spec.rtol,
            atol: spec.atol,
            source,
            max_steps: CELL_MAX_STEPS,
        })
    }

    /// The point parameters of a voxel of the tissue fraction `tissue` and the phases `shares`,
    /// `volume_um3` um^3 in all, in double in the order of [`CudaSource::parameter_ids`]: the
    /// compartments in units of the voxel's volume, the blood `phi t`, the hepatocytes
    /// `(1 - phi - beta) t`, the bile `beta t` (where the model has it), each fixed compartment
    /// its litres over the voxel's, `litres / (h^3 LITRES_PER_UM3)` (so a compartment of a fixed
    /// size is that size in litres in every voxel); then the study's parameters. The CUDA kernel
    /// computes the same values with the same operations.
    pub fn point(
        &self,
        shares: PhaseShares,
        tissue: f64,
        volume_um3: f64,
    ) -> impl Iterator<Item = f64> + '_ {
        let phases = [shares.blood * tissue, shares.cells() * tissue];
        let bile = self.bile.then_some(shares.bile * tissue);
        (phases.into_iter().chain(bile))
            .chain((self.fixed.iter()).map(move |&litres| litres / (volume_um3 * LITRES_PER_UM3)))
            .chain(self.parameters.iter().copied())
    }

    /// The integrator's absolute tolerance of the amounts in units of the voxel's volume in a
    /// voxel of the phases `shares`: `cells.atol`, a concentration, times the smallest share of
    /// the tissue's phases ([`PhaseShares::least`]), the same in every voxel of a run, so that
    /// the error control does not depend on the voxel's size.
    pub fn integration_atol(&self, shares: PhaseShares) -> f64 {
        self.atol * shares.least()
    }

    /// The source compiled on the host as C++17 with `REAL` the floating type of `precision`
    /// (`#define REAL double` or `float` first), with the flags and the cache of sbmlsim-core's
    /// C target ([`BuildOptions::from_env`]) and the compiler `$CXX -x c++ -std=c++17` (`c++`
    /// where `CXX` is unset or blank): it exports [`CudaSource::point_function`], the CPU
    /// reference of the device's integration.
    pub fn host_library(&self, precision: Precision) -> Result<Arc<Library>, VoxelError> {
        let cxx = std::env::var("CXX")
            .map(|c| c.trim().to_string())
            .ok()
            .filter(|c| !c.is_empty())
            .unwrap_or_else(|| "c++".to_string());
        let options = BuildOptions {
            compiler: format!("{cxx} -x c++ -std=c++17"),
            ..BuildOptions::from_env().map_err(|e| refused(e.to_string()))?
        };
        let real = match precision {
            Precision::Double => "double",
            Precision::Single => "float",
        };
        let code = format!("#define REAL {real}\n{}", self.source.code);
        Library::build_with(&code, &options).map_err(|e| refused(e.to_string()))
    }

    /// The count of the amounts the cells sum ([`crate::cells::CellAmounts`]): one per species
    /// state they store, then the coupled field's.
    pub fn amount_count(&self) -> usize {
        1 + (self.stored.iter()).filter(|&&k| self.species[k]).count()
    }

    /// The id of the model's compartment of the cells, `cells.volumes.cells`: the second point
    /// parameter of its source.
    pub fn cells_compartment(&self) -> &str {
        &self.source.parameter_ids[1]
    }
}

/// The refusal of a cell model, its message `message`.
fn refused(message: String) -> VoxelError {
    VoxelError::Cells(message)
}

/// The compartment of `state` where it is the amount of a species.
fn amount_of(state: &Entity) -> Option<&String> {
    match &state.kind {
        EntityKind::Species {
            compartment,
            stores_concentration: false,
            ..
        } => Some(compartment),
        _ => None,
    }
}

/// The state of the coupled species `id`, which stores its amount and sits in the blood
/// compartment `blood` (`cells.volumes.blood`), the voxel's blood it exchanges with.
fn link_state(states: &[Entity], id: &str, blood: &str) -> Result<usize, VoxelError> {
    let Some(k) = states.iter().position(|s| s.id == id) else {
        return Err(refused(format!(
            "the coupled species '{id}' is no state of the model"
        )));
    };
    match &states[k].kind {
        EntityKind::Species {
            compartment,
            stores_concentration: false,
            ..
        } if compartment != blood => Err(refused(format!(
            "cells.species '{id}' is in the compartment '{compartment}', not in the blood \
             compartment '{blood}' (cells.volumes.blood)"
        ))),
        EntityKind::Species {
            stores_concentration: false,
            ..
        } => Ok(k),
        EntityKind::Species { .. } => Err(refused(format!(
            "the coupled species '{id}' is a state which stores its concentration (a species \
             of a rate rule): the voxel engine exchanges the amount of the coupled species"
        ))),
        _ => Err(refused(format!(
            "the coupled species '{id}' is no species of the model"
        ))),
    }
}

/// A conservation law: its states, ascending, and their coefficients.
type Law = Vec<(usize, f64)>;

/// The law of `laws` holding the state `link` and the other laws, which are disjoint with
/// coefficients `>= 0`; `ids` names the states.
fn laws(
    laws: &[ConservationLaw],
    link: usize,
    ids: &[String],
) -> Result<(Law, Vec<Law>), VoxelError> {
    let Some(j) = laws
        .iter()
        .position(|l| l.terms.iter().any(|&(k, _)| k == link))
    else {
        return Err(refused(format!(
            "the coupled species '{}' is in no conservation law of the model: the closed voxel \
             and the balance need its total",
            ids[link]
        )));
    };
    let written = |law: &ConservationLaw| -> String {
        law.terms
            .iter()
            .enumerate()
            .map(|(i, &(k, w))| {
                let sign = match (i, w < 0.0) {
                    (0, false) => "",
                    (0, true) => "-",
                    (_, false) => " + ",
                    (_, true) => " - ",
                };
                match w.abs() {
                    1.0 => format!("{sign}{}", ids[k]),
                    w => format!("{sign}{w} {}", ids[k]),
                }
            })
            .collect()
    };
    let disjoint = "the voxel engine projects onto disjoint laws with coefficients >= 0";
    let mut holder: Vec<Option<usize>> = vec![None; ids.len()];
    for (i, law) in laws.iter().enumerate() {
        for &(k, w) in &law.terms {
            if w < 0.0 {
                return Err(refused(format!(
                    "the conservation law {} of the model has the negative coefficient {w} of \
                     '{}': {disjoint}",
                    written(law),
                    ids[k]
                )));
            }
            if let Some(first) = holder[k] {
                return Err(refused(format!(
                    "the state '{}' is in two conservation laws of the model, {} and {}: \
                     {disjoint}",
                    ids[k],
                    written(&laws[first]),
                    written(law)
                )));
            }
            holder[k] = Some(i);
        }
    }
    let other = laws
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != j)
        .map(|(_, l)| l.terms.clone())
        .collect();
    Ok((laws[j].terms.clone(), other))
}

/// The default size of the compartment `c` among the model's parameters `compartments`, where
/// it is a positive number.
///
/// Errors: [`VoxelError::Cells`] naming the compartment.
fn default_size(compartments: &[Entity], c: &str) -> Result<f64, VoxelError> {
    let size = compartments
        .iter()
        .find(|p| p.id == c && p.kind == EntityKind::Compartment)
        .map(|p| p.initial);
    match size {
        Some(size) if size.is_finite() && size > 0.0 => Ok(size),
        _ => Err(refused(format!(
            "the compartment '{c}' of a species has no positive default size: a species of the \
             cell model starts at its initial concentration, and a compartment of a fixed size \
             keeps its default in litres"
        ))),
    }
}

/// The compartments of a fixed size of the model `ir`: those of its species stored as amounts
/// which are none of the voxel's phases `phases`, each once in the order of its first species.
/// Each is a compartment no rule changes (a parameter of the model which a change may set, not
/// a state of a rate rule or the target of an assignment rule) and no parameter of the study's
/// `parameters` sets.
///
/// Errors: [`VoxelError::Cells`] naming the species and its compartment.
fn fixed_compartments(
    ir: &Model,
    phases: &[&String],
    parameters: &[CellParameter],
) -> Result<Vec<String>, VoxelError> {
    let mut fixed: Vec<String> = Vec::new();
    for state in &ir.states {
        let sbmlsim_ir::EntityKind::Species {
            compartment,
            value: SpeciesValue::Amount,
            ..
        } = &state.kind
        else {
            continue;
        };
        let (c, constant) = match *compartment {
            Symbol::Param(i) => {
                let p = &ir.parameters[i as usize];
                let assigned = (ir.assignment_rules.iter()).any(|a| a.target == *compartment);
                let constant =
                    p.kind == sbmlsim_ir::EntityKind::Compartment && p.settable && !assigned;
                (p.id.as_str(), constant)
            }
            Symbol::State(i) => (ir.states[i as usize].id.as_str(), false),
            _ => continue,
        };
        if phases.iter().any(|&p| p == c) || fixed.iter().any(|f| f == c) {
            continue;
        }
        let species = &state.id;
        if !constant {
            return Err(refused(format!(
                "the species '{species}' is in the compartment '{c}', which a rule changes: a \
                 species of the cell model is in volumes.blood, volumes.cells, volumes.bile or \
                 a compartment no rule changes"
            )));
        }
        if parameters.iter().any(|p| p.id == c) {
            return Err(refused(format!(
                "the parameter '{c}' sets the size of the compartment of the species \
                 '{species}', which the voxel engine holds at the model's size in litres in \
                 every voxel: a parameter sets no compartment but volumes.blood, volumes.cells \
                 and volumes.bile"
            )));
        }
        fixed.push(c.to_string());
    }
    Ok(fixed)
}

/// The relative difference of two rates which [`homogeneous`] takes as equal: rounding, not a
/// rate of another degree.
const HOMOGENEITY_TOLERANCE: f64 = 1e-10;

/// Checks that every rate of the model `ir` (of the CUDA source `source`, whose first point
/// parameters are its `phases` compartments of the voxel's phases and its `fixed` compartments
/// of a fixed size, the study's parameters `parameters` after them) is
/// homogeneous of degree 1 in the compartments' sizes and the amounts: at a point of the voxel's
/// phases (blood 0.15, hepatocytes 0.8, bile 0.05 of a voxel, a fixed compartment at its
/// default) with each species at a concentration of 0.5 to 1 mM and every other state at its
/// initial value, and at the point with those sizes and amounts twice, the rate of each reaction
/// and of each rate rule of a species' amount doubles, and the rate rule of any other state
/// stays, each to [`HOMOGENEITY_TOLERANCE`] (both not finite counts as equal). Only then do the
/// compartments in units of the voxel's volume give the concentrations of their sizes in litres.
///
/// Errors: [`VoxelError::Cells`] naming the reaction or the state and the rates.
fn homogeneous(
    ir: &Model,
    source: &CudaSource,
    [phases, fixed]: [usize; 2],
    parameters: &[f64],
) -> Result<(), VoxelError> {
    let index = |id: &str| match ir.symbol(id) {
        Some(Symbol::Param(i)) => i as usize,
        _ => unreachable!("a point parameter of the source is a parameter of its model"),
    };
    let description = &source.description;
    let initial = |entities: &[Entity], id: &str, default: f64| {
        (entities.iter().find(|e| e.id == id)).map_or(default, |e| e.initial)
    };
    let mut p: Vec<f64> = (ir.parameters.iter())
        .map(|e| initial(&description.parameters, &e.id, e.default))
        .collect();
    let volumes = phases + fixed;
    let compartments: Vec<usize> = (source.parameter_ids[..volumes].iter())
        .map(|id| index(id))
        .collect();
    for (&i, share) in compartments[..phases].iter().zip([0.15, 0.8, 0.05]) {
        p[i] = share;
    }
    for (id, &value) in source.parameter_ids[volumes..].iter().zip(parameters) {
        p[index(id)] = value;
    }
    let n = ir.states.len();
    let amount = |k: usize| match &ir.states[k].kind {
        sbmlsim_ir::EntityKind::Species {
            compartment: Symbol::Param(c),
            value: SpeciesValue::Amount,
            ..
        } => Some(*c as usize),
        _ => None,
    };
    let y: Vec<f64> = (0..n)
        .map(|k| match amount(k) {
            Some(c) => (0.5 + 0.5 * k as f64 / n as f64) * p[c],
            None => initial(&description.states, &ir.states[k].id, ir.states[k].default),
        })
        .collect();
    let mut p2 = p.clone();
    for &i in &compartments {
        p2[i] = 2.0 * p[i];
    }
    let y2: Vec<f64> = (0..n)
        .map(|k| match amount(k) {
            Some(_) => 2.0 * y[k],
            None => y[k],
        })
        .collect();
    let (once, twice) = (rates(ir, y, p), rates(ir, y2, p2));
    for ((what, r1, factor), (_, r2, _)) in once.into_iter().zip(twice) {
        let expected = factor * r1;
        let equal = (!r1.is_finite() && !r2.is_finite())
            || (r2 - expected).abs() <= HOMOGENEITY_TOLERANCE * r2.abs().max(expected.abs());
        if !equal {
            return Err(refused(format!(
                "the rate of {what} is {r1:e} at a point and {r2:e} at the point of twice its \
                 compartments' sizes and amounts, not {expected:e}: the voxel engine sizes the \
                 compartments in units of the voxel's volume, which gives the concentrations \
                 of their sizes in litres only where each rate is homogeneous of degree 1 in \
                 the compartments' sizes and the amounts (a reaction's rate an amount per time, \
                 proportional to a volume)"
            )));
        }
    }
    Ok(())
}

/// The rates of the model `ir` at the states `y` and the parameters `p`, the assignment rules
/// evaluated first in their order (the model's time 0): per reaction and per rate rule of a
/// state, what it is, its rate and the factor by which it scales with the compartments' sizes
/// and the amounts ([`homogeneous`]): 2 for a reaction and a species' amount, 1 for another
/// state.
fn rates(ir: &Model, mut y: Vec<f64>, mut p: Vec<f64>) -> Vec<(String, f64, f64)> {
    fn read(y: &[f64], p: &[f64]) -> impl Fn(Symbol) -> f64 {
        move |symbol| match symbol {
            Symbol::State(i) => y[i as usize],
            Symbol::Param(i) => p[i as usize],
            Symbol::Time => 0.0,
            _ => f64::NAN,
        }
    }
    for rule in &ir.assignment_rules {
        let value = sbmlsim_ir::eval::eval(&rule.expr, &read(&y, &p));
        match rule.target {
            Symbol::State(i) => y[i as usize] = value,
            Symbol::Param(i) => p[i as usize] = value,
            _ => {}
        }
    }
    let at = read(&y, &p);
    let reactions = (ir.selections.iter())
        .filter(|s| s.kind == SelectionKind::ReactionRate)
        .map(|s| {
            let rate = sbmlsim_ir::eval::eval(&s.expr, &at);
            (format!("the reaction '{}'", s.id), rate, 2.0)
        });
    let rules = (ir.rate_rules.iter()).filter_map(|id| match ir.symbol(id) {
        Some(Symbol::State(k)) => {
            let k = k as usize;
            let factor = match &ir.states[k].kind {
                sbmlsim_ir::EntityKind::Species {
                    value: SpeciesValue::Amount,
                    ..
                } => 2.0,
                _ => 1.0,
            };
            let rate = sbmlsim_ir::eval::eval(&ir.rates[k], &at);
            Some((format!("the rate rule of '{id}'"), rate, factor))
        }
        _ => None,
    });
    reactions.chain(rules).collect()
}
