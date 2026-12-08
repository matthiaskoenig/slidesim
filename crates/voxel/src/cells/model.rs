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
use sbmlsim_ir::{Expr, Model, Op, SelectionKind, SpeciesValue, Symbol};

use super::{PhaseShares, fixed_size};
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
    /// amounts by the form of its math (a reaction's rate or a rate rule of an amount of
    /// another degree than 1, a rate rule of another state of another than 0, a threshold on an
    /// amount or a volume), naming the reaction or the rate rule.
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
        let volumes: Vec<&String> = phases.iter().copied().chain(&fixed_ids).collect();
        homogeneous(&ir, &volumes)?;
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
            .chain((self.fixed.iter()).map(move |&litres| fixed_size(litres, volume_um3)))
            .chain(self.parameters.iter().copied())
    }

    /// The integrator's absolute tolerance of the amounts in units of the voxel's volume in a
    /// voxel of the phases `shares`: `cells.atol`, a concentration, times the lesser share of the
    /// blood and the hepatocytes ([`PhaseShares::least`]), the same in every voxel of a run, so
    /// that the error control of the phases' states does not depend on the voxel's size. In a
    /// voxel of the tissue fraction `t` a phase of the share `s` takes the concentration tolerance
    /// `cells.atol least / (s t)`: at most `cells.atol / t` in the blood and the hepatocytes,
    /// `cells.atol least / (beta t)` in the bile. A compartment of a fixed size is not a phase:
    /// its size in units of the voxel's volume ([`fixed_size`]) grows as the voxel shrinks, so its
    /// states' concentration tolerance `cells.atol least / size` does depend on the voxel.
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

/// The degree of an expression of the cell model in the scale `c` of its compartments' sizes
/// and amounts ([`homogeneous`]): the expression at the sizes and amounts `c` times is `c^d`
/// times its value (for every `c > 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Degree {
    /// `c^d` times its value.
    Of(f64),
    /// The number 0, of every degree.
    Zero,
    /// A condition whose truth no scale changes.
    Truth,
}

/// Degrees which differ by less are equal: a root's fraction, not another degree.
const DEGREE_TOLERANCE: f64 = 1e-9;

/// Checks that every rate of the model `ir` is homogeneous of degree 1 in the compartments'
/// sizes and the amounts, from the form of its math: the compartments `volumes` (the voxel's
/// phases and the compartments of a fixed size, the point parameters the engine sizes in units
/// of the voxel's volume) and the species stored as amounts are of degree 1, every other value
/// of degree 0 (a parameter, a compartment of none of the species, a state which is no species
/// or stores a concentration), the number 0 of every degree, a value of an assignment rule of
/// the degree of its math; a product adds its factors' degrees, a quotient subtracts them, a
/// power of a number multiplies them, a root divides them; a sum, a difference, `abs`, `max`,
/// `min` and the values of a piecewise take the one degree of their terms; a comparison is a
/// condition no scale changes where its two sides have one degree, and so are `and`, `or`,
/// `xor`, `not` and `implies` of such conditions; any other function takes terms of degree 0
/// and is of degree 0. The rate of each reaction and of each rate rule of a species' amount is
/// of degree 1, that of a rate rule of any other state of degree 0. Only then is the model in
/// units of the voxel's volume (the scale `c = 1 / (h^3 LITRES_PER_UM3)`, 1e6 at 1000 um to
/// 1.25e11 at 20 um) the model in litres at every point: a rate of another degree, a threshold
/// on an amount or a volume (`piecewise`, `max`, `min`, a comparison with a number), a function
/// of an amount, is refused, whatever its value at a point.
///
/// Errors: [`VoxelError::Cells`] naming the reaction or the rate rule and the cause.
fn homogeneous(ir: &Model, volumes: &[&String]) -> Result<(), VoxelError> {
    let mut degrees: Vec<Option<Result<Degree, String>>> = vec![None; ir.parameters.len()];
    let mut state_degrees: Vec<Option<Result<Degree, String>>> = vec![None; ir.states.len()];
    for volume in volumes {
        if let Some(Symbol::Param(i)) = ir.symbol(volume) {
            degrees[i as usize] = Some(Ok(Degree::Of(1.0)));
        }
    }
    let amount = |state: &sbmlsim_ir::Entity| {
        matches!(
            state.kind,
            sbmlsim_ir::EntityKind::Species {
                value: SpeciesValue::Amount,
                ..
            }
        )
    };
    for (k, state) in ir.states.iter().enumerate() {
        let degree = if amount(state) { 1.0 } else { 0.0 };
        state_degrees[k] = Some(Ok(Degree::Of(degree)));
    }
    // The assignment rules in their order of dependency: each reads only what is before it.
    for rule in &ir.assignment_rules {
        let degree = {
            let read = |symbol: Symbol| symbol_degree(&degrees, &state_degrees, symbol);
            degree(&rule.expr, &read).map_err(|cause| {
                let id = &ir.entity(rule.target).id;
                format!("{cause}, in the assignment rule of '{id}'")
            })
        };
        match rule.target {
            Symbol::Param(i) => degrees[i as usize] = Some(degree),
            Symbol::State(i) => state_degrees[i as usize] = Some(degree),
            _ => {}
        }
    }
    let read = |symbol: Symbol| symbol_degree(&degrees, &state_degrees, symbol);
    let reactions = (ir.selections.iter())
        .filter(|s| s.kind == SelectionKind::ReactionRate)
        .map(|s| (format!("the reaction '{}'", s.id), &s.expr, 1.0));
    let rules = (ir.rate_rules.iter()).filter_map(|id| match ir.symbol(id) {
        Some(Symbol::State(k)) => {
            let state = &ir.states[k as usize];
            let expected = if amount(state) { 1.0 } else { 0.0 };
            Some((
                format!("the rate rule of '{id}'"),
                &ir.rates[k as usize],
                expected,
            ))
        }
        _ => None,
    });
    for (what, expr, expected) in reactions.chain(rules) {
        let cause = match degree(expr, &read) {
            Ok(Degree::Zero) => continue,
            Ok(Degree::Of(d)) if (d - expected).abs() <= DEGREE_TOLERANCE => continue,
            Ok(Degree::Of(d)) => format!("of degree {d}, not {expected},"),
            Ok(Degree::Truth) => "a condition, not a number,".to_string(),
            Err(cause) => format!("of no one degree ({cause})"),
        };
        return Err(refused(format!(
            "the rate of {what} is {cause} in the compartments' sizes and the amounts: the \
             voxel engine sizes the compartments in units of the voxel's volume, which gives the \
             concentrations of their sizes in litres only where each rate is homogeneous of \
             degree 1 in them (a reaction's rate an amount per time, proportional to a volume, \
             with no threshold on an amount or a volume)"
        )));
    }
    Ok(())
}

/// The degree of the symbol `symbol` ([`Degree`]) among those of the parameters `params` and
/// the states `states` (`None` of a parameter: of degree 0).
fn symbol_degree(
    params: &[Option<Result<Degree, String>>],
    states: &[Option<Result<Degree, String>>],
    symbol: Symbol,
) -> Result<Degree, String> {
    match symbol {
        Symbol::Param(i) => params[i as usize].clone().unwrap_or(Ok(Degree::Of(0.0))),
        Symbol::State(i) => states[i as usize].clone().unwrap_or(Ok(Degree::Of(0.0))),
        Symbol::Time => Ok(Degree::Of(0.0)),
        other => Err(format!("it reads {other:?}, which a model's math does not")),
    }
}

/// The degree of the expression `expr` ([`Degree`], [`homogeneous`]), the symbols' degrees from
/// `read`.
///
/// Errors: the cause, in words, where it has none.
fn degree(expr: &Expr, read: &impl Fn(Symbol) -> Result<Degree, String>) -> Result<Degree, String> {
    let number = |d: Degree| match d {
        Degree::Truth => Err("it computes with a condition as a number".to_string()),
        d => Ok(d),
    };
    // The one degree of terms which add, compare or bound each other.
    let one = |degrees: &[Degree], what: &str| -> Result<Degree, String> {
        let mut found = Degree::Zero;
        for &d in degrees {
            match (number(d)?, found) {
                (Degree::Zero, _) => {}
                (d, Degree::Zero) => found = d,
                (Degree::Of(a), Degree::Of(b)) if (a - b).abs() <= DEGREE_TOLERANCE => {}
                (Degree::Of(a), Degree::Of(b)) => {
                    return Err(format!("it {what} terms of the degrees {b} and {a}"));
                }
                _ => unreachable!("numbers only"),
            }
        }
        Ok(found)
    };
    let zero_degree = |d: Degree, what: &str| match number(d)? {
        Degree::Zero => Ok(()),
        Degree::Of(d) if d.abs() <= DEGREE_TOLERANCE => Ok(()),
        Degree::Of(d) => Err(format!("it takes {what} of a term of degree {d}")),
        Degree::Truth => unreachable!("numbers only"),
    };
    // The value of an exponent or a root's degree, a number of no symbol.
    let constant = |e: &Expr, what: &str| {
        let mut symbols = false;
        e.visit_symbols(&mut |_| symbols = true);
        let value = sbmlsim_ir::eval::eval(e, &|_| f64::NAN);
        match !symbols && value.is_finite() {
            true => Ok(value),
            false => Err(format!(
                "it takes {what} which is no number of a term of a degree"
            )),
        }
    };
    match expr {
        Expr::Number(n) if *n == 0.0 => Ok(Degree::Zero),
        Expr::Number(_) => Ok(Degree::Of(0.0)),
        Expr::Bool(_) => Ok(Degree::Truth),
        Expr::Symbol(symbol) => read(*symbol),
        Expr::Piecewise { pieces, otherwise } => {
            let mut values = Vec::with_capacity(pieces.len() + 1);
            for (value, condition) in pieces {
                if degree(condition, read)? != Degree::Truth {
                    return Err("it takes a piece on a condition which is no comparison".into());
                }
                values.push(degree(value, read)?);
            }
            if let Some(o) = otherwise {
                values.push(degree(o, read)?);
            }
            one(&values, "takes pieces of")
        }
        Expr::Apply { op, args } => {
            let degrees: Vec<Degree> = (args.iter())
                .map(|a| degree(a, read))
                .collect::<Result<_, _>>()?;
            match op {
                Op::Plus | Op::Minus => one(&degrees, "adds"),
                Op::Abs | Op::Max | Op::Min | Op::XorSign => one(&degrees, "bounds"),
                Op::Times => {
                    let mut sum = 0.0;
                    let mut zero = false;
                    for &d in &degrees {
                        match number(d)? {
                            Degree::Zero => zero = true,
                            Degree::Of(d) => sum += d,
                            Degree::Truth => unreachable!("numbers only"),
                        }
                    }
                    Ok(if zero { Degree::Zero } else { Degree::Of(sum) })
                }
                Op::Divide => match (number(degrees[0])?, number(degrees[1])?) {
                    (_, Degree::Zero) => Err("it divides by 0".into()),
                    (Degree::Zero, _) => Ok(Degree::Zero),
                    (Degree::Of(a), Degree::Of(b)) => Ok(Degree::Of(a - b)),
                    _ => unreachable!("numbers only"),
                },
                Op::Power => match number(degrees[0])? {
                    Degree::Of(d) if d.abs() <= DEGREE_TOLERANCE => {
                        zero_degree(degrees[1], "a power")?;
                        Ok(Degree::Of(0.0))
                    }
                    Degree::Of(d) => Ok(Degree::Of(d * constant(&args[1], "an exponent")?)),
                    _ => {
                        zero_degree(degrees[1], "a power")?;
                        Ok(Degree::Zero)
                    }
                },
                Op::Root => {
                    let (n, x) = match args.len() {
                        1 => (2.0, degrees[0]),
                        _ => (constant(&args[0], "a root's degree")?, degrees[1]),
                    };
                    match number(x)? {
                        Degree::Of(d) => Ok(Degree::Of(d / n)),
                        zero => Ok(zero),
                    }
                }
                Op::Eq | Op::Neq | Op::Gt | Op::Lt | Op::Geq | Op::Leq => {
                    one(&degrees, "compares").map(|_| Degree::Truth)
                }
                Op::And | Op::Or | Op::Xor | Op::Not | Op::Implies => {
                    match degrees.iter().all(|&d| d == Degree::Truth) {
                        true => Ok(Degree::Truth),
                        false => Err("it takes a logical operator of a number".into()),
                    }
                }
                Op::Delay => {
                    zero_degree(degrees[1], "a delay")?;
                    number(degrees[0])
                }
                _ => {
                    for &d in &degrees {
                        zero_degree(d, &format!("the function {op:?}"))?;
                    }
                    Ok(Degree::Of(0.0))
                }
            }
        }
    }
}
