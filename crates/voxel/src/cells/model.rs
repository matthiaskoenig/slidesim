//! The cell model of a voxel run: the SBML model of the study's `cells` section as the CUDA
//! source of sbmlsim-core ([`sbmlsim_c::generate_cuda`]), a Rodas3 per point whose point
//! parameters are the voxel's two compartments and the study's parameters, with what the
//! coupling needs to know of its states.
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
use sbmlsim_c::{BuildOptions, ConservationLaw, CudaSource, Library, generate_cuda};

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
    /// A species in another compartment, which no rule changes, of this size in every voxel.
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
    /// The CUDA source, its point parameters `[volumes.blood, volumes.cells, parameters' ids...]`.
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
    /// The values of the study's parameters, in the order of `cells.parameters`.
    pub parameters: Vec<f64>,
    /// Seconds per time unit of the model.
    pub time_unit_s: f64,
    /// The relative tolerance of the integration.
    pub rtol: f64,
    /// The absolute tolerance of the integration.
    pub atol: f64,
    /// The most step attempts of the cell model of one voxel in one split step, more fail the
    /// split step; [`CELL_MAX_STEPS`] as loaded.
    pub max_steps: i32,
}

impl CellModel {
    /// The cell model of `spec`, its SBML model relative to `study_dir`: the CUDA source of the
    /// model with the point parameters `[volumes.blood, volumes.cells, parameters' ids...]`.
    ///
    /// Refused ([`VoxelError::Cells`], naming the cause): a model the CUDA target refuses
    /// (events, delays, algebraic rules), with its message; a model a math of which reads the
    /// time ([`sbmlsim_abi::ModelDescription::time_dependent`]: the voxel engine integrates each
    /// split step from the model's time 0, so the model must be autonomous); a spec which
    /// couples other than one species or sets a parameter to other than a number (the guards of
    /// [`contracts::check_voxel_cells`], in its words); a coupled species which is no state, a
    /// state which stores its concentration or a species outside the blood compartment
    /// (`cells.volumes.blood`); a coupled species in no conservation law; laws with a negative
    /// coefficient or sharing a state; a species in a compartment other than the two of the
    /// voxel which a rule changes or a parameter of the study sets (the voxel engine holds it at
    /// its default size); and a species in a compartment of a default size which is no positive
    /// number.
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
        let (blood, cells) = (&spec.volumes.blood, &spec.volumes.cells);
        let point_parameters: Vec<String> = [blood, cells]
            .into_iter()
            .chain(spec.parameters.iter().map(|p| &p.id))
            .cloned()
            .collect();
        let source = generate_cuda(&sbml, &point_parameters).map_err(|e| refused(e.to_string()))?;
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
                Some(c) => {
                    let size = fixed_size(compartments, &spec.parameters, &state.id, c)?;
                    CellCompartment::Fixed(size)
                }
            };
            let start = match (amount, place) {
                (None, _) => CellInitial::Value(state.initial),
                (Some(_), CellCompartment::Fixed(size)) => {
                    CellInitial::Concentration(state.initial / size)
                }
                (Some(c), _) => CellInitial::Concentration(
                    state.initial / default_size(compartments, &state.id, c)?,
                ),
            };
            species.push(amount.is_some());
            compartment.push(place);
            initial.push(start);
        }
        Ok(CellModel {
            link,
            field: coupled.field.clone(),
            law,
            other_laws,
            stored: (0..states.len()).filter(|&k| k != link).collect(),
            species,
            compartment,
            initial,
            parameters,
            time_unit_s: spec.time_unit_s,
            rtol: spec.rtol,
            atol: spec.atol,
            source,
            max_steps: CELL_MAX_STEPS,
        })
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

/// The default size of the compartment `c` of the species `species`, among the model's
/// parameters `compartments`: a positive number, the size its initial concentration is of.
fn default_size(compartments: &[Entity], species: &str, c: &str) -> Result<f64, VoxelError> {
    let size = compartments
        .iter()
        .find(|p| p.id == c && p.kind == EntityKind::Compartment)
        .map(|p| p.initial);
    match size {
        Some(size) if size.is_finite() && size > 0.0 => Ok(size),
        _ => Err(refused(format!(
            "the species '{species}' is in the compartment '{c}', which has no positive default \
             size: a species of the cell model starts at its initial concentration"
        ))),
    }
}

/// The size of the compartment `c` of the species `species`, neither of the two of the voxel,
/// in every voxel: its default size ([`default_size`]), which no rule changes (it is a parameter
/// of the model which a change may set, not a state of a rate rule or the target of an
/// assignment rule) and no parameter of the study's `parameters` sets.
fn fixed_size(
    compartments: &[Entity],
    parameters: &[CellParameter],
    species: &str,
    c: &str,
) -> Result<f64, VoxelError> {
    if !compartments.iter().any(|p| p.id == c && p.settable) {
        return Err(refused(format!(
            "the species '{species}' is in the compartment '{c}', which a rule changes: a \
             species of the cell model is in volumes.blood, volumes.cells or a compartment no \
             rule changes"
        )));
    }
    let size = default_size(compartments, species, c)?;
    if parameters.iter().any(|p| p.id == c) {
        return Err(refused(format!(
            "the parameter '{c}' sets the size of the compartment of the species '{species}', \
             which the voxel engine holds at its default size {size} in every voxel: a \
             parameter sets no compartment but volumes.blood and volumes.cells"
        )));
    }
    Ok(size)
}
