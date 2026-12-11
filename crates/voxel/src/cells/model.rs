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
//! Any number of species of the model, each stored as its amount, are linked to fields of the
//! study ([`CellLink`]), in the blood compartment to fields of the blood phase and in the bile
//! compartment to fields of the bile phase, at least one to a field of the blood phase. The
//! voxel's amount of each linked field in its phase is the linked species' state. The coupling
//! keeps every voxel closed by the conservation laws of the model ([`CellLaw`]), which are
//! disjoint with coefficients `>= 0`, so that each projection is a scaling of its own states:
//! after the cells' step it projects each point back onto its laws, gives each linked field but
//! one per law what the model left in its species, and the closing link of each law
//! ([`CellLaw::closing`]) what the law leaves for it. A linked species in no law gives its field
//! what the model left in it.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use contracts::{CellParameter, CellsSpec, Coefficient, FieldSpec, Phase, Precision, Replace};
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

/// The value of a study's parameter (`cells.parameters`) in the voxels: one number in every
/// voxel, or a table over a map of the scene (the lobules' zonation) with its `replace`, taken at
/// the map's value of each voxel ([`CellParameterValue::at`]).
#[derive(Debug, Clone, PartialEq)]
pub enum CellParameterValue {
    /// The number of every voxel: a number without a `replace`.
    Constant(f64),
    /// A value per voxel: a table over the map, or a number, with the `replace` where given.
    Mapped {
        /// The value: a number or a table over the map.
        value: Coefficient,
        /// The value which replaces it where the map is above a threshold.
        replace: Option<Replace>,
    },
}

impl CellParameterValue {
    /// The value of the study's parameter `parameter`: [`CellParameterValue::Constant`] for a
    /// number without a `replace`, else [`CellParameterValue::Mapped`].
    pub fn of(parameter: &CellParameter) -> CellParameterValue {
        match (&parameter.value, &parameter.replace) {
            (Coefficient::Constant(value), None) => CellParameterValue::Constant(*value),
            (value, replace) => CellParameterValue::Mapped {
                value: value.clone(),
                replace: replace.clone(),
            },
        }
    }

    /// The value in a voxel of the map's value `map`: the number of a constant; of a mapped
    /// value its table at `map` ([`Coefficient::eval`]), and `replace.value` at `map` where `map`
    /// is above `replace.above`. The finite elements take the means of the maps over an element
    /// (`mean > above`); a voxel takes the map at its centre, its own value.
    pub fn at(&self, map: f64) -> f64 {
        match self {
            CellParameterValue::Constant(value) => *value,
            CellParameterValue::Mapped {
                replace: Some(replace),
                ..
            } if map > replace.above => replace.value.eval(map),
            CellParameterValue::Mapped { value, .. } => value.eval(map),
        }
    }

    /// Whether the value is one per voxel ([`CellParameterValue::Mapped`]).
    pub fn is_mapped(&self) -> bool {
        matches!(self, CellParameterValue::Mapped { .. })
    }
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

/// A species of the cell model linked to a field of the study: the voxel's amount of the field in
/// the field's phase is the species' state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellLink {
    /// The state of the linked species.
    pub state: usize,
    /// The field the species is.
    pub field: String,
    /// The phase of the field: a species of the blood phase is in `cells.volumes.blood`, one of
    /// the bile phase in `cells.volumes.bile`.
    pub phase: Phase,
    /// The conservation law holding the species, by its place among [`CellModel::laws`]; `None`
    /// where it is in none, and its field takes what the model leaves in it.
    pub law: Option<usize>,
}

/// A conservation law of the cell model: its states and their coefficients, and the link which
/// closes it.
#[derive(Debug, Clone, PartialEq)]
pub struct CellLaw {
    /// The states of the law, ascending, each with its coefficient (`>= 0`).
    pub states: Vec<(usize, f64)>,
    /// The link which closes the law, by its place among [`CellModel::links`]: its first link of
    /// the blood phase, else its first link; `None` for a law which holds no link. After the
    /// cells' step the closing link's field takes what the law leaves for it, every other link
    /// of the law the model's amount of its species.
    pub closing: Option<usize>,
}

/// The cell model of a voxel run, see the module documentation. The states are those of the
/// source, [`CudaSource::state_ids`], and so are their indices here.
#[derive(Debug, Clone)]
pub struct CellModel {
    /// The CUDA source, its point parameters `[volumes.blood, volumes.cells, volumes.bile (where
    /// the study gives it), the fixed compartments..., parameters' ids...]` ([`CellModel::point`]).
    pub source: CudaSource,
    /// The linked species, in the order of `cells.species`.
    pub links: Vec<CellLink>,
    /// The conservation laws of the model, disjoint, with coefficients `>= 0`, in the order of
    /// the source ([`CudaSource::conservation`]).
    pub laws: Vec<CellLaw>,
    /// Every state but the linked ones, ascending: the states a voxel stores.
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
    /// The values of the study's parameters, in the order of `cells.parameters`: the mapped ones
    /// take a value per voxel ([`CellModel::mapped_at`]).
    pub parameters: Vec<CellParameterValue>,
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
    /// The SBML text of the model's file as it was read: the run's record digests it and its
    /// store keeps it ([`crate::provenance::run_inputs`]).
    pub sbml: String,
    /// What the SBML file says of the model and its species, read from `sbml`: the descriptions
    /// of the cells' images name them ([`crate::provenance::images::cell_state_info`]).
    pub info: ModelInfo,
}

/// The SBML namespace of the MIRIAM qualifiers of biology.
const BQBIOL: &str = "http://biomodels.net/biology-qualifiers/";

/// The SBML namespace of the MIRIAM qualifiers of models.
const BQMODEL: &str = "http://biomodels.net/model-qualifiers/";

/// The namespace of RDF.
const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

/// What the SBML file of a cell model says of the model and its species ([`ModelInfo::read`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelInfo {
    /// The model's `id`, where it has one.
    pub id: Option<String>,
    /// The model's `name`, where it has one.
    pub name: Option<String>,
    /// The MIRIAM references of the model's own annotation, each its qualifier and its resource,
    /// `bqbiol:hasTaxon https://identifiers.org/taxonomy:9606`, in the order of the file; the
    /// creators and dates of the annotation are not references and are left out.
    pub references: Vec<String>,
    /// The model's `sboTerm`, where it has one (an SBML element has at most one).
    pub sbo: Option<String>,
    /// Each species of the model by its id.
    pub species: BTreeMap<String, SpeciesInfo>,
    /// Each parameter of the model by its id.
    pub parameters: BTreeMap<String, ParameterInfo>,
}

/// A parameter of an SBML model as its file declares it.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterInfo {
    /// Its `name`, where it has one.
    pub name: Option<String>,
    /// Its `value`, where it has one.
    pub value: Option<f64>,
}

/// A species of an SBML model as its file declares it.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeciesInfo {
    /// Its `name`, where it has one.
    pub name: Option<String>,
    /// The id of its compartment.
    pub compartment: String,
    /// Whether the model holds it as an amount (`hasOnlySubstanceUnits`).
    pub amount: bool,
    /// The units of its concentration, which the engine's state and image of it hold whether
    /// the model holds it as an amount or not, by the ids of their unit definitions: its
    /// substance units (its own, else the model's) over its compartment's units (the
    /// compartment's own, else the model's volume units), `mmole/litre`; `None` where the file
    /// does not say.
    pub units: Option<String>,
}

impl ModelInfo {
    /// What the SBML text `sbml` says of its model: its id, name, MIRIAM references and SBO term,
    /// each species' name, compartment and units, and each parameter's name and value.
    ///
    /// Errors: [`VoxelError::Cells`] where `sbml` is no XML document with a `model`.
    pub fn read(sbml: &str) -> Result<ModelInfo, VoxelError> {
        let options = roxmltree::ParsingOptions {
            allow_dtd: true,
            ..Default::default()
        };
        let document = roxmltree::Document::parse_with_options(sbml, options)
            .map_err(|e| refused(format!("the model is no XML document: {e}")))?;
        let model = (document.root_element().children())
            .find(|n| n.has_tag_name("model"))
            .ok_or_else(|| refused("the SBML document has no model".into()))?;
        let attribute = |node: roxmltree::Node, name: &str| node.attribute(name).map(String::from);
        let list = |name: &str| {
            child(model, name)
                .into_iter()
                .flat_map(|l| l.children().filter(|n| n.is_element()))
        };
        let compartment_units: BTreeMap<&str, Option<&str>> = (list("listOfCompartments"))
            .filter_map(|c| Some((c.attribute("id")?, c.attribute("units"))))
            .collect();
        let species = (list("listOfSpecies"))
            .filter_map(|s| {
                let id = s.attribute("id")?.to_string();
                let compartment = s.attribute("compartment")?.to_string();
                let substance =
                    (s.attribute("substanceUnits")).or_else(|| model.attribute("substanceUnits"));
                let size = (compartment_units
                    .get(compartment.as_str())
                    .copied()
                    .flatten())
                .or_else(|| model.attribute("volumeUnits"));
                let units = match (substance, size) {
                    (Some(substance), Some(size)) => Some(format!("{substance}/{size}")),
                    _ => None,
                };
                let amount = matches!(s.attribute("hasOnlySubstanceUnits"), Some("true" | "1"));
                let info = SpeciesInfo {
                    name: attribute(s, "name"),
                    compartment,
                    amount,
                    units,
                };
                Some((id, info))
            })
            .collect();
        let parameters = (list("listOfParameters"))
            .filter_map(|p| {
                let info = ParameterInfo {
                    name: attribute(p, "name"),
                    value: p.attribute("value").and_then(|v| v.parse().ok()),
                };
                Some((p.attribute("id")?.to_string(), info))
            })
            .collect();
        Ok(ModelInfo {
            id: attribute(model, "id"),
            name: attribute(model, "name"),
            references: references(model),
            sbo: attribute(model, "sboTerm"),
            species,
            parameters,
        })
    }
}

/// The first child element of `node` of the local name `name`.
fn child<'a, 'input>(
    node: roxmltree::Node<'a, 'input>,
    name: &str,
) -> Option<roxmltree::Node<'a, 'input>> {
    (node.children()).find(|n| n.is_element() && n.tag_name().name() == name)
}

/// The MIRIAM references of the own annotation of the SBML element `element`: in the RDF
/// descriptions of its `metaid` (each, where it has none), each resource of a qualifier of
/// biology or of models, `bqbiol:<qualifier> <resource>` or `bqmodel:<qualifier> <resource>`.
fn references(element: roxmltree::Node) -> Vec<String> {
    let about = element.attribute("metaid").map(|m| format!("#{m}"));
    let descriptions = (child(element, "annotation").into_iter())
        .flat_map(|a| a.descendants())
        .filter(|n| n.has_tag_name((RDF, "Description")))
        .filter(|d| match &about {
            Some(about) => d.attribute((RDF, "about")) == Some(about.as_str()),
            None => true,
        });
    let mut references = Vec::new();
    for description in descriptions {
        for qualifier in description.children().filter(|n| n.is_element()) {
            let prefix = match qualifier.tag_name().namespace() {
                Some(BQBIOL) => "bqbiol",
                Some(BQMODEL) => "bqmodel",
                _ => continue,
            };
            let name = qualifier.tag_name().name();
            for resource in (qualifier.descendants()).filter_map(|n| n.attribute((RDF, "resource")))
            {
                references.push(format!("{prefix}:{name} {resource}"));
            }
        }
    }
    references
}

impl CellModel {
    /// The cell model of `spec`, its SBML model relative to `study_dir`, its links to the fields
    /// `fields` of the study (each link's phase its field's): the CUDA source of the model with
    /// the point parameters `[volumes.blood, volumes.cells, volumes.bile (where given), the fixed
    /// compartments..., parameters' ids...]`, the fixed compartments those of the species of the
    /// model in no compartment of the voxel's phases, in the order of their first species.
    ///
    /// Refused ([`VoxelError::Cells`], naming the cause): a model the CUDA target refuses
    /// (events, delays, algebraic rules), with its message; a model a math of which reads the
    /// time ([`sbmlsim_abi::ModelDescription::time_dependent`]: the voxel engine integrates each
    /// split step from the model's time 0, so the model must be autonomous); a spec which
    /// links a species to a field not among `fields`, links no species to a field of the blood
    /// phase, links a field or a species twice, links fields of the blood phase of different
    /// porosities, links one of the bile phase without `cells.volumes.bile` or sets a parameter
    /// to other than a number (the guards of [`contracts::check_voxel_cells`], in its words); a
    /// parameter of the study the model does not have, which is a state of it or which an
    /// assignment rule sets (the rule would override the study's value), naming its key; a
    /// linked species which is no state, a state which stores its concentration or a species
    /// outside the compartment of its field's phase (`cells.volumes.blood`,
    /// `cells.volumes.bile`); laws with a negative coefficient or sharing a state; a species in
    /// a compartment other than those of the voxel which a rule
    /// changes or a parameter of the study sets (the voxel engine holds it at its default size);
    /// a species in a compartment of a default size which is no positive number; a model whose
    /// start reads the compartments' sizes or the amounts other than as a species' initial
    /// concentration times its own compartment (the engine starts each voxel from the start at
    /// the model's default sizes), naming the start; and a model a rate of which is not
    /// homogeneous of degree 1 in its compartments' sizes and amounts by the form of its math (a
    /// reaction's rate or a rate rule of an amount of another degree than 1, a rate rule of
    /// another state of another than 0, a threshold on an amount or a volume), naming the
    /// reaction or the rate rule.
    pub fn load(
        spec: &CellsSpec,
        fields: &[FieldSpec],
        study_dir: &Path,
    ) -> Result<CellModel, VoxelError> {
        let path = study_dir.join(&spec.model);
        let sbml = std::fs::read_to_string(&path)
            .map_err(|e| refused(format!("cannot read {}: {e}", path.display())))?;
        // The guards of `contracts::check_voxel_cells`: the spec comes unchecked.
        let linked = linked_phases(spec, fields)?;
        one_map(&spec.parameters)?;
        let parameters: Vec<CellParameterValue> =
            spec.parameters.iter().map(CellParameterValue::of).collect();
        let document = sbmlsim_sbml::read(&sbml).map_err(|e| refused(e.to_string()))?;
        let info = ModelInfo::read(&sbml)?;
        let mut ir = sbmlsim_ir::build(&document).map_err(|e| refused(e.to_string()))?;
        check_study_parameters(&ir, &spec.parameters)?;
        with_study_values(&mut ir, &spec.parameters, &parameters);
        starts_read_no_mapped(&ir, &spec.parameters, &parameters)?;
        let (blood, cells) = (&spec.volumes.blood, &spec.volumes.cells);
        let bile = spec.volumes.bile.as_ref();
        let phases: Vec<&String> = [blood, cells].into_iter().chain(bile).collect();
        let fixed_ids = fixed_compartments(&ir, &phases, &spec.parameters)?;
        let volumes: Vec<&String> = phases.iter().copied().chain(&fixed_ids).collect();
        start_at_any_scale(&ir, &volumes)?;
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
        let links = (linked.iter())
            .map(|&(link, phase)| {
                let compartment = match phase {
                    Phase::Blood => ("blood", blood.as_str(), "cells.volumes.blood"),
                    Phase::Bile => (
                        "bile",
                        bile.expect("a bile link has cells.volumes.bile (linked_phases)")
                            .as_str(),
                        "cells.volumes.bile",
                    ),
                };
                Ok(CellLink {
                    state: link_state(states, &link.species, compartment)?,
                    field: link.field.clone(),
                    phase,
                    law: None,
                })
            })
            .collect::<Result<Vec<CellLink>, VoxelError>>()?;
        let mut links = links;
        let laws = laws(&source.conservation, &mut links, &source.state_ids)?;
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
        homogeneous(&ir, &volumes, &spec.parameters)?;
        Ok(CellModel {
            stored: (0..states.len())
                .filter(|&k| links.iter().all(|l| l.state != k))
                .collect(),
            links,
            laws,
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
            sbml,
            info,
        })
    }

    /// Whether the state `k` is a linked species.
    pub fn is_linked(&self, k: usize) -> bool {
        self.links.iter().any(|l| l.state == k)
    }

    /// Whether the link `link` (its place among [`CellModel::links`]) closes its law
    /// ([`CellLaw::closing`]).
    pub fn closes(&self, link: usize) -> bool {
        (self.links[link].law).is_some_and(|j| self.laws[j].closing == Some(link))
    }

    /// The amount of the closing field of its law the field of the link `link` holds per its own
    /// amount: `w_link / w_closing` of their coefficients in the law, 1 for the closing link
    /// itself, 0 for a link in no law. The closing field's balance counts each other field of its
    /// law at its amounts times this, in the units of the closing field.
    pub fn link_weight(&self, link: usize) -> f64 {
        let Some(j) = self.links[link].law else {
            return 0.0;
        };
        let law = &self.laws[j];
        let closing = law
            .closing
            .expect("a law holding a link has a closing link");
        let weight = |k: usize| {
            (law.states.iter())
                .find(|&&(s, _)| s == k)
                .map_or(0.0, |&(_, w)| w)
        };
        if closing == link {
            return 1.0;
        }
        weight(self.links[link].state) / weight(self.links[closing].state)
    }

    /// The links of the phase `phase`, each with its place among [`CellModel::links`], in their
    /// order.
    pub fn phase_links(&self, phase: Phase) -> impl Iterator<Item = (usize, &CellLink)> {
        (self.links.iter().enumerate()).filter(move |(_, l)| l.phase == phase)
    }

    /// The point parameters of a voxel of the tissue fraction `tissue` and the phases `shares`,
    /// `volume_um3` um^3 in all, the values of the mapped parameters `mapped` (one per mapped
    /// parameter, in their order: [`CellModel::mapped_at`] of the voxel's map), in double in the
    /// order of [`CudaSource::parameter_ids`]: the compartments in units of the voxel's volume,
    /// the blood `phi t`, the hepatocytes `(1 - phi - beta) t`, the bile `beta t` (where the model
    /// has it), each fixed compartment its litres over the voxel's, `litres / (h^3
    /// LITRES_PER_UM3)` (so a compartment of a fixed size is that size in litres in every voxel);
    /// then the study's parameters, a constant its number, a mapped one its value of `mapped`.
    /// The CUDA kernel computes the same values with the same operations, and reads the same
    /// mapped values.
    ///
    /// # Panics
    ///
    /// Where `mapped` is not one value per mapped parameter.
    pub fn point<'a>(
        &'a self,
        shares: PhaseShares,
        tissue: f64,
        volume_um3: f64,
        mapped: &'a [f64],
    ) -> impl Iterator<Item = f64> + 'a {
        assert_eq!(
            mapped.len(),
            self.mapped_count(),
            "a value per mapped parameter"
        );
        let phases = [shares.blood * tissue, shares.cells() * tissue];
        let bile = self.bile.then_some(shares.bile * tissue);
        let mut mapped = mapped.iter();
        (phases.into_iter().chain(bile))
            .chain((self.fixed.iter()).map(move |&litres| fixed_size(litres, volume_um3)))
            .chain(self.parameters.iter().map(move |p| match p {
                CellParameterValue::Constant(value) => *value,
                CellParameterValue::Mapped { .. } => *mapped.next().expect("a mapped value"),
            }))
    }

    /// The ids of the study's parameters ([`CellModel::parameters`]), in their order: the last
    /// point parameters ([`CellModel::point`]).
    pub fn parameter_ids(&self) -> &[String] {
        let ids = &self.source.parameter_ids;
        &ids[ids.len() - self.parameters.len()..]
    }

    /// The number of the study's parameters which take a value per voxel
    /// ([`CellParameterValue::Mapped`]).
    pub fn mapped_count(&self) -> usize {
        self.parameters.iter().filter(|p| p.is_mapped()).count()
    }

    /// The values of the mapped parameters ([`CellParameterValue::Mapped`]) in their order in a
    /// voxel of the map's value `map` ([`CellParameterValue::at`]).
    pub fn mapped_at(&self, map: f64) -> impl Iterator<Item = f64> + '_ {
        (self.parameters.iter())
            .filter(|p| p.is_mapped())
            .map(move |p| p.at(map))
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
    /// state they store, then one per closing link ([`CellModel::closes`]), its field's amount in
    /// the cells.
    pub fn amount_count(&self) -> usize {
        let closing = (0..self.links.len()).filter(|&l| self.closes(l)).count();
        closing + (self.stored.iter()).filter(|&&k| self.species[k]).count()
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

/// The links of `spec` with the phase of each one's field among `fields`, in the order of
/// `cells.species`: any number per phase, at least one to a field of the blood phase, each field
/// and each species linked once, the fields of the blood phase of one porosity, and a link to a
/// field of the bile phase only with `cells.volumes.bile` (the guards of
/// [`contracts::check_voxel_cells`], in its words).
///
/// Errors: [`VoxelError::Cells`] naming the link.
fn linked_phases<'a>(
    spec: &'a CellsSpec,
    fields: &'a [FieldSpec],
) -> Result<Vec<(&'a contracts::SpeciesLink, Phase)>, VoxelError> {
    let mut linked: Vec<(usize, &contracts::SpeciesLink, &FieldSpec)> =
        Vec::with_capacity(spec.species.len());
    for (i, link) in spec.species.iter().enumerate() {
        let Some(field) = fields.iter().find(|f| f.id == link.field) else {
            let ids: Vec<&str> = fields.iter().map(|f| f.id.as_str()).collect();
            return Err(refused(format!(
                "cells.species[{i}].field '{0}': the study has no field '{0}', its fields are \
                 [{1}]",
                link.field,
                ids.join(", ")
            )));
        };
        if let Some((j, other, _)) = linked.iter().find(|(_, l, _)| l.field == link.field) {
            return Err(refused(format!(
                "cells.species[{i}]: field '{}' is linked to '{}' already (cells.species[{j}]): \
                 a field holds one species of the model",
                link.field, other.species
            )));
        }
        if let Some((j, _, _)) = linked.iter().find(|(_, l, _)| l.species == link.species) {
            return Err(refused(format!(
                "cells.species[{i}]: species '{}' is linked already (cells.species[{j}])",
                link.species
            )));
        }
        linked.push((i, link, field));
    }
    if !linked.iter().any(|(_, _, f)| f.phase == Phase::Blood) {
        return Err(refused(
            "cells.species: the cells need a species linked to a field of the blood phase".into(),
        ));
    }
    if let Some((i, link, field)) = linked.iter().find(|(_, _, f)| f.phase == Phase::Bile)
        && spec.volumes.bile.is_none()
    {
        return Err(refused(format!(
            "cells.species[{i}] '{}': the species of the bile field '{}' lives in \
             cells.volumes.bile, which the study does not give",
            link.species, field.id
        )));
    }
    let mut blood = (linked.iter())
        .filter(|(_, _, f)| f.phase == Phase::Blood)
        .filter_map(|&(_, _, f)| match f.porosity {
            Coefficient::Constant(porosity) => Some((f, porosity)),
            _ => None,
        });
    if let Some((a, pa)) = blood.next()
        && let Some((b, pb)) = blood.find(|&(_, p)| p != pa)
    {
        return Err(refused(format!(
            "cells.species: the cells' blood compartment is one share of the tissue, and the \
             fields of the blood phase they link give two: '{}' porosity {pa}, '{}' porosity \
             {pb}",
            a.id, b.id
        )));
    }
    Ok((linked.into_iter())
        .map(|(_, link, field)| (link, field.phase))
        .collect())
}

/// The state of the linked species `id`, which stores its amount and sits in the compartment of
/// its field's phase: the phase's name, the compartment's id and its key (`cells.volumes.blood`
/// of the voxel's blood, `cells.volumes.bile` of its bile).
fn link_state(
    states: &[Entity],
    id: &str,
    (name, phase, key): (&str, &str, &str),
) -> Result<usize, VoxelError> {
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
        } if compartment != phase => Err(refused(format!(
            "cells.species '{id}' is in the compartment '{compartment}', not in the {name} \
             compartment '{phase}' ({key})"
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

/// The laws of `laws` ([`CellLaw`]), which are disjoint with coefficients `>= 0`, each linked
/// species of `links` set to the law holding it ([`CellLink::law`], `None` where none does) and
/// each law's closing link its first link of the blood phase, else its first link; `ids` names
/// the states.
///
/// Errors: [`VoxelError::Cells`] naming the law and the state for a negative coefficient and a
/// state in two laws.
fn laws(
    laws: &[ConservationLaw],
    links: &mut [CellLink],
    ids: &[String],
) -> Result<Vec<CellLaw>, VoxelError> {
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
    for link in links.iter_mut() {
        link.law = holder[link.state];
    }
    Ok((laws.iter().enumerate())
        .map(|(j, law)| {
            let held = || (links.iter().enumerate()).filter(|(_, l)| l.law == Some(j));
            let closing = (held().find(|(_, l)| l.phase == Phase::Blood))
                .or_else(|| held().next())
                .map(|(l, _)| l);
            CellLaw {
                states: law.terms.clone(),
                closing,
            }
        })
        .collect())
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

/// Checks that each of the study's `parameters` (`cells.parameters`) is a parameter of the model
/// `ir` that no assignment rule sets: the study's value is the parameter's at every point, which
/// a rule would override.
///
/// Errors: [`VoxelError::Cells`] naming the key and the parameter: one the model does not have, a
/// state of the model (of a rate rule, say), and one an assignment rule sets.
fn check_study_parameters(ir: &Model, parameters: &[CellParameter]) -> Result<(), VoxelError> {
    for (i, p) in parameters.iter().enumerate() {
        let (at, id) = (format!("cells.parameters[{i}] '{}'", p.id), &p.id);
        match ir.symbol(id) {
            Some(Symbol::Param(k)) => {
                if (ir.assignment_rules.iter()).any(|r| r.target == Symbol::Param(k)) {
                    return Err(refused(format!(
                        "{at}: an assignment rule of the model sets it at every point, so the \
                         study's value would not hold: leave it out of cells.parameters or set \
                         the parameters the rule reads"
                    )));
                }
            }
            Some(Symbol::State(_)) => {
                return Err(refused(format!(
                    "{at}: '{id}' is a state of the model, not a parameter"
                )));
            }
            _ => return Err(refused(format!("{at}: the model has no parameter '{id}'"))),
        }
    }
    Ok(())
}

/// Sets each parameter of the study's `parameters` (`cells.parameters`, of the values `values`)
/// in the model `ir` to the study's value and drops its own start (an initial assignment): the
/// model's start is then evaluated with the study's values, so a start which reads such a
/// parameter (an initial concentration `c` set by the study, say) starts the voxels where the
/// study's model starts, not at the model's default. A mapped parameter, a value per voxel, has
/// no one value: it keeps the model's default, its start dropped as well, and no start may read
/// it ([`starts_read_no_mapped`]). The parameters are the CUDA source's point parameters, which
/// take the study's value per point anyway; each is a parameter of the model which no
/// assignment rule sets ([`check_study_parameters`]).
fn with_study_values(ir: &mut Model, parameters: &[CellParameter], values: &[CellParameterValue]) {
    for (p, value) in parameters.iter().zip(values) {
        if let Some(Symbol::Param(i)) = ir.symbol(&p.id) {
            if let CellParameterValue::Constant(value) = value {
                ir.parameters[i as usize].default = *value;
            }
            ir.initial.retain(|a| a.target != Symbol::Param(i));
        }
    }
}

/// Checks that the study's parameters `parameters` (`cells.parameters`) name one map in all
/// their tables and replaces: the cells take one map's value per voxel (the lobules' zonation,
/// which `contracts::check_voxel_lobules` requires).
///
/// Errors: [`VoxelError::Cells`] naming the first parameter of another map, the map and the
/// first map.
fn one_map(parameters: &[CellParameter]) -> Result<(), VoxelError> {
    let mut first: Option<&str> = None;
    for (i, p) in parameters.iter().enumerate() {
        let replace = p
            .replace
            .iter()
            .flat_map(|r| [Some(r.map.as_str()), r.value.maps()]);
        for map in std::iter::once(p.value.maps()).chain(replace).flatten() {
            match first {
                None => first = Some(map),
                Some(first) if first != map => {
                    return Err(refused(format!(
                        "cells.parameters[{i}] '{}': map '{map}': the voxel engine takes the cell \
                         parameters' tables over one map, the lobules' zonation, and they name \
                         '{first}' as well",
                        p.id
                    )));
                }
                Some(_) => {}
            }
        }
    }
    Ok(())
}

/// Checks that no start of the model `ir` (with the study's values, [`with_study_values`])
/// reads a parameter of the study's `parameters` of a value per voxel (`values`,
/// [`CellParameterValue::Mapped`]), directly or through an assignment rule: the engine starts
/// every voxel from one start ([`CellInitial`]), which the model evaluates at the parameter's
/// default. An assignment rule reading one is evaluated per point, so it is allowed; a start
/// which reads its value is not.
///
/// Errors: [`VoxelError::Cells`] naming the start and the parameter or the rule it reads.
fn starts_read_no_mapped(
    ir: &Model,
    parameters: &[CellParameter],
    values: &[CellParameterValue],
) -> Result<(), VoxelError> {
    let mut params = vec![false; ir.parameters.len()];
    let mut states = vec![false; ir.states.len()];
    for (p, value) in parameters.iter().zip(values) {
        if let (true, Some(Symbol::Param(i))) = (value.is_mapped(), ir.symbol(&p.id)) {
            params[i as usize] = true;
        }
    }
    // The starts in their order of dependency, the assignment rules' among them.
    for start in &ir.initial {
        let mut read = None;
        start.expr.visit_symbols(&mut |symbol| {
            let mapped = match symbol {
                Symbol::Param(i) => params[i as usize],
                Symbol::State(k) => states[k as usize],
                _ => false,
            };
            if read.is_none() && mapped {
                read = Some(symbol);
            }
        });
        let Some(read) = read else { continue };
        let target = start.target;
        if (ir.assignment_rules.iter()).any(|r| r.target == target) {
            match target {
                Symbol::Param(i) => params[i as usize] = true,
                Symbol::State(k) => states[k as usize] = true,
                _ => {}
            }
            continue;
        }
        return Err(refused(format!(
            "the start of '{}' reads '{}', which a cell parameter's table over a map sets per \
             voxel: the voxel engine starts every voxel from one start, so a start may not read \
             such a parameter",
            ir.entity(target).id,
            ir.entity(read).id
        )));
    }
    Ok(())
}

/// Checks that the start of the model `ir` is the same at every scale of its compartments' sizes
/// and amounts: the engine starts each voxel from the model's start at its default sizes, each
/// species at that concentration in its compartment of the voxel and every other state at that
/// value ([`CellInitial`]), so a start which reads the sizes of the compartments `volumes` (the
/// voxel's phases and the compartments of a fixed size, which the engine sizes) or the amounts
/// (the species stored as amounts), directly or through other starts and assignment rules, would
/// start the voxel elsewhere than the model at the voxel's sizes: an amount set from a volume (`P
/// = 2 Vb` of a species in `Vc`), a parameter or a state which is no species set from one, or a
/// compartment the engine sizes set from another. Allowed is the one form which is a
/// concentration, a species' amount as a value which reads none of them times the species' own
/// compartment (an initial concentration, or an initial assignment of one), and an assignment
/// rule, which is evaluated at the voxel's sizes ([`homogeneous`] checks its degree). A
/// parameter of the study's `cells.parameters` has no start of its own here: the study's value
/// replaced it ([`with_study_values`]).
///
/// Errors: [`VoxelError::Cells`] naming the start and what it reads.
fn start_at_any_scale(ir: &Model, volumes: &[&String]) -> Result<(), VoxelError> {
    let mut params = vec![false; ir.parameters.len()];
    let mut states = vec![false; ir.states.len()];
    for volume in volumes {
        if let Some(Symbol::Param(i)) = ir.symbol(volume) {
            params[i as usize] = true;
        }
    }
    for (k, state) in ir.states.iter().enumerate() {
        states[k] = matches!(
            state.kind,
            sbmlsim_ir::EntityKind::Species {
                value: SpeciesValue::Amount,
                ..
            }
        );
    }
    let is_scaled = |params: &[bool], states: &[bool], symbol: Symbol| match symbol {
        Symbol::Param(i) => params[i as usize],
        Symbol::State(i) => states[i as usize],
        _ => false,
    };
    // The first symbol `expr` reads whose start depends on the scale.
    let scaled_in = |params: &[bool], states: &[bool], expr: &Expr| {
        let mut found = None;
        expr.visit_symbols(&mut |symbol| {
            if found.is_none() && is_scaled(params, states, symbol) {
                found = Some(symbol);
            }
        });
        found
    };
    // The starts in their order of dependency: each reads only what is before it.
    for start in &ir.initial {
        let Some(read) = scaled_in(&params, &states, &start.expr) else {
            continue;
        };
        let target = start.target;
        let rule = (ir.assignment_rules.iter()).any(|r| r.target == target);
        // A species' amount as a concentration times its own compartment.
        let concentration = match (target, &start.expr) {
            (
                Symbol::State(k),
                Expr::Apply {
                    op: Op::Times,
                    args,
                },
            ) => match (&ir.states[k as usize].kind, args.as_slice()) {
                (
                    sbmlsim_ir::EntityKind::Species {
                        compartment,
                        value: SpeciesValue::Amount,
                        ..
                    },
                    [value, Expr::Symbol(c)],
                ) => c == compartment && scaled_in(&params, &states, value).is_none(),
                _ => false,
            },
            _ => false,
        };
        match target {
            _ if concentration => {}
            _ if rule => match target {
                Symbol::Param(i) => params[i as usize] = true,
                Symbol::State(i) => states[i as usize] = true,
                _ => {}
            },
            _ => {
                let id = &ir.entity(target).id;
                let reads = &ir.entity(read).id;
                return Err(refused(format!(
                    "the start of '{id}' reads '{reads}', a compartment's size or an amount: the \
                     voxel engine starts each voxel from the model's start at its default sizes, \
                     a species at that concentration, so a start may read the sizes and the \
                     amounts only as a species' initial concentration times its own compartment"
                )));
            }
        }
    }
    Ok(())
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
/// or stores a concentration), the number 0 of every degree and so a constant of the model at 0
/// (a parameter of the value 0 which neither the study's `parameters` set, a point parameter
/// whose value the point gives, nor an assignment rule or an initial assignment: the CUDA source
/// holds it at 0, a flag which switches a reaction off, so the rate is 0 at every scale), a
/// value of an assignment rule of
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
fn homogeneous(
    ir: &Model,
    volumes: &[&String],
    parameters: &[CellParameter],
) -> Result<(), VoxelError> {
    let mut degrees: Vec<Option<Result<Degree, String>>> = vec![None; ir.parameters.len()];
    let mut state_degrees: Vec<Option<Result<Degree, String>>> = vec![None; ir.states.len()];
    for (i, p) in ir.parameters.iter().enumerate() {
        let target = Symbol::Param(i as u32);
        let changed = (ir.assignment_rules.iter()).any(|r| r.target == target)
            || (ir.initial.iter()).any(|a| a.target == target)
            || parameters.iter().any(|q| q.id == p.id);
        if p.default == 0.0 && !changed {
            degrees[i] = Some(Ok(Degree::Zero));
        }
    }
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
