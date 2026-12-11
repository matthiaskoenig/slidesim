//! The description of each image of a run's store ([`ImageInfo`]), its group's attribute
//! `slidesim`: the name to show, the units, a paragraph of what the image shows and how its values
//! come about (the method, the inputs with their compartments, the parameters with their sources
//! and the level). Each is made from the values the run computes the image with: a field's from
//! the study ([`field_info`]), a cell state's from the SBML file and the study's `cells`
//! ([`cell_state_info`]), the MRI's and the CT's from the agents as the observation resolved them
//! ([`mri_info`], [`ct_info`]), a property's from the perfusion and the bile
//! ([`property_info`]).
//!
//! A value the study's file gives has the source [`the_study`]; a value the study leaves to its
//! contract has [`contract_default`], saying what it is the default of ([`StudyKeys`] tells
//! them apart by the keys of the file the run read). A relaxivity the MRI takes from the tables
//! of Ziemian et al. (2021) has theirs ([`ziemian_2021`]).

use contracts::{
    Bile, CellsSpec, Coefficient, CtProtocol, Derivation, DerivationInput, FieldSpec,
    GADOXETATE_R1_CELLS, ImageInfo, ImageKind, MriProtocol, Parameter, Phase, Source, Study,
};
use serde_json::Value;
use vessels::TreeId;

use crate::cells::ModelInfo;
use crate::observe::{AgentCompartment, ResolvedAgent};
use crate::{PerfusionProblem, VoxelError};

/// The keys the study's file gives, read from its bytes as the run read them: a value whose key
/// the file gives is the study's, any other its contract's default.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StudyKeys(Value);

impl StudyKeys {
    /// The keys of the study file of the bytes `bytes`; none where they are no JSON (the run
    /// reads none such: the study loads from them).
    pub fn of(bytes: &[u8]) -> StudyKeys {
        StudyKeys(serde_json::from_slice(bytes).unwrap_or(Value::Null))
    }

    /// Whether the file gives the key at the JSON pointer `pointer`, `/voxel/mri/tr_s`.
    pub fn gives(&self, pointer: &str) -> bool {
        self.0.pointer(pointer).is_some()
    }

    /// The source of the value at `pointer`: [`the_study`] where the file gives it, else
    /// [`contract_default`] of `what`.
    fn source(&self, pointer: &str, what: &str) -> Source {
        if self.gives(pointer) {
            the_study()
        } else {
            contract_default(what)
        }
    }

    /// The JSON pointer of the field `id` among the file's `fields`; `/fields/-` (which no key
    /// matches) where the file has none of that id.
    fn field(&self, id: &str) -> String {
        let fields = self.0.get("fields").and_then(Value::as_array);
        let at = (fields.into_iter().flatten())
            .position(|f| f.get("id").and_then(Value::as_str) == Some(id));
        match at {
            Some(i) => format!("/fields/{i}"),
            None => "/fields/-".into(),
        }
    }
}

/// How the blood of a run meets its tissue, which the descriptions of its properties tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Geometry {
    /// A voxels scene whose trees are simulated: the vessel pieces carved and joined to the
    /// tissue by the wells of their terminals.
    Trees,
    /// A voxels scene with beads: the voxels in the terminals' beads held at their trees'
    /// pressures, no lumen carved.
    Beads,
    /// A lobules scene: the voxels in its veins held at their walls' pressures.
    Lobules,
}

/// What the descriptions of a run's images need of the run besides the image's own values: its
/// study, the keys its file gives, its geometry, the trees whose vessel pieces each phase
/// simulates and the relative tolerance its perfusion is solved to.
#[derive(Debug, Clone)]
pub struct RunContext<'a> {
    /// The study as the run loaded it.
    pub study: &'a Study,
    /// How its blood meets its tissue.
    pub geometry: Geometry,
    /// The keys its file gives.
    pub keys: &'a StudyKeys,
    /// The trees of the blood's vessel pieces ([`trees`]): A, P and V in the trees mode, none
    /// with beads.
    pub blood_trees: Vec<TreeId>,
    /// The trees of the bile's vessel pieces: B with the bile phase, else none.
    pub bile_trees: Vec<TreeId>,
    /// The relative tolerance of the perfusion's solves.
    pub perfusion_rtol: f64,
    /// The pressure at each root of the blood's trees the solve held (trees mode; none with
    /// beads), in the order of the graph.
    pub blood_roots: Vec<RootPressure>,
}

/// The pressure at a root of a tree a run's solve held.
#[derive(Debug, Clone, PartialEq)]
pub struct RootPressure {
    /// The root's tag, `A_root`.
    pub tag: String,
    /// The pressure in Pa.
    pub pressure_pa: f64,
    /// Where it comes from: the study where its `perfusion.boundaries` gives the tag, else the
    /// vessel set's root node ([`vessel_set_root`]).
    pub source: Source,
}

/// The source of a root's pressure the study leaves to the vessel set `set`: its root node's.
pub fn vessel_set_root(set: &str) -> Source {
    Source {
        citation: format!("the vessel set {set}, the pressure of its root node"),
        doi: None,
    }
}

impl RunContext<'_> {
    /// The trees of the vessel pieces of `phase`.
    fn trees(&self, phase: Phase) -> &[TreeId] {
        match phase {
            Phase::Blood => &self.blood_trees,
            Phase::Bile => &self.bile_trees,
        }
    }
}

/// The trees of the vessel pieces of `problem`'s graph, in the order A, P, V, B: none with beads,
/// which simulate no vessel piece.
pub fn trees(problem: &PerfusionProblem) -> Vec<TreeId> {
    (TreeId::ALL.into_iter())
        .filter(|tree| problem.graph.nodes.iter().any(|n| n.tree == *tree))
        .collect()
}

/// The trees `trees` in words: `A, P and V`.
fn tree_list(trees: &[TreeId]) -> String {
    let letters: Vec<&str> = trees.iter().map(|t| t.letter()).collect();
    match letters.as_slice() {
        [] => String::new(),
        [one] => (*one).to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// A value with where it comes from: `None` where it is a choice of the model.
#[derive(Debug, Clone, PartialEq)]
pub struct Sourced {
    /// The value.
    pub value: f64,
    /// Its source.
    pub source: Option<Source>,
}

/// The source of a value the study's file gives.
pub fn the_study() -> Source {
    Source {
        citation: "the study".into(),
        doi: None,
    }
}

/// The source of a value the study leaves out, its contract's default: `what` says what it is.
pub fn contract_default(what: &str) -> Source {
    Source {
        citation: format!("the default of slidesim's study contract: {what}"),
        doi: None,
    }
}

/// The source of gadoxetate's r1 in rat blood and in rat bile at 37 C per field strength, the
/// tables [`contracts::ZIEMIAN_2021_BLOOD_R1`] and [`contracts::ZIEMIAN_2021_BILE_R1`].
pub fn ziemian_2021() -> Source {
    Source {
        citation: "Ziemian S, Green C, Sourbron S, Jost G, Schütz G, Hines C (2021). Ex vivo \
                   gadoxetate relaxivities in rat liver tissue and blood at five magnetic field \
                   strengths from 1.41 to 7 T. NMR Biomed 34(1):e4401, Table 2"
            .into(),
        doi: Some("10.1002/nbm.4401".into()),
    }
}

/// The source of the r1 in the hepatocytes an agent of the study leaves out,
/// [`contracts::GADOXETATE_R1_CELLS`]: the parameter `r1_ged` of the loaded cell model `model`
/// where it has it at that value, else the contract's default, gadoxetate's `r1_ged` of the
/// gadoxetate model `gdeobdtpa_liver`.
pub fn cells_r1_source(model: Option<&ModelInfo>) -> Source {
    let r1_ged = model.and_then(|m| Some((m, m.parameters.get("r1_ged")?)));
    match r1_ged {
        Some((model, parameter)) if parameter.value == Some(GADOXETATE_R1_CELLS) => {
            let name = (parameter.name.as_deref()).map_or(String::new(), |n| format!(" ({n})"));
            let id = model.id.as_deref().unwrap_or("without an id");
            Source {
                citation: format!("the parameter r1_ged{name} of the cell model {id}"),
                doi: None,
            }
        }
        _ => contract_default(
            "gadoxetate's r1 in the hepatocytes, the parameter r1_ged of the gadoxetate model \
             gdeobdtpa_liver",
        ),
    }
}

/// A parameter `name` of `value` in `units` from the study, which its file gives (a value its
/// contract has no default of).
fn of_study(name: impl Into<String>, value: f64, units: &str) -> Parameter {
    sourced(name, value, units, the_study())
}

/// A parameter `name` of `value` in `units` from `source`.
fn sourced(name: impl Into<String>, value: f64, units: &str, source: Source) -> Parameter {
    Parameter {
        name: name.into(),
        value,
        units: units.into(),
        source: Some(source),
    }
}

/// An input `name` in `compartment` with the role `role`.
fn input(name: &str, compartment: Option<&str>, role: &str) -> DerivationInput {
    DerivationInput {
        name: name.into(),
        compartment: compartment.map(String::from),
        role: role.into(),
    }
}

/// The phase's name.
fn phase_name(phase: Phase) -> &'static str {
    match phase {
        Phase::Blood => "blood",
        Phase::Bile => "bile",
    }
}

/// The name of the pressure of a phase's Darcy solve, a property of the store.
fn pressure_of(phase: Phase) -> &'static str {
    match phase {
        Phase::Blood => "pressure",
        Phase::Bile => "pressure_bile",
    }
}

/// The value of a constant coefficient, `None` for a table over a map (which the voxel engine
/// refuses as the study loads).
fn constant(coefficient: &Coefficient) -> Option<f64> {
    match coefficient {
        Coefficient::Constant(value) => Some(*value),
        Coefficient::Table(_) => None,
    }
}

/// The description of the field `field` of the run `run`: the concentration the transport
/// carries in its phase and in the lumen of its phase's vessel pieces (none with beads), the
/// scheme, the flows of its phase, its inflows and the cells' exchange with it, its diffusion
/// coefficient, its share of the tissue, its start and the step.
pub fn field_info(field: &FieldSpec, run: &RunContext) -> ImageInfo {
    let (study, keys) = (run.study, run.keys);
    let id = field.id.as_str();
    let phase = phase_name(field.phase);
    let at = keys.field(id);
    let (place, carrier, share) = match field.phase {
        Phase::Blood => (
            "the blood of the tissue's sinusoids",
            "the blood's perfusion",
            constant(&field.porosity).map(|phi| {
                let what = "a field fills all its tissue, the porosity 1";
                let source = keys.source(&format!("{at}/porosity"), what);
                ("porosity", phi, source)
            }),
        ),
        Phase::Bile => (
            "the bile of the tissue's canaliculi",
            "the bile's flow from the secreting tissue to B's root B_root",
            study.bile.as_ref().map(|b| {
                let source = keys.source("/bile/fraction", BILE_FRACTION);
                ("bile fraction", b.fraction, source)
            }),
        ),
    };
    let trees = tree_list(run.trees(field.phase));
    let (lumen, pieces) = if trees.is_empty() {
        (String::new(), String::new())
    } else {
        (
            format!(" and in the lumen of the vessel pieces of {trees} (vessels/{id})"),
            format!(" and the vessel pieces of {trees}"),
        )
    };
    let moved = if field.advection {
        format!("carried by {carrier} and diffusing in the tissue")
    } else {
        "diffusing in the tissue, carried by no flow".to_string()
    };
    let description = format!(
        "The concentration of {id} in {place} of each voxel (the image){lumen}, {moved}. A coarse \
         level is the mean of its voxels weighted by their {phase} volume, the concentration of \
         the {phase} of the block."
    );
    let mut method = format!(
        "Finite volumes over the voxels of tissue{pieces}, each step split in two: the advection \
         by the steady flows of the {phase}'s Darcy solve, first-order upwind and backward Euler, \
         solved exactly by one sweep over the cells in the order of their upwind graph, then the \
         diffusion, backward Euler, solved by the conjugate gradient \
         (docs/methods/voxel/transport.md)."
    );
    let mut inputs = Vec::new();
    if field.advection {
        inputs.push(input(
            pressure_of(field.phase),
            Some(phase),
            "the flows of the phase, from its Darcy solve",
        ));
    }
    // Where the agent enters: each boundary's concentration, and each table of `voxel.inflow`,
    // which the transport takes at its tag in the boundary's place.
    let inflows: Vec<&contracts::Inflow> = (study.voxel.iter())
        .flat_map(|v| v.inflow.iter())
        .filter(|inflow| inflow.field == field.id)
        .collect();
    let mut held = Vec::new();
    for boundary in &field.boundaries {
        let contracts::Condition::Dirichlet { value } = boundary.condition else {
            continue;
        };
        let tag = &boundary.tag;
        let role = if inflows.iter().any(|i| &i.tag == tag) {
            "the concentration held at the inflow, which voxel.inflow's table at the tag \
             replaces: the transport takes the table"
        } else {
            "the concentration held at the inflow"
        };
        inputs.push(input(tag, Some(phase), role));
        held.push(of_study(format!("concentration at {tag}"), value, "mM"));
    }
    for inflow in &inflows {
        inputs.push(input(
            &inflow.tag,
            Some(phase),
            "the concentration flowing in over time (voxel.inflow), which the transport takes \
             at the tag",
        ));
    }
    if let Some(cells) = &study.cells {
        for link in cells.species.iter().filter(|l| l.field == field.id) {
            method.push_str(&format!(
                " The cells exchange with it over each split step of {} s: the voxel's amount of \
                 {id} in its {phase} is the cell model's species {}.",
                cells.split_step, link.species
            ));
        }
    }
    let mut parameters = Vec::new();
    if let Some(d) = constant(&field.diffusion) {
        parameters.push(of_study("diffusion coefficient", d, "um^2/s"));
    }
    if let Some((name, value, source)) = share {
        parameters.push(sourced(name, value, "", source));
    }
    let start = keys.source(&format!("{at}/initial"), "a field starts at 0 mM");
    parameters.push(sourced("initial concentration", field.initial, "mM", start));
    parameters.push(of_study("time step", study.time.dt, "s"));
    parameters.extend(held);
    ImageInfo {
        long_name: format!("{id} in the {phase}"),
        units: "mM".into(),
        kind: ImageKind::Field,
        description,
        derivation: Derivation {
            method,
            inputs,
            parameters,
            level: None,
        },
    }
}

/// The units of an image of a species of the units `units` ([`crate::cells::SpeciesInfo`]):
/// `mM` for `mmole/litre`, else `units` as they are; empty where unknown.
fn species_units(units: Option<&str>) -> String {
    match units {
        Some("mmole/litre" | "mmole/liter") => "mM".into(),
        Some(units) => units.into(),
        None => String::new(),
    }
}

/// The description of the image `cells.<state>` of the species state `state` of the cell model
/// `model` (what its SBML file says of it) coupled by `coupling`, the study's `cells`, whose file
/// gives the keys `keys`: the SBML species (its id, name, compartment and units), the model's id,
/// name, MIRIAM references and SBO term, where its compartment lies in a voxel, and the coupling:
/// the fields it exchanges with, the split step and the tolerances.
pub fn cell_state_info(
    model: &ModelInfo,
    state: &str,
    coupling: &CellsSpec,
    keys: &StudyKeys,
) -> ImageInfo {
    let species = model.species.get(state);
    let name = species.and_then(|s| s.name.as_deref());
    let compartment = species.map_or("", |s| s.compartment.as_str());
    let volumes = &coupling.volumes;
    let place = if compartment == volumes.cells {
        "the hepatocytes".to_string()
    } else if compartment == volumes.blood {
        "the blood".to_string()
    } else if volumes.bile.as_deref() == Some(compartment) {
        "the bile".to_string()
    } else {
        format!("the compartment {compartment}, of the model's own size in every voxel")
    };
    let model_id = model.id.as_deref().unwrap_or("(no id)");
    let model_name = (model.name.as_deref()).map_or(String::new(), |n| format!(" ({n})"));
    let species_name = name.map_or(String::new(), |n| format!(" ({n})"));
    let units = species_units(species.and_then(|s| s.units.as_deref()));
    let mut description = format!(
        "The concentration of the species {state}{species_name} of the cell model in {place} of \
         each voxel of tissue: a state of the SBML model {model_id}{model_name}, in its \
         compartment {compartment}."
    );
    if species.is_some_and(|s| s.amount) {
        description.push_str(
            " The model holds the species as an amount (hasOnlySubstanceUnits); the image holds \
             its concentration, the amount over the size of its compartment in the voxel.",
        );
    }
    let links: Vec<String> = (coupling.species.iter())
        .map(|l| {
            format!(
                "its species {} is the amount of the field {}",
                l.species, l.field
            )
        })
        .collect();
    let bile = (volumes.bile.as_deref()).map_or(String::new(), |b| format!(", {b} its bile"));
    let mut method = format!(
        "The SBML model in every voxel of tissue, its compartment {} the voxel's blood, {} its \
         hepatocytes{bile}, integrated by a Rodas3 per voxel over each split step and coupled to \
         the transport by operator splitting: {} (docs/methods/voxel/cells.md).",
        volumes.blood,
        volumes.cells,
        links.join(", ")
    );
    if !model.references.is_empty() {
        method.push_str(&format!(
            " The model's annotation: {}.",
            model.references.join("; ")
        ));
    }
    if let Some(sbo) = &model.sbo {
        method.push_str(&format!(" Its SBO term: {sbo}."));
    }
    let inputs = (coupling.species.iter())
        .map(|l| {
            input(
                &l.field,
                None,
                &format!(
                    "the field the species {} of the model exchanges with",
                    l.species
                ),
            )
        })
        .collect();
    let rtol = keys.source("/cells/rtol", "the cell solver's relative tolerance");
    let atol = keys.source("/cells/atol", "the cell solver's absolute tolerance");
    let mut parameters = vec![
        of_study("split step", coupling.split_step, "s"),
        sourced("relative tolerance", coupling.rtol, "", rtol),
        sourced("absolute tolerance", coupling.atol, "mM", atol),
        of_study("time unit", coupling.time_unit_s, "s"),
    ];
    for p in &coupling.parameters {
        if let Coefficient::Constant(value) = p.value {
            parameters.push(of_study(&p.id, value, ""));
        }
    }
    ImageInfo {
        long_name: name.unwrap_or(state).to_string(),
        units,
        kind: ImageKind::CellState,
        description,
        derivation: Derivation {
            method,
            inputs,
            parameters,
            level: None,
        },
    }
}

/// Where each of `agents` is, in words: `ged in the blood, the lumen of A and the cells; ged_bile
/// in the bile and the lumen of B`.
fn agents_in(agents: &[ResolvedAgent]) -> String {
    let words: Vec<String> = (agents.iter())
        .map(|agent| {
            let places: Vec<String> = (agent.compartments.iter())
                .map(|c| format!("the {}", c.compartment))
                .collect();
            let places = match places.as_slice() {
                [] => "no compartment".to_string(),
                [one] => one.clone(),
                [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
            };
            format!("{} in {places}", agent.field)
        })
        .collect();
    if words.is_empty() {
        "none, the study gives no agent".into()
    } else {
        words.join("; ")
    }
}

/// The inputs and the coefficients of `agents`, each per compartment: an input of the
/// concentration (`agent concentration`) and the coefficients `first` and `second` (where the
/// protocol has them), named `<first> of <field> in <compartment>` in `units`.
fn agent_terms(
    agents: &[ResolvedAgent],
    first: &str,
    second: Option<&str>,
    units: &str,
) -> (Vec<DerivationInput>, Vec<Parameter>) {
    let mut inputs = Vec::new();
    let mut parameters = Vec::new();
    for agent in agents {
        for AgentCompartment {
            compartment,
            input: name,
            first: value,
            second: other,
        } in &agent.compartments
        {
            inputs.push(input(name, Some(compartment), "agent concentration"));
            let field = &agent.field;
            parameters.push(Parameter {
                name: format!("{first} of {field} in {compartment}"),
                value: value.value,
                units: units.into(),
                source: value.source.clone(),
            });
            if let (Some(second), Some(other)) = (second, other) {
                parameters.push(Parameter {
                    name: format!("{second} of {field} in {compartment}"),
                    value: other.value,
                    units: units.into(),
                    source: other.source.clone(),
                });
            }
        }
    }
    (inputs, parameters)
}

/// The description of the image `mri` of `protocol` with its agents `agents` as the observation
/// resolved them: the spoiled gradient echo, its parameters, and per agent and compartment the
/// concentration it reads and its r1 and r2* with their sources, each value of the sequence and
/// of the tissue the study's where its file `keys` gives it, else the contract's default (the
/// gadoxetate model's); at the protocol's level (`None` for level 0, as [`Derivation::level`] has
/// it).
pub fn mri_info(protocol: &MriProtocol, agents: &[ResolvedAgent], keys: &StudyKeys) -> ImageInfo {
    let m = protocol.level;
    let volume = match m {
        0 => "Level 0, the voxel grid, is the MRI volume".to_string(),
        m => {
            let n = 1u64 << m;
            format!(
                "Level {m} is the MRI volume, each of its voxels the mean signal of the {n} x {n} \
                 x {n} voxels of the grid it holds"
            )
        }
    };
    let description = format!(
        "The MRI signal of a spoiled gradient echo of each voxel, relative to the proton density \
         M0, from the tissue's relaxation and the concentrations of the contrast agents in the \
         compartments of the voxel: {}. {volume}.",
        agents_in(agents)
    );
    let method = "S = M0 sin(a) (1 - E1) / (1 - cos(a) E1) exp(-TE R2*) with E1 = exp(-TR R1), \
                  of the rates R1 = 1/T1 + sum r1 v C and R2* = 1/T2* + sum r2* v C over each \
                  agent and compartment of the voxel: v the compartment's share of the voxel (the \
                  blood phi t, the hepatocytes (1 - phi - beta) t, the bile beta t, the lumen of \
                  a tree its share of the voxel's lumen) and C the agent's concentration there \
                  (the field's in the blood and the bile, the cell species' in the hepatocytes, \
                  in the lumen the storage-weighted mean of the voxel's group of vessel pieces). \
                  Each coarse level is the \
                  plain mean of the signals of its block: the signal is averaged, not the \
                  concentrations (docs/methods/voxel/observation.md)."
        .to_string();
    let protocol_default = |what: &str| format!("the {what} of the gadoxetate model's protocol");
    let tissue_default = |what: &str| {
        format!(
            "the {what} of the liver tissue without agent of the gadoxetate model, a property of \
             the tissue"
        )
    };
    let of = |name: &str, value: f64, units: &str, key: &str, what: String| {
        let source = keys.source(&format!("/voxel/mri/{key}"), &what);
        sourced(name, value, units, source)
    };
    let mut parameters = vec![
        of(
            "TR",
            protocol.tr_s,
            "s",
            "tr_s",
            protocol_default("repetition time"),
        ),
        of(
            "TE",
            protocol.te_s,
            "s",
            "te_s",
            protocol_default("echo time"),
        ),
        of(
            "flip angle",
            protocol.flip_deg,
            "deg",
            "flip_deg",
            protocol_default("flip angle"),
        ),
        of(
            "M0",
            protocol.m0,
            "",
            "m0",
            protocol_default("proton density"),
        ),
        of("T1", protocol.t1_s, "s", "t1_s", tissue_default("T1")),
        of("T2*", protocol.t2s_s, "s", "t2s_s", tissue_default("T2*")),
    ];
    if let Some(field_t) = protocol.field_t {
        parameters.push(of_study("field strength", field_t, "T"));
    }
    let (inputs, relaxivities) = agent_terms(agents, "r1", Some("r2*"), "1/(mM s)");
    parameters.extend(relaxivities);
    ImageInfo {
        long_name: "MRI signal".into(),
        units: String::new(),
        kind: ImageKind::Observation,
        description,
        derivation: Derivation {
            method,
            inputs,
            parameters,
            level: (m > 0).then_some(m),
        },
    }
}

/// The description of the image `ct` of `protocol` with its agents `agents` as the observation
/// resolved them: the linear attenuation, the tissue's without agent and per agent and
/// compartment the concentration it reads and its attenuation per mM.
pub fn ct_info(protocol: &CtProtocol, agents: &[ResolvedAgent]) -> ImageInfo {
    let description = format!(
        "The X-ray attenuation of each voxel in Hounsfield units, linear in the concentrations \
         of the contrast agents in the compartments of the voxel: {}.",
        agents_in(agents)
    );
    let method = "HU = hu0 + sum k v C over each agent and compartment of the voxel: v the \
                  compartment's share of the voxel (the blood phi t, the hepatocytes (1 - phi - \
                  beta) t, the lumen of a tree its share of the voxel's lumen) and C the agent's \
                  concentration there. Each coarse level is the plain mean of its block \
                  (docs/methods/voxel/observation.md)."
        .to_string();
    let mut parameters = vec![of_study("hu0", protocol.hu0, "HU")];
    let (inputs, attenuations) = agent_terms(agents, "k", None, "HU/mM");
    parameters.extend(attenuations);
    ImageInfo {
        long_name: "CT attenuation".into(),
        units: "HU".into(),
        kind: ImageKind::Observation,
        description,
        derivation: Derivation {
            method,
            inputs,
            parameters,
            level: None,
        },
    }
}

/// The parameters of the blood's Darcy solve of `perfusion` with the pressures `roots` at the
/// trees' roots: the viscosity, the permeability, each boundary's pressure but a root's, each
/// root's pressure with its source and each tree's conductance below its terminals.
fn blood_parameters(perfusion: &contracts::Perfusion, roots: &[RootPressure]) -> Vec<Parameter> {
    let mut parameters = vec![of_study("viscosity", perfusion.viscosity, "Pa s")];
    if let Some(k) = constant(&perfusion.k_across) {
        parameters.push(of_study("permeability", k, "um^2"));
    }
    let boundaries = (perfusion.boundaries.iter()).filter(|b| roots.iter().all(|r| r.tag != b.tag));
    for boundary in boundaries {
        let name = format!("pressure at {}", boundary.tag);
        parameters.push(of_study(name, boundary.pressure, "Pa"));
    }
    for root in roots {
        let name = format!("pressure at {}", root.tag);
        parameters.push(sourced(name, root.pressure_pa, "Pa", root.source.clone()));
    }
    for (tree, total) in &perfusion.terminal_conductance_total_um3_per_s_pa {
        let name = format!("conductance below the terminals of {}", tree.letter());
        parameters.push(of_study(name, *total, "um^3/(s Pa)"));
    }
    parameters
}

/// What the bile's fraction of the tissue is the default of.
const BILE_FRACTION: &str = "the bile's share of the tissue, about the canalicular volume of rat \
                             liver by stereology (Blouin, Bolender and Weibel 1977), rounded up \
                             for the ductules the tree does not resolve";

/// The parameters of the bile's Darcy solve of `bile`, each the study's where its file `keys`
/// gives it, else the contract's default: its share of the tissue, the secretion, the viscosity,
/// the permeability and the pressure at B's root.
fn bile_parameters(bile: &Bile, keys: &StudyKeys) -> Vec<Parameter> {
    let of = |name: &str, value: f64, units: &str, key: &str, what: &str| {
        sourced(
            name,
            value,
            units,
            keys.source(&format!("/bile/{key}"), what),
        )
    };
    vec![
        of(
            "bile fraction",
            bile.fraction,
            "",
            "fraction",
            BILE_FRACTION,
        ),
        of(
            "secretion",
            bile.secretion_per_s,
            "1/s",
            "secretion_per_s",
            "the hepatocytes' secretion of bile fluid, about 0.3 uL/min per mL of liver in \
             fasting patients",
        ),
        of(
            "viscosity",
            bile.viscosity,
            "Pa s",
            "viscosity",
            "the bile's viscosity, that of water",
        ),
        of(
            "permeability",
            bile.k,
            "um^2",
            "k",
            "the bile's permeability, calibrated so the highest bile pressure in set 10 is the \
             canalicular secretory pressure of about 2 kPa",
        ),
        of(
            "pressure at B_root",
            bile.root_pressure_pa,
            "Pa",
            "root_pressure_pa",
            "the common bile duct's pressure in healthy volunteers by endoscopic manometry \
             (Carr-Locke and Gregg 1981)",
        ),
    ]
}

/// The description of the property `name` of the run `run` (its study's perfusion and bile):
/// `pressure` and `pressure_bile` (the Darcy solves), `velocity_x`, `_y`, `_z` and
/// `velocity_bile_x`, `_y`, `_z` (their definition), `lumen_fraction` and `tissue_fraction` (how
/// the vessel pieces or the lobules are rasterized, nothing with beads), `held_tag` (the beads or
/// a lobule's veins) and a lobule's `zonation`.
///
/// Errors: [`VoxelError::Store`] for a name of no property of a run's store, a property of the
/// bile of a study without the bile, `held_tag` of the trees, `zonation` of a voxels scene, and a
/// study without perfusion.
pub fn property_info(name: &str, run: &RunContext) -> Result<ImageInfo, VoxelError> {
    let refused =
        |why: &str| VoxelError::Store(format!("the property '{name}' has no description: {why}"));
    let perfusion = (run.study.perfusion.as_ref()).ok_or_else(|| refused("no perfusion"))?;
    let of_bile = || (run.study.bile.as_ref()).ok_or_else(|| refused("the study has no bile"));
    let geometry = run.geometry;
    let beads = geometry == Geometry::Beads;
    let fraction = |what: &str, description: String| {
        let method = match geometry {
            Geometry::Beads => {
                "The beads mode carves no lumen: every voxel is tissue, its lumen \
                                fraction 0 and its tissue fraction 1 \
                                (docs/methods/voxel/geometry.md)."
            }
            Geometry::Trees => {
                "64 stratified samples per voxel, the centres of a 4 x 4 x 4 \
                                subdivision, tested against the vessel pieces of every tree of \
                                the vessel set, each a capsule (the points within its radius of \
                                the segment between its ends), joined by OR: the lumen fraction \
                                is the share of the samples inside a capsule, a multiple of 1/64, \
                                the tissue fraction the rest. Each coarse level is the plain mean \
                                of its block (docs/methods/voxel/geometry.md)."
            }
            Geometry::Lobules => {
                "64 stratified samples per voxel, the centres of a 4 x 4 x 4 \
                                  subdivision, tested against the lobules' level set: the tissue \
                                  fraction is the share of the samples in the tissue (off the \
                                  veins, inside the outer border and, in 3D, below the slab's \
                                  height), a multiple of 1/64, the lumen fraction the rest. Each \
                                  coarse level is the plain mean of its block \
                                  (docs/methods/voxel/geometry.md)."
            }
        };
        ImageInfo {
            long_name: what.into(),
            units: String::new(),
            kind: ImageKind::Property,
            description,
            derivation: Derivation {
                method: method.into(),
                inputs: Vec::new(),
                parameters: (!beads)
                    .then(|| Parameter {
                        name: "samples per voxel".into(),
                        value: 64.0,
                        units: String::new(),
                        source: None,
                    })
                    .into_iter()
                    .collect(),
                level: None,
            },
        }
    };
    let held = match geometry {
        Geometry::Beads => " and in a voxel a bead holds",
        Geometry::Lobules => " and in a voxel a vein holds",
        Geometry::Trees => "",
    };
    let velocity = |phase: Phase, axis: &str| {
        let of = phase_name(phase);
        let pressure = pressure_of(phase);
        ImageInfo {
            long_name: format!("Darcy velocity of the {of} along {axis}"),
            units: "um/s".into(),
            kind: ImageKind::Property,
            description: format!(
                "The Darcy velocity of the {of} in the tissue at the centre of each voxel along \
                 +{axis}, NaN outside the tissue{held}. A coarse level is the mean of its voxels \
                 weighted by their tissue fraction."
            ),
            derivation: Derivation {
                method: format!(
                    "The mean of the flows through the voxel's two faces along {axis}, each g (p_v \
                     - p_w) of the face's conductance g and the pressures of the {of}'s Darcy \
                     solve on its two sides (0 through a closed face and past the grid), over a \
                     face's area h^2 (docs/methods/voxel/perfusion.md)."
                ),
                inputs: vec![
                    input(pressure, Some(of), "the pressures of the solve"),
                    input("tissue_fraction", None, "the weight of the coarse levels"),
                ],
                parameters: Vec::new(),
                level: None,
            },
        }
    };
    let rtol = run.perfusion_rtol;
    let unknowns = match geometry {
        Geometry::Trees => "the voxels and the nodes",
        Geometry::Beads | Geometry::Lobules => "the voxels",
    };
    let carried = match geometry {
        Geometry::Beads => {
            "held at the pressures of the beads at the terminals of A, P and V (held_tag)"
                .to_string()
        }
        Geometry::Lobules => {
            "held at the pressures of the portal and the central veins (held_tag), \
                              each face from a free voxel to a vein's wall of the conductance \
                              over the distance from the voxel's centre to the wall"
                .to_string()
        }
        Geometry::Trees => format!(
            "joined to the Poiseuille flow along the vessel pieces of the trees {} through the \
             wells of their terminals, the roots' pressures its boundaries",
            tree_list(&run.blood_trees)
        ),
    };
    let info = match name {
        "pressure" => ImageInfo {
            long_name: "Pressure of the blood".into(),
            units: "Pa".into(),
            kind: ImageKind::Property,
            description: "The steady pressure of the blood in the tissue of each voxel, NaN in a \
                          voxel that holds no tissue or is closed off. A coarse level is the \
                          plain mean of its block."
                .into(),
            derivation: Derivation {
                method: format!(
                    "The steady Darcy flow of the blood through the tissue, a porous medium of \
                     the permeability k and the viscosity mu over its tissue fraction, {carried}; \
                     solved for the pressures of {unknowns} by the preconditioned \
                     conjugate gradient to a relative residual of {rtol:e} \
                     (docs/methods/voxel/perfusion.md)."
                ),
                inputs: vec![input(
                    "tissue_fraction",
                    None,
                    "the share of each voxel the blood flows through",
                )],
                parameters: blood_parameters(perfusion, &run.blood_roots),
                level: None,
            },
        },
        "pressure_bile" => ImageInfo {
            long_name: "Pressure of the bile".into(),
            units: "Pa".into(),
            kind: ImageKind::Property,
            description: "The steady pressure of the bile in the tissue of each voxel, NaN where \
                          the bile has no tissue. A coarse level is the plain mean of its block."
                .into(),
            derivation: Derivation {
                method: format!(
                    "The steady Darcy flow of the bile the hepatocytes secrete, through the \
                     tissue's bile, a porous medium of the permeability k and the bile's \
                     viscosity, into the terminals of the biliary tree B and along B to its root \
                     B_root at its pressure; solved as the blood's, to a relative residual of \
                     {rtol:e} (docs/methods/voxel/perfusion.md)."
                ),
                inputs: vec![input(
                    "tissue_fraction",
                    None,
                    "the share of each voxel the bile flows through",
                )],
                parameters: bile_parameters(of_bile()?, run.keys),
                level: None,
            },
        },
        "velocity_x" => velocity(Phase::Blood, "x"),
        "velocity_y" => velocity(Phase::Blood, "y"),
        "velocity_z" => velocity(Phase::Blood, "z"),
        "velocity_bile_x" | "velocity_bile_y" | "velocity_bile_z" => {
            of_bile()?;
            velocity(Phase::Bile, &name[name.len() - 1..])
        }
        "lumen_fraction" => fraction(
            "Lumen fraction",
            match geometry {
                Geometry::Beads => {
                    "The share of each voxel the lumen of the vessels fills: \
                                    none, the beads mode carves no lumen."
                }
                Geometry::Trees => {
                    "The share of each voxel the lumen of the vessels fills: \
                                    those of every tree of the vessel set, the blood's of A, P \
                                    and V and, where the set has it, the bile ducts of B."
                }
                Geometry::Lobules => {
                    "The share of each voxel outside the tissue: in the lumen \
                                      of a vein, or past the lobules' outer border."
                }
            }
            .into(),
        ),
        "tissue_fraction" => fraction(
            "Tissue fraction",
            "The share of each voxel the tissue fills, 1 less its lumen fraction.".into(),
        ),
        "held_tag" if beads => ImageInfo {
            long_name: "Bead".into(),
            units: String::new(),
            kind: ImageKind::Property,
            description: "The bead each voxel lies in: 0 none, 1 arterial, 2 portal, 3 venous, \
                          the tags of the group's attribute tags (A_terminal, P_terminal, \
                          V_terminal) in their order. A coarse level is the plain mean of its \
                          block."
                .into(),
            derivation: Derivation {
                method: "Each terminal of the trees A, P and V is a bead of the radius \
                         max(bead_um, the lumen radius of its vessel): every voxel whose centre \
                         lies within it holds the pressure of its tree's tag (A_terminal, \
                         P_terminal, V_terminal), a voxel in several beads the one whose surface \
                         is farthest from its centre (docs/methods/voxel/perfusion.md)."
                    .into(),
                inputs: Vec::new(),
                parameters: Vec::new(),
                level: None,
            },
        },
        "held_tag" if geometry == Geometry::Lobules => ImageInfo {
            long_name: "Vein".into(),
            units: String::new(),
            kind: ImageKind::Property,
            description: "The vein each voxel's centre lies in: 0 none, 1 a portal vein, 2 a \
                          central vein, the tags of the group's attribute tags (the scene's \
                          corner.tag and centre.tag) in their order. A held voxel keeps its \
                          wall's pressure and its inflow's concentration. A coarse level is the \
                          plain mean of its block."
                .into(),
            derivation: Derivation {
                method: "A voxel is held where the signed distance from its centre to the \
                         nearest vessel wall of the lobules is below 0, by the kind of that \
                         vessel; in 3D the centre's height taken within the slab \
                         (docs/methods/voxel/geometry.md)."
                    .into(),
                inputs: Vec::new(),
                parameters: Vec::new(),
                level: None,
            },
        },
        "zonation" if geometry == Geometry::Lobules => ImageInfo {
            long_name: "Zonation".into(),
            units: String::new(),
            kind: ImageKind::Property,
            description: "The relative position of each voxel's centre between the walls, 0 on \
                          the portal and 1 on the central walls, NaN in a voxel without tissue: \
                          the value the study's tables over the zonation map read, the cells' \
                          parameters among them. A coarse level is the plain mean of its block."
                .into(),
            derivation: Derivation {
                method: "The lobules' relative position at the voxel's centre, as the finite \
                         elements sample the zonation map at their points \
                         (docs/methods/voxel/geometry.md)."
                    .into(),
                inputs: Vec::new(),
                parameters: Vec::new(),
                level: None,
            },
        },
        _ => return Err(refused("no property of a run's store is named so")),
    };
    Ok(info)
}
