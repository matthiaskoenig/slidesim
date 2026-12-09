//! The description of each image of a run's store ([`ImageInfo`]), its group's attribute
//! `slidesim`: the name to show, the units, a paragraph of what the image shows and how its values
//! come about (the method, the inputs with their compartments, the parameters with their sources
//! and the level). Each is made from the values the run computes the image with: a field's from
//! the study ([`field_info`]), a cell state's from the SBML file and the study's `cells`
//! ([`cell_state_info`]), the MRI's and the CT's from the agents as the observation resolved them
//! ([`mri_info`], [`ct_info`]), a property's from the perfusion and the bile
//! ([`property_info`]).
//!
//! A value the run reads from the study has the source [`the_study`]: the study as the run
//! loaded it, its defaults filled in, which the run's record holds (`settings`). A relaxivity the
//! MRI takes from the tables of Ziemian et al. (2021) has theirs ([`ziemian_2021`]).

use contracts::{
    Bile, CellsSpec, Coefficient, CtProtocol, Derivation, DerivationInput, FieldSpec, ImageInfo,
    ImageKind, MriProtocol, Parameter, Perfusion, Phase, Source, Study,
};

use crate::cells::ModelInfo;
use crate::observe::{AgentCompartment, ResolvedAgent};

/// A value with where it comes from: `None` where it is a choice of the model.
#[derive(Debug, Clone, PartialEq)]
pub struct Sourced {
    /// The value.
    pub value: f64,
    /// Its source.
    pub source: Option<Source>,
}

/// The source of a value the study gives, or its defaults fill in: the study as the run loaded
/// it.
pub fn the_study() -> Source {
    Source {
        citation: "the study".into(),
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

/// The source of gadoxetate's r1 in the hepatocytes, [`contracts::GADOXETATE_R1_CELLS`]: the
/// parameter `r1_ged` of the gadoxetate model.
pub fn gadoxetate_model_r1() -> Source {
    Source {
        citation: "the gadoxetate model's r1_ged (gdeobdtpa_liver.xml)".into(),
        doi: None,
    }
}

/// A parameter `name` of `value` in `units` from the study.
fn of_study(name: impl Into<String>, value: f64, units: &str) -> Parameter {
    Parameter {
        name: name.into(),
        value,
        units: units.into(),
        source: Some(the_study()),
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

/// The description of the field `field` of `study`: the concentration the transport carries in
/// its phase, the scheme, the flows of its phase, its inflows and the cells' exchange with it,
/// its diffusion coefficient, its share of the tissue, its start and the step.
pub fn field_info(field: &FieldSpec, study: &Study) -> ImageInfo {
    let id = field.id.as_str();
    let phase = phase_name(field.phase);
    let (place, trees, carrier, share) = match field.phase {
        Phase::Blood => (
            "the blood of the tissue's sinusoids",
            "A, P and V",
            "the blood's perfusion",
            constant(&field.porosity).map(|phi| ("porosity", phi)),
        ),
        Phase::Bile => (
            "the bile of the tissue's canaliculi",
            "B",
            "the bile's flow from the secreting tissue to B's root B_root",
            study.bile.as_ref().map(|b| ("bile fraction", b.fraction)),
        ),
    };
    let moved = if field.advection {
        format!("carried by {carrier} and diffusing in the tissue")
    } else {
        "diffusing in the tissue, carried by no flow".to_string()
    };
    let description = format!(
        "The concentration of {id} in {place} of each voxel (the image) and in the lumen of the \
         vessel pieces of {trees} (vessels/{id}), {moved}. A coarse level is the mean of its \
         voxels weighted by their {phase} volume, the concentration of the {phase} of the block."
    );
    let mut method = format!(
        "Finite volumes over the voxels of tissue and the vessel pieces: the advection by the \
         steady flows of the {phase}'s Darcy solve, first-order upwind and implicit at the end of \
         each step, the diffusion explicit at its start; each step solved exactly by one sweep \
         over the cells in the order of their upwind graph (docs/methods/voxel/transport.md)."
    );
    let mut inputs = Vec::new();
    if field.advection {
        inputs.push(input(
            pressure_of(field.phase),
            Some(phase),
            "the flows of the phase, from its Darcy solve",
        ));
    }
    let inflows = (study.voxel.iter())
        .flat_map(|v| v.inflow.iter())
        .filter(|inflow| inflow.field == field.id);
    for inflow in inflows {
        inputs.push(input(
            &inflow.tag,
            None,
            "the concentration flowing in over time (voxel.inflow)",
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
    if let Some((name, value)) = share {
        parameters.push(of_study(name, value, ""));
    }
    parameters.push(of_study("initial concentration", field.initial, "mM"));
    parameters.push(of_study("time step", study.time.dt, "s"));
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
/// `model` (what its SBML file says of it) coupled by `coupling`, the study's `cells`: the SBML
/// species (its id, name, compartment and units), the model's id, name, MIRIAM references and
/// SBO term, where its compartment lies in a voxel, and the coupling: the fields it exchanges
/// with, the split step and the tolerances.
pub fn cell_state_info(model: &ModelInfo, state: &str, coupling: &CellsSpec) -> ImageInfo {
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
    let description = format!(
        "The concentration of the species {state}{species_name} of the cell model in {place} of \
         each voxel of tissue: a state of the SBML model {model_id}{model_name}, in its \
         compartment {compartment}."
    );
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
    let mut parameters = vec![
        of_study("split step", coupling.split_step, "s"),
        of_study("relative tolerance", coupling.rtol, ""),
        of_study("absolute tolerance", coupling.atol, "mM"),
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
/// concentration it reads and its r1 and r2* with their sources; at the protocol's level (`None`
/// for level 0, as [`Derivation::level`] has it).
pub fn mri_info(protocol: &MriProtocol, agents: &[ResolvedAgent]) -> ImageInfo {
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
                  the vessel pieces' nearest the voxel in the lumen). Each coarse level is the \
                  plain mean of the signals of its block: the signal is averaged, not the \
                  concentrations (docs/methods/voxel/observation.md)."
        .to_string();
    let mut parameters = vec![
        of_study("TR", protocol.tr_s, "s"),
        of_study("TE", protocol.te_s, "s"),
        of_study("flip angle", protocol.flip_deg, "deg"),
        of_study("M0", protocol.m0, ""),
        of_study("T1", protocol.t1_s, "s"),
        of_study("T2*", protocol.t2s_s, "s"),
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

/// The parameters of the blood's Darcy solve of `perfusion`: the viscosity, the permeability,
/// each boundary's pressure and each tree's conductance below its terminals.
fn blood_parameters(perfusion: &Perfusion) -> Vec<Parameter> {
    let mut parameters = vec![of_study("viscosity", perfusion.viscosity, "Pa s")];
    if let Some(k) = constant(&perfusion.k_across) {
        parameters.push(of_study("permeability", k, "um^2"));
    }
    for boundary in &perfusion.boundaries {
        let name = format!("pressure at {}", boundary.tag);
        parameters.push(of_study(name, boundary.pressure, "Pa"));
    }
    for (tree, total) in &perfusion.terminal_conductance_total_um3_per_s_pa {
        let name = format!("conductance below the terminals of {}", tree.letter());
        parameters.push(of_study(name, *total, "um^3/(s Pa)"));
    }
    parameters
}

/// The parameters of the bile's Darcy solve of `bile`: its share of the tissue, the secretion,
/// the viscosity, the permeability and the pressure at B's root.
fn bile_parameters(bile: &Bile) -> Vec<Parameter> {
    vec![
        of_study("bile fraction", bile.fraction, ""),
        of_study("secretion", bile.secretion_per_s, "1/s"),
        of_study("viscosity", bile.viscosity, "Pa s"),
        of_study("permeability", bile.k, "um^2"),
        of_study("pressure at B_root", bile.root_pressure_pa, "Pa"),
    ]
}

/// The description of the property `name` of a run of the perfusion `perfusion` and the bile
/// `bile` (where the study has it): `pressure` and `pressure_bile` (the Darcy solves),
/// `velocity_x`, `_y`, `_z` and `velocity_bile_x`, `_y`, `_z` (their definition),
/// `lumen_fraction` and `tissue_fraction` (how the vessel pieces are rasterized) and `bead_tag`.
///
/// # Panics
///
/// Where `name` is no property of a run's store, or a property of the bile without `bile`.
pub fn property_info(name: &str, perfusion: &Perfusion, bile: Option<&Bile>) -> ImageInfo {
    let of_bile = || bile.unwrap_or_else(|| panic!("the property {name} needs the bile"));
    let fraction = |what: &str, description: String| {
        let method = "64 stratified samples per voxel, the centres of a 4 x 4 x 4 subdivision, \
                      tested against the vessel pieces of the four trees, each a capsule (the \
                      points within its radius of the segment between its ends), joined by OR: \
                      the lumen fraction is the share of the samples inside a capsule, a multiple \
                      of 1/64, the tissue fraction the rest. The beads mode carves no lumen: every \
                      voxel is tissue. Each coarse level is the plain mean of its block \
                      (docs/methods/voxel/geometry.md)."
            .to_string();
        ImageInfo {
            long_name: what.into(),
            units: String::new(),
            kind: ImageKind::Property,
            description,
            derivation: Derivation {
                method,
                inputs: Vec::new(),
                parameters: vec![Parameter {
                    name: "samples per voxel".into(),
                    value: 64.0,
                    units: String::new(),
                    source: None,
                }],
                level: None,
            },
        }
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
                 +{axis}, NaN outside the tissue and in a voxel a bead holds. A coarse level is \
                 the mean of its voxels weighted by their tissue fraction."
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
    match name {
        "pressure" => ImageInfo {
            long_name: "Pressure of the blood".into(),
            units: "Pa".into(),
            kind: ImageKind::Property,
            description: "The steady pressure of the blood in the tissue of each voxel, NaN in a \
                          voxel that holds no tissue or is closed off. A coarse level is the \
                          plain mean of its block."
                .into(),
            derivation: Derivation {
                method: "The steady Darcy flow of the blood through the tissue, a porous medium \
                         of the permeability k and the viscosity mu over its tissue fraction, \
                         joined to the Poiseuille flow along the vessel pieces of the trees A, P \
                         and V through the wells of their terminals (with beads, through the \
                         bead voxels), the roots' pressures its boundaries; solved for the \
                         pressures of the voxels and the nodes by the preconditioned conjugate \
                         gradient to a relative residual of 1e-10 \
                         (docs/methods/voxel/perfusion.md)."
                    .into(),
                inputs: vec![input(
                    "tissue_fraction",
                    None,
                    "the share of each voxel the blood flows through",
                )],
                parameters: blood_parameters(perfusion),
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
                method: "The steady Darcy flow of the bile the hepatocytes secrete, through the \
                         tissue's bile, a porous medium of the permeability k and the bile's \
                         viscosity, into the terminals of the biliary tree B and along B to its \
                         root B_root at its pressure; solved as the blood's \
                         (docs/methods/voxel/perfusion.md)."
                    .into(),
                inputs: vec![input(
                    "tissue_fraction",
                    None,
                    "the share of each voxel the bile flows through",
                )],
                parameters: bile_parameters(of_bile()),
                level: None,
            },
        },
        "velocity_x" => velocity(Phase::Blood, "x"),
        "velocity_y" => velocity(Phase::Blood, "y"),
        "velocity_z" => velocity(Phase::Blood, "z"),
        "velocity_bile_x" | "velocity_bile_y" | "velocity_bile_z" => {
            of_bile();
            velocity(Phase::Bile, &name[name.len() - 1..])
        }
        "lumen_fraction" => fraction(
            "Lumen fraction",
            "The share of each voxel the lumen of the vessels fills: the blood's vessels of A, P \
             and V and the bile ducts of B."
                .into(),
        ),
        "tissue_fraction" => fraction(
            "Tissue fraction",
            "The share of each voxel the tissue fills, 1 less its lumen fraction.".into(),
        ),
        "bead_tag" => ImageInfo {
            long_name: "Bead".into(),
            units: String::new(),
            kind: ImageKind::Property,
            description: "The bead each voxel lies in, in the beads mode: 0 none, 1 arterial, 2 \
                          portal, 3 venous. A coarse level is the plain mean of its block."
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
        _ => panic!("no property of a run's store is named {name}"),
    }
}
