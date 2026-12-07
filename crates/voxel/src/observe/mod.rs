//! The observation of a voxel run ([`Observation`]): the MRI signal and the CT attenuation of
//! every voxel, the time courses of the amounts, the mean concentrations and the signals over the
//! regions of the study, and the images of the store besides the fields: the cells' species, the
//! MRI and the CT.
//!
//! A voxel holds three compartments, each a share of it: the blood of its tissue (`porosity t`
//! for a field of that porosity and the tissue fraction `t`), its cells (`(1 - porosity) t`) and
//! the lumen of the vessels (`1 - t` in the trees mode; 0 with beads, which do not transport the
//! trees). The blood's concentration is the transport's, the cells' that of the agent's species
//! of the cell model in the hepatocytes, the lumen's that of the vessel pieces of the voxel's
//! group ([`LumenMap`]). A bead voxel holds none of them: its signal and attenuation are NaN.
//!
//! The MRI's rates of a voxel are `R1 = 1 / T1 + sum r1 v C` and `R2* = 1 / T2* + sum r2* v C`
//! over its agents and their compartments ([`signal::rate`]), its signal the spoiled gradient
//! echo of them ([`signal::spgr`]); the CT's attenuation `HU = hu0 + sum k v C`
//! ([`signal::hounsfield`]). The images average the signal, not the concentrations: level `m` of
//! `mri` (the protocol's `level`) is the MRI volume, each voxel the plain mean of the signals of
//! its `2^m` voxels on a side.
//!
//! On the CPU, in double; every sum over voxels per fixed brick of the grid in the shape of
//! [`crate::reduce`], so the curves are the same bits on any number of threads.

mod cpu;
pub mod lumen;
pub mod regions;
pub mod signal;

use contracts::{
    ContractError, FieldSpec, GADOXETATE_R1_CELLS, MriProtocol, Shares, VoxelOptions, voxel_field,
};

use crate::cells::{CellCompartment, CellModel, Cells};
use crate::store::{FieldLevels, Total};
use crate::transport::Transport;
use crate::{Grid, PerfusionProblem, VoxelError};

pub use lumen::LumenMap;
pub use regions::Regions;
use signal::MriConstants;

/// How the coarse levels of an image average the voxels of a block
/// ([`crate::store::multiscale::coarse_levels`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageWeight {
    /// By each voxel's blood volume `porosity t` (of the cells' field): a concentration in the
    /// blood.
    Blood,
    /// By each voxel's cell volume `(1 - porosity) t`: a concentration in the hepatocytes.
    Cells,
    /// Plainly: a signal, or a concentration in a compartment of a fixed size.
    Plain,
}

/// The signals of each voxel ([`Observation::signals`]), in double, NaN in a bead voxel.
#[derive(Debug, Clone, PartialEq)]
pub struct Signals {
    /// The MRI signal per voxel ([`crate::Grid::index`] order), where the study has MRI.
    pub mri: Option<Vec<f64>>,
    /// The CT attenuation in HU per voxel, where the study has CT.
    pub ct: Option<Vec<f64>>,
}

/// Whether the study's `voxel` options ask for an observation: regions, MRI or CT.
pub fn observes(options: &VoxelOptions) -> bool {
    !options.regions.is_empty() || options.mri.is_some() || options.ct.is_some()
}

/// The check of the agents' `cell_species` of `options` against the cell model `model`: each is
/// a species state of the model in its cells' compartment (`cells.volumes.cells`). A run makes
/// it as it loads the model, before it touches its outputs.
///
/// Errors: [`VoxelError::Contract`] naming the agent's key, the species and the compartment.
pub fn check_cell_species(options: &VoxelOptions, model: &CellModel) -> Result<(), VoxelError> {
    for (key, species) in agent_species(options) {
        cell_state(model, &key, &species)?;
    }
    Ok(())
}

/// The key and the cell species of every agent of `options` which names one.
fn agent_species(options: &VoxelOptions) -> Vec<(String, String)> {
    let mri = (options.mri.iter().flat_map(|m| m.agents.iter().enumerate()))
        .filter_map(|(i, a)| Some((format!("voxel.mri.agents[{i}]"), a.cell_species.clone()?)));
    let ct = (options.ct.iter().flat_map(|c| c.agents.iter().enumerate()))
        .filter_map(|(i, a)| Some((format!("voxel.ct.agents[{i}]"), a.cell_species.clone()?)));
    mri.chain(ct).collect()
}

/// The place among the stored states of `model` of its species state `species` in the cells'
/// compartment, named by the agent `key`.
fn cell_state(model: &CellModel, key: &str, species: &str) -> Result<usize, VoxelError> {
    let ids = &model.source.state_ids;
    let k = ids.iter().position(|id| id == species);
    let in_cells =
        k.filter(|&k| model.species[k] && model.compartment[k] == CellCompartment::Cells);
    match in_cells.and_then(|k| model.stored.iter().position(|&s| s == k)) {
        Some(j) => Ok(j),
        None => Err(invalid(format!(
            "{key}.cell_species '{species}': not a species state of the cell model in \
             cells.volumes.cells '{}' ({})",
            model.source.parameter_ids[1],
            match k {
                None => "the model has no such state".to_string(),
                Some(k) if !model.species[k] => "the state is no species amount".to_string(),
                Some(k) => format!("it lies in {}", place(model.compartment[k])),
            }
        ))),
    }
}

/// Where a state lies, in words.
fn place(compartment: CellCompartment) -> &'static str {
    match compartment {
        CellCompartment::Blood => "the blood, cells.volumes.blood",
        CellCompartment::Cells => "the cells",
        CellCompartment::Fixed(_) => "a compartment of a fixed size",
        CellCompartment::None => "no compartment",
    }
}

/// Errors: [`VoxelError::Contract`] with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

/// A field of the study as the observation sees it.
#[derive(Debug, Clone)]
struct ObservedField {
    /// Its id.
    id: String,
    /// Its porosity: its blood's share of the tissue.
    porosity: f64,
    /// Whether the cells are coupled to it.
    cells: bool,
}

/// An agent of a protocol: a field, its species in the cells and a coefficient per compartment.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Agent {
    /// The field, by its place among the study's.
    field: usize,
    /// Its species in the cells, by its place among the stored states; `None`: none there.
    cell: Option<usize>,
    /// The coefficients in the blood, the lumen and the cells: r1 (MRI) or k (CT).
    first: [f64; 3],
    /// The r2* in the blood, the lumen and the cells (MRI); 0 for CT.
    second: [f64; 3],
}

/// The cells as the observation sees them.
#[derive(Debug, Clone)]
struct CellsOf {
    /// The porosity of the field they are coupled to.
    porosity: f64,
    /// The images of their species states: the name, the place among the stored states and the
    /// weight.
    images: Vec<(String, usize, ImageWeight)>,
    /// The coupled law's states but the coupled species, by their place among the stored
    /// states, with their coefficients over the coupled species'.
    terms: Vec<(usize, f64)>,
}

/// A time course of the curves: its name, units and description.
#[derive(Debug, Clone)]
struct Column {
    name: String,
    units: &'static str,
    description: String,
}

/// The observation of a run ([`Observation::new`]), see the module documentation.
#[derive(Debug, Clone)]
pub struct Observation {
    /// The grid.
    grid: Grid,
    /// The tissue fraction of each voxel.
    tissue: Vec<f32>,
    /// The bead tag of each voxel with beads; empty in the trees mode.
    beads: Vec<u8>,
    /// The study's fields.
    fields: Vec<ObservedField>,
    /// The lumen of the voxels: empty where the study has neither regions, MRI nor CT.
    lumen: LumenMap,
    /// The regions of the curves.
    regions: Regions,
    /// The MRI's constants and agents.
    mri: Option<(MriConstants, Vec<Agent>)>,
    /// The CT's attenuation without agent and its agents.
    ct: Option<(f64, Vec<Agent>)>,
    /// The MRI's level.
    mri_level: Option<u32>,
    /// The cells, where the study has them.
    cells: Option<CellsOf>,
    /// The curves, where the study has regions, MRI or CT.
    columns: Vec<Column>,
}

impl Observation {
    /// The observation of `options` (its `regions`, `mri` and `ct`) over the grid of `problem`
    /// with the study's fields `fields` and its cell model `model`, on the threads of the rayon
    /// pool it is called in: the lumen map of the problem's graph and tissue where the study has
    /// regions, MRI or CT ([`observes`]), and the images of the cells' species where it has cells.
    ///
    /// Errors: [`VoxelError::Contract`] for an agent's cell species that is no species state of
    /// the model in the cells ([`check_cell_species`]), and for what the contract's checks
    /// refuse: an agent's field or the cells' field not among `fields`, a field whose porosity
    /// the voxel engine does not take, a cell species without a model, and an agent without its
    /// blood's r1 or a field strength of the table.
    pub fn new(
        problem: &PerfusionProblem,
        options: &VoxelOptions,
        fields: &[FieldSpec],
        model: Option<&CellModel>,
    ) -> Result<Observation, VoxelError> {
        let coupled = model.map(|m| m.field.as_str());
        let fields = (fields.iter())
            .map(|f| {
                Ok(ObservedField {
                    id: f.id.clone(),
                    porosity: voxel_field(f)?.porosity,
                    cells: coupled == Some(f.id.as_str()),
                })
            })
            .collect::<Result<Vec<_>, VoxelError>>()?;
        let field_of = |key: &str, id: &str| {
            (fields.iter().position(|f| f.id == id))
                .ok_or_else(|| invalid(format!("{key}.field '{id}': not a field of the study")))
        };
        let cells = match model {
            Some(model) => {
                check_cell_species(options, model)?;
                let field = field_of("cells.species[0]", &model.field)?;
                let images = (model.stored.iter().enumerate())
                    .filter(|&(_, &k)| model.species[k])
                    .map(|(j, &k)| {
                        let weight = match model.compartment[k] {
                            CellCompartment::Blood => ImageWeight::Blood,
                            CellCompartment::Cells => ImageWeight::Cells,
                            CellCompartment::Fixed(_) | CellCompartment::None => ImageWeight::Plain,
                        };
                        (format!("cells.{}", model.source.state_ids[k]), j, weight)
                    })
                    .collect();
                Some(CellsOf {
                    porosity: fields[field].porosity,
                    images,
                    terms: crate::cells::coupled_terms(model),
                })
            }
            None => None,
        };
        let cell_of = |key: &str, species: &Option<String>| match (species, model) {
            (None, _) => Ok(None),
            (Some(species), Some(model)) => cell_state(model, key, species).map(Some),
            (Some(species), None) => Err(invalid(format!(
                "{key}.cell_species '{species}': the study has no cells"
            ))),
        };
        let mri = match &options.mri {
            Some(protocol) => {
                let agents = (protocol.agents.iter().enumerate())
                    .map(|(i, a)| {
                        let key = format!("voxel.mri.agents[{i}]");
                        Ok(Agent {
                            field: field_of(&key, &a.field)?,
                            cell: cell_of(&key, &a.cell_species)?,
                            first: mri_r1(protocol, &a.r1, &key)?,
                            second: shares(&a.r2s, [0.0; 3]),
                        })
                    })
                    .collect::<Result<Vec<_>, VoxelError>>()?;
                Some((MriConstants::of(protocol), agents))
            }
            None => None,
        };
        let ct = match &options.ct {
            Some(protocol) => {
                let agents = (protocol.agents.iter().enumerate())
                    .map(|(i, a)| {
                        let key = format!("voxel.ct.agents[{i}]");
                        Ok(Agent {
                            field: field_of(&key, &a.field)?,
                            cell: cell_of(&key, &a.cell_species)?,
                            first: a.k,
                            second: [0.0; 3],
                        })
                    })
                    .collect::<Result<Vec<_>, VoxelError>>()?;
                Some((protocol.hu0, agents))
            }
            None => None,
        };
        let grid = problem.grid;
        let tissue = &problem.fractions.tissue;
        let lumen = if observes(options) {
            let graph = &problem.graph;
            let storage: Vec<f64> = graph.nodes.iter().map(|n| n.volume_um3).collect();
            LumenMap::new(graph, &grid, tissue, &storage)
        } else {
            LumenMap::default()
        };
        let regions = Regions::new(&grid, &options.regions);
        let mut observation = Observation {
            grid,
            tissue: tissue.clone(),
            beads: problem.bead_tag.clone(),
            fields,
            lumen,
            regions,
            mri,
            ct,
            mri_level: options.mri.as_ref().map(|m| m.level),
            cells,
            columns: Vec::new(),
        };
        if observes(options) {
            observation.columns = observation.make_columns();
        }
        Ok(observation)
    }

    /// The time courses of the curves, per region (`all` first) and field: the amounts in the
    /// blood, the lumen and, for the field of the cells, the cells, then the mean concentrations
    /// in the same compartments; then per region the mean MRI signal and the mean attenuation.
    fn make_columns(&self) -> Vec<Column> {
        let mut columns = Vec::new();
        let column = |name: String, units: &'static str, description: String| Column {
            name,
            units,
            description,
        };
        for r in self.regions.ids() {
            for field in &self.fields {
                let id = &field.id;
                let compartments: &[&str] = if field.cells {
                    &["blood", "lumen", "cells"]
                } else {
                    &["blood", "lumen"]
                };
                let of = |c: &str| match c {
                    "blood" => "the tissue's blood",
                    "lumen" => "the lumen of the vessel pieces lying in it",
                    _ => "the cells",
                };
                for c in compartments {
                    columns.push(column(
                        format!("region.{r}.{id}.amount.{c}"),
                        "mM um^3",
                        format!("the amount of {id} in {} of the region {r}", of(c)),
                    ));
                }
                for c in compartments {
                    columns.push(column(
                        format!("region.{r}.{id}.mean.{c}"),
                        "mM",
                        format!(
                            "the mean concentration of {id} in {} of the region {r}, its amount \
                             over its volume (NaN without one)",
                            of(c)
                        ),
                    ));
                }
            }
            if self.mri.is_some() {
                columns.push(column(
                    format!("region.{r}.mri"),
                    "1",
                    format!("the mean MRI signal of the voxels of the region {r} with a signal"),
                ));
            }
            if self.ct.is_some() {
                columns.push(column(
                    format!("region.{r}.ct"),
                    "HU",
                    format!("the mean CT attenuation of the voxels of the region {r} with one"),
                ));
            }
        }
        columns
    }

    /// Whether the run takes the curves: the study has regions, MRI or CT.
    pub fn takes_curves(&self) -> bool {
        !self.columns.is_empty()
    }

    /// The names of the curves [`Observation::take`] gives, in its order: per region `r`
    /// (`all` first) and field `id` `region.<r>.<id>.amount.blood`, `.amount.lumen`, for the
    /// field of the cells `.amount.cells`, then `region.<r>.<id>.mean.` of the same, and per
    /// region `region.<r>.mri` and `region.<r>.ct` where the study has them. None without
    /// regions, MRI and CT.
    pub fn names(&self) -> Vec<String> {
        self.columns.iter().map(|c| c.name.clone()).collect()
    }

    /// The totals of the curves `curves`, the values of [`Observation::take`] at each stop, a
    /// time course per name of [`Observation::names`].
    pub fn totals(&self, curves: &[Vec<f64>]) -> Vec<Total> {
        (self.columns.iter().enumerate())
            .map(|(i, c)| Total {
                name: c.name.clone(),
                units: c.units.into(),
                description: c.description.clone(),
                values: curves.iter().map(|values| values[i]).collect(),
            })
            .collect()
    }

    /// The names of the images of the store besides the fields', in order: `cells.<state>` per
    /// species state the cells store, then `mri` and `ct` where the study has them.
    pub fn images(&self) -> Vec<String> {
        let cells = self.cells.iter().flat_map(|c| c.images.iter());
        (cells.map(|(name, _, _)| name.clone()))
            .chain(self.mri.as_ref().map(|_| "mri".to_string()))
            .chain(self.ct.as_ref().map(|_| "ct".to_string()))
            .collect()
    }

    /// The MRI's level, `voxel.mri.level`; `None` without MRI.
    pub fn mri_level(&self) -> Option<u32> {
        self.mri_level
    }

    /// The regions of the curves.
    pub fn regions(&self) -> &Regions {
        &self.regions
    }

    /// The lumen of the voxels: empty without regions, MRI and CT.
    pub fn lumen(&self) -> &LumenMap {
        &self.lumen
    }

    /// The first level of the image `name` written at an output time of `levels`: that of a
    /// field ([`FieldLevels::first`]), and for `mri` and `ct` at most the MRI's level, so that
    /// the MRI volume (and the CT at its resolution) is written at every output time.
    pub fn first_level(&self, name: &str, levels: FieldLevels) -> usize {
        let first = levels.first(contracts::level_dims(self.grid.dims).len());
        match (name, self.mri_level) {
            ("mri" | "ct", Some(m)) => first.min(m as usize),
            _ => first,
        }
    }

    /// The levels from `first` on of an image whose level 0 is `values`, as the store writes
    /// them ([`crate::store::multiscale::levels_from`]): each coarse level the mean of its block
    /// weighted per `weight` (by the blood or the cell volume of the cells' field, or plain), on
    /// the threads of the rayon pool it is called in.
    pub fn image_levels(
        &self,
        values: Vec<f32>,
        weight: ImageWeight,
        first: usize,
    ) -> Vec<Vec<f32>> {
        let dims = contracts::level_dims(self.grid.dims);
        let porosity = self.cells.as_ref().map_or(1.0, |c| c.porosity);
        let share = match weight {
            ImageWeight::Blood => Some(porosity),
            ImageWeight::Cells => Some(1.0 - porosity),
            ImageWeight::Plain => None,
        };
        let weights: Option<Vec<f32>> = share.map(|share| {
            use rayon::prelude::*;
            (self.tissue.par_iter())
                .map(|&t| (share * f64::from(t)) as f32)
                .collect()
        });
        crate::store::multiscale::levels_from(&dims, values, weights.as_deref(), first)
    }
}

/// The r1 of an agent of `protocol` in the blood, the lumen and the cells from its `r1`: the
/// blood's given or the table's at the protocol's field strength, the lumen's given or the
/// blood's, the cells' given or [`GADOXETATE_R1_CELLS`].
///
/// Errors: [`VoxelError::Contract`] where neither gives the blood's (the study's check refuses
/// it as the study loads).
fn mri_r1(protocol: &MriProtocol, r1: &Shares, key: &str) -> Result<[f64; 3], VoxelError> {
    let blood = (r1.blood.or_else(|| protocol.blood_r1())).ok_or_else(|| {
        invalid(format!(
            "{key}.r1.blood: absent, and voxel.mri.field_t is no field strength of the table"
        ))
    })?;
    Ok(shares(
        r1,
        [blood, r1.lumen.unwrap_or(blood), GADOXETATE_R1_CELLS],
    ))
}

/// The values of `shares` in the blood, the lumen and the cells, each absent one its default of
/// `defaults`.
fn shares(shares: &Shares, defaults: [f64; 3]) -> [f64; 3] {
    [
        shares.blood.unwrap_or(defaults[0]),
        shares.lumen.unwrap_or(defaults[1]),
        shares.cells.unwrap_or(defaults[2]),
    ]
}

impl Observation {
    /// The curves now, a value per name of [`Observation::names`] in its order, of the
    /// transports of the study's fields `transports` (in their order) and the cells `cells`:
    /// each amount a sum over the voxels of the region per fixed brick of the grid
    /// ([`crate::reduce`]), the lumen's over the pieces of each voxel (and for `all` then over
    /// the pieces outside the box, ascending), the cells' the coupled field's amount in them
    /// ([`crate::cells::CellAmounts::coupled`]); each mean the amount over the compartment's
    /// volume (NaN where it is 0); the MRI's and the CT's the mean over the region's voxels of
    /// their finite values. On the threads of the rayon pool it is called in; the same bits on
    /// any number of them.
    ///
    /// Errors: [`VoxelError::Contract`] for transports other than one per field of the study,
    /// cells missing where the study has them, and a transport or cells on a CUDA device (the
    /// observation runs on the CPU alone so far).
    pub fn take(
        &self,
        transports: &[&Transport],
        cells: Option<&Cells>,
    ) -> Result<Vec<f64>, VoxelError> {
        let view = cpu::View::new(self, transports, cells)?;
        Ok(view.curves())
    }

    /// The MRI signal and the CT attenuation of every voxel now, in double, NaN in a bead
    /// voxel, of the transports `transports` and the cells `cells` as [`Observation::take`]
    /// takes them.
    ///
    /// Errors: those of [`Observation::take`].
    pub fn signals(
        &self,
        transports: &[&Transport],
        cells: Option<&Cells>,
    ) -> Result<Signals, VoxelError> {
        let view = cpu::View::new(self, transports, cells)?;
        Ok(Signals {
            mri: self.mri.is_some().then(|| view.signal_values(true)),
            ct: self.ct.is_some().then(|| view.signal_values(false)),
        })
    }

    /// The images now, level 0 of each ([`Observation::images`], in its order) with the weight
    /// of its coarse levels: per species state of the cells its concentration in its
    /// compartment ([`Cells::states`], NaN in a voxel without a cell), weighted by its
    /// compartment's volume (plain for one of a fixed size); the MRI signal and the CT
    /// attenuation ([`Observation::signals`] as `float`), plain.
    ///
    /// Errors: those of [`Observation::take`] where the study has MRI or CT, and of
    /// [`Cells::states`].
    pub fn volumes(
        &self,
        transports: &[&Transport],
        cells: Option<&Cells>,
    ) -> Result<Vec<(String, Vec<f32>, ImageWeight)>, VoxelError> {
        let mut images = Vec::new();
        if let Some(of) = &self.cells {
            let cells = cells.ok_or_else(|| invalid("the observation needs the cells".into()))?;
            let mut states = cells.states()?;
            for (name, j, weight) in &of.images {
                images.push((name.clone(), std::mem::take(&mut states[*j]), *weight));
            }
        }
        if self.mri.is_some() || self.ct.is_some() {
            let view = cpu::View::new(self, transports, cells)?;
            for (mri, present) in [(true, self.mri.is_some()), (false, self.ct.is_some())] {
                if present {
                    let name = if mri { "mri" } else { "ct" };
                    images.push((name.into(), view.signal_floats(mri), ImageWeight::Plain));
                }
            }
        }
        Ok(images)
    }
}
