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
//! On the CPU and on a CUDA device (`kernels/observe.cu`) alike, in double; every sum over voxels
//! per fixed brick of the grid in the shape of [`crate::reduce`], so the curves are the same bits
//! on any number of threads, and on a device in double the CPU's bits but where the MRI's `exp`
//! differs from the host's. On a device the images are made by the run's one pyramid of its
//! flows, level 0 written there.

mod cpu;
pub(crate) mod gpu;
pub mod lumen;
pub mod regions;
pub mod signal;

use contracts::{
    ContractError, FieldSpec, GADOXETATE_R1_CELLS, MriProtocol, Precision, Shares, VoxelOptions,
    voxel_field,
};

use std::sync::{Arc, OnceLock};

use crate::cells::{CellCompartment, CellModel, Cells};
use crate::cuda::CudaDevice;
use crate::cuda::memory::ObserveSizes;
use crate::reduce::{Accumulator, Neumaier};
use crate::store::{OutputPlan, Total};
use crate::transport::{PendingLevels, Transport};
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

/// The signals of each voxel ([`Snapshot::signals`]), in double, NaN in a bead voxel.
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

/// The images of the species states the cells of `model` store: the name `cells.<state>`, the
/// place among the stored states and the weight of the coarse levels.
fn cell_images(model: &CellModel) -> Vec<(String, usize, ImageWeight)> {
    (model.stored.iter().enumerate())
        .filter(|&(_, &k)| model.species[k])
        .map(|(j, &k)| {
            let weight = match model.compartment[k] {
                CellCompartment::Blood => ImageWeight::Blood,
                // The bile's volume `beta t` is a constant multiple of the hepatocytes' `(1 - phi
                // - beta) t`, so it weighs a block's mean as theirs does.
                CellCompartment::Cells | CellCompartment::Bile => ImageWeight::Cells,
                CellCompartment::Fixed(_) | CellCompartment::None => ImageWeight::Plain,
            };
            (format!("cells.{}", model.source.state_ids[k]), j, weight)
        })
        .collect()
}

/// The names of the images of a run's store besides the fields' with the options `options` and
/// the cell model `model`, in order, as [`Observation::images`] gives them: `cells.<state>` per
/// species state the cells store, then `mri` and `ct` where the study has them.
pub fn image_names(options: &VoxelOptions, model: Option<&CellModel>) -> Vec<String> {
    let cells = model.into_iter().flat_map(cell_images);
    (cells.map(|(name, _, _)| name))
        .chain(options.mri.as_ref().map(|_| "mri".to_string()))
        .chain(options.ct.as_ref().map(|_| "ct".to_string()))
        .collect()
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
            model.cells_compartment(),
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
        CellCompartment::Bile => "the bile, cells.volumes.bile",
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
    /// The coupled law's species in the hepatocytes (`cells.volumes.cells`), by their place
    /// among the stored states, with their coefficients over the coupled species': the field's
    /// amount in the cells of the region curves (those of a compartment of a fixed size, the
    /// bile and the like, are no cells).
    in_cells: Vec<(usize, f64)>,
}

/// A time course of the curves: its name, units and description.
#[derive(Debug, Clone)]
struct Column {
    name: String,
    units: &'static str,
    description: String,
}

/// The observation of a run ([`Observation::new`]), see the module documentation.
#[derive(Debug)]
pub struct Observation {
    /// The grid.
    grid: Grid,
    /// The tissue fraction of each voxel, the problem's ([`crate::Fractions::tissue`]).
    tissue: Arc<[f32]>,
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
    /// Its arrays and kernels on a CUDA device where it takes the curves there
    /// ([`Observation::on_device`]).
    device: OnceLock<gpu::DeviceObservation>,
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
        let coupled = model.map(|m| m.blood_link().field.as_str());
        let fields = (fields.iter())
            .map(|f| {
                Ok(ObservedField {
                    id: f.id.clone(),
                    porosity: voxel_field(f, None)?.porosity,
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
                let field = field_of("cells.species[0]", &model.blood_link().field)?;
                Some(CellsOf {
                    porosity: fields[field].porosity,
                    images: cell_images(model),
                    in_cells: (crate::cells::coupled_terms(model).into_iter())
                        .filter(|&(j, _)| {
                            model.compartment[model.stored[j]] == CellCompartment::Cells
                        })
                        .collect(),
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
            tissue: Arc::clone(tissue),
            beads: problem.bead_tag.clone(),
            fields,
            lumen,
            regions,
            mri,
            ct,
            mri_level: options.mri.as_ref().map(|m| m.level),
            cells,
            columns: Vec::new(),
            device: OnceLock::new(),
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
                    _ => "the hepatocytes (its law's species in cells.volumes.cells)",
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

    /// The names of the curves [`Snapshot::curves`] gives, in its order: per region `r`
    /// (`all` first) and field `id` `region.<r>.<id>.amount.blood`, `.amount.lumen`, for the
    /// field of the cells `.amount.cells`, then `region.<r>.<id>.mean.` of the same, and per
    /// region `region.<r>.mri` and `region.<r>.ct` where the study has them. None without
    /// regions, MRI and CT.
    pub fn names(&self) -> Vec<String> {
        self.columns.iter().map(|c| c.name.clone()).collect()
    }

    /// The totals of the curves `curves`, the values of [`Snapshot::curves`] at each stop, a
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

    /// The counts of its arrays on a CUDA device ([`crate::cuda::memory::observe_bytes`]): its
    /// lumen map's, its fields', its regions' and its quantities'; none (all 0) where it takes no
    /// curves, which needs none.
    pub fn device_sizes(&self) -> ObserveSizes {
        if !self.takes_curves() {
            return ObserveSizes::default();
        }
        let lumen = &self.lumen;
        ObserveSizes {
            dims: self.grid.dims,
            lumen_voxels: lumen.lumen_voxels().len() as u64,
            groups: lumen.groups() as u64,
            pieces: lumen.pieces().len() as u64,
            outside: lumen.outside().len() as u64,
            fields: self.fields.len() as u64,
            regions: self.regions.len() as u64,
            quantities: self.quantities() as u64,
            beads: !self.beads.is_empty(),
        }
    }

    /// The quantities of each region summed over its voxels: per field the blood's amount and
    /// volume, the lumen's, and for the cells' field the hepatocytes' (the amount of the law's
    /// species in them over the voxel volume, and their share of the voxel); then the MRI's sum
    /// and count of finite signals, and the CT's.
    fn quantities(&self) -> usize {
        let per_field: usize = (self.fields.iter())
            .map(|f| if f.cells { 6 } else { 4 })
            .sum();
        per_field + 2 * usize::from(self.mri.is_some()) + 2 * usize::from(self.ct.is_some())
    }

    /// The curves ([`Snapshot::curves`]) from the sums of the quantities of each region `sums`
    /// (region `r`'s quantity `k` at `r q + k`, [`Observation::quantities`]) and per field the
    /// amount and the volume of the pieces outside the box `outside`, which count in `all`
    /// alone.
    fn curves_from(&self, mut sums: Vec<Neumaier>, outside: &[[Neumaier; 2]]) -> Vec<f64> {
        let q = self.quantities();
        let mut at = 0;
        for (field, [amount, volume]) in self.fields.iter().zip(outside) {
            sums[at + 2].merge(*amount);
            sums[at + 3].merge(*volume);
            at += if field.cells { 6 } else { 4 };
        }
        let volume = self.grid.voxel_volume_um3();
        let mean = |amount: f64, volume: f64| {
            if volume > 0.0 {
                amount / volume
            } else {
                f64::NAN
            }
        };
        let mut curves = Vec::new();
        for r in 0..self.regions.len() {
            let sums: Vec<f64> = sums[r * q..(r + 1) * q].iter().map(|s| s.value()).collect();
            let mut at = 0;
            for field in &self.fields {
                let x = &sums[at..];
                if field.cells {
                    let cells = volume * x[4];
                    curves.extend([x[0], x[2], cells]);
                    curves.extend([mean(x[0], x[1]), mean(x[2], x[3]), mean(cells, x[5])]);
                    at += 6;
                } else {
                    curves.extend([x[0], x[2], mean(x[0], x[1]), mean(x[2], x[3])]);
                    at += 4;
                }
            }
            for _ in (self.mri.iter().map(|_| ())).chain(self.ct.iter().map(|_| ())) {
                curves.push(mean(sums[at], sums[at + 1]));
                at += 2;
            }
        }
        curves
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
    /// Makes the observation's arrays and kernels on the CUDA device `device` in `precision`, that
    /// of the transports it is to observe there: its program compiled, its lumen map uploaded and
    /// its sums allocated, checked against the device's free memory before
    /// ([`crate::cuda::memory::observe_bytes`]). A run makes them before it solves the perfusion,
    /// where the study has regions, MRI or CT; the cells' images alone need none.
    ///
    /// Errors: [`VoxelError::Contract`] where the observation takes no curves or is on a device
    /// already, or for a constant of its program which is not finite; [`VoxelError::Memory`]
    /// where its arrays do not fit the device; [`VoxelError::Cuda`] where NVRTC or the driver
    /// fail.
    pub fn on_device(&self, device: &CudaDevice, precision: Precision) -> Result<(), VoxelError> {
        if !self.takes_curves() {
            return Err(invalid(
                "the observation takes no curves: the cells' images need no arrays of its own"
                    .into(),
            ));
        }
        if self.device.get().is_some() {
            return Err(invalid("the observation is on a device already".into()));
        }
        let made = gpu::DeviceObservation::new(self, device, precision)?;
        self.device
            .set(made)
            .map_err(|_| invalid("the observation is on a device already".into()))
    }

    /// The bytes of local memory per thread of each kernel of the observation's program on
    /// `device` in `precision`, by the kernel's name: for the tests, which hold them to none.
    ///
    /// Errors: those of [`Observation::on_device`]'s compilation; [`VoxelError::Cuda`] where the
    /// driver fails.
    #[doc(hidden)]
    pub fn kernels_local_bytes(
        &self,
        device: &CudaDevice,
        precision: Precision,
    ) -> Result<Vec<(String, i32)>, VoxelError> {
        gpu::kernels_local_bytes(self, device, precision)
    }

    /// The observation of the transports of the study's fields `transports` (in their order) and
    /// the cells `cells` now ([`Snapshot`]): its curves, its signals and its images, the lumen of
    /// each group of the lumen map taken once for all of them. On the CPU over the transports'
    /// and the cells' states on the host; on a CUDA device over theirs there, with its arrays
    /// there ([`Observation::on_device`]) where it takes the curves, one snapshot at a time.
    ///
    /// Errors: [`VoxelError::Contract`] for transports other than one per field of the study
    /// where the study has regions, MRI or CT, cells missing where the study has them,
    /// transports and cells not all on the CPU or all on the same flows of a CUDA device, the
    /// observation's arrays not on the transports' device in their precision, and a second
    /// snapshot on a device while one lives; [`VoxelError::Cuda`] where a copy or a launch
    /// fails.
    pub fn at<'a>(
        &'a self,
        transports: &[&'a Transport],
        cells: Option<&'a Cells>,
    ) -> Result<Snapshot<'a>, VoxelError> {
        if self.cells.is_some() && cells.is_none() {
            return Err(invalid("the observation needs the cells".into()));
        }
        let on_device = (transports.iter())
            .map(|t| t.device_blood().is_some())
            .chain(cells.map(|c| c.on_device().is_some()));
        let on_device: Vec<bool> = on_device.collect();
        let now = if on_device.iter().any(|&d| d) {
            if !on_device.iter().all(|&d| d) {
                return Err(invalid(
                    "the observation takes transports and cells all on the CPU or all on a CUDA \
                     device"
                        .into(),
                ));
            }
            Now::Cuda(gpu::DeviceView::new(self, transports, cells)?)
        } else if self.takes_curves() {
            // The view of the transports and the cells on the CPU where the study has regions,
            // MRI or CT; the cells' images alone need none.
            Now::Cpu(Some(cpu::View::new(self, transports, cells)?))
        } else {
            Now::Cpu(None)
        };
        Ok(Snapshot {
            of: self,
            cells,
            now,
        })
    }
}

/// The sums of a snapshot before they are made curves ([`Snapshot::sums`]): for the tests.
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RegionSums {
    /// Per region and quantity ([`Observation::quantities`]) the sum over its voxels, region `r`'s
    /// quantity `k` at `r q + k`.
    pub regions: Vec<Neumaier>,
    /// Per field the amount and the volume of the pieces outside the box.
    pub outside: Vec<[Neumaier; 2]>,
}

/// An image of the store besides the fields' at an output time ([`Snapshot::images`]).
pub struct Image {
    /// Its name ([`Observation::images`]).
    pub name: String,
    /// How its coarse levels average a block.
    pub weight: ImageWeight,
    /// The first of its levels ([`OutputPlan::first`]).
    pub first: usize,
    /// Its levels from `first` on ([`Observation::image_levels`]): made on the host, or made on
    /// a CUDA device and on their way to the host.
    pub levels: PendingLevels,
}

/// The states a snapshot observes, where they are.
enum Now<'a> {
    /// On the CPU: the view of the transports and the cells where the study has regions, MRI or
    /// CT.
    Cpu(Option<cpu::View<'a>>),
    /// On a CUDA device.
    Cuda(gpu::DeviceView<'a>),
}

/// The observation of a run's states at one time ([`Observation::at`]).
pub struct Snapshot<'a> {
    /// The observation.
    of: &'a Observation,
    /// The cells, where the study has them.
    cells: Option<&'a Cells>,
    /// The states.
    now: Now<'a>,
}

impl Snapshot<'_> {
    /// The curves, a value per name of [`Observation::names`] in its order (none without
    /// regions, MRI and CT): each amount a sum over the voxels of the region per fixed brick of
    /// the grid ([`crate::reduce`]), the lumen's over the pieces of each voxel (and for `all`
    /// then over the pieces outside the box, ascending), the cells' that of the coupled law's
    /// species in the hepatocytes (`cells.volumes.cells`, each by its coefficient in the law);
    /// each mean the amount over the compartment's volume (NaN where it is 0); the MRI's and the
    /// CT's the mean over the region's voxels of their finite values. On the threads of the
    /// rayon pool it is called in; the same bits on any number of them. On a CUDA device summed
    /// there per brick (a blood or lumen amount in single precision with its cell's register)
    /// and the bricks combined on the host in the CPU's tree.
    ///
    /// Errors: none on the CPU; [`VoxelError::Cuda`] where a launch or a copy fails.
    pub fn curves(&self) -> Result<Vec<f64>, VoxelError> {
        if !self.of.takes_curves() {
            return Ok(Vec::new());
        }
        let RegionSums { regions, outside } = self.sums()?;
        Ok(self.of.curves_from(regions, &outside))
    }

    /// The sums the curves are made of ([`Snapshot::curves`]), each with its compensation: for
    /// the tests, which compare a device's bits with the CPU's before the curves round them.
    /// None where the study has no regions, MRI or CT.
    ///
    /// Errors: none on the CPU; [`VoxelError::Cuda`] where a launch or a copy fails.
    #[doc(hidden)]
    pub fn sums(&self) -> Result<RegionSums, VoxelError> {
        match &self.now {
            Now::Cpu(view) => Ok(view
                .as_ref()
                .map_or_else(RegionSums::default, cpu::View::sums)),
            Now::Cuda(view) => view.sums(),
        }
    }

    /// The MRI signal and the CT attenuation of every voxel, in double, NaN in a bead voxel;
    /// `None` each where the study has no such protocol: for the tests, which a run never calls.
    /// On a CUDA device made there in a buffer of a double per voxel, freed once copied, which
    /// [`crate::cuda::memory::observe_bytes`] does not count.
    ///
    /// Errors: none on the CPU; [`VoxelError::Cuda`] where an allocation, a launch or a copy
    /// fails.
    #[doc(hidden)]
    pub fn signals(&self) -> Result<Signals, VoxelError> {
        let of = self.of;
        let values = |mri: bool| match &self.now {
            Now::Cpu(view) => {
                let view = view.as_ref().expect("a view with MRI or CT");
                Ok(view.signal_values(mri))
            }
            Now::Cuda(view) => view.signal_values(mri),
        };
        Ok(Signals {
            mri: of.mri.is_some().then(|| values(true)).transpose()?,
            ct: of.ct.is_some().then(|| values(false)).transpose()?,
        })
    }

    /// The images ([`Observation::images`], in its order) `plan` writes at the output time of
    /// index `time`, each handed to `each` once made, so the host holds one image's level 0 at
    /// a time: per species state of the cells its concentration in its compartment
    /// ([`Cells::each_state`], NaN in a voxel without a cell), its coarse levels weighted by its
    /// compartment's volume (plain for one of a fixed size); the MRI signal and the CT
    /// attenuation as `float`, plain. Each from its first level ([`OutputPlan::first`]); an
    /// image the plan does not write then is not made. On a CUDA device each made there by the
    /// run's one pyramid of the flows, from a level 0 written there, and on its way to the host
    /// as it is handed on.
    ///
    /// Errors: those of [`Cells::each_state`] and of `each`; on a CUDA device
    /// [`VoxelError::Cuda`] where a launch, a copy or a host buffer's allocation fails.
    pub fn images(
        &self,
        plan: &OutputPlan,
        time: usize,
        each: &mut dyn FnMut(Image) -> Result<(), VoxelError>,
    ) -> Result<(), VoxelError> {
        let of = self.of;
        let image = |name: &str, weight: ImageWeight, levels: PendingLevels| Image {
            name: name.to_string(),
            weight,
            first: levels.first(),
            levels,
        };
        match &self.now {
            Now::Cpu(view) => {
                let mut make = |name: &str, first: usize, values: Vec<f32>, weight| {
                    let made = of.image_levels(values, weight, first);
                    each(image(name, weight, PendingLevels::ready(first, made)))
                };
                if let (Some(cells_of), Some(cells)) = (&of.cells, self.cells) {
                    let states: Vec<usize> = (cells_of.images.iter())
                        .filter(|(name, _, _)| plan.first(name, time).is_some())
                        .map(|&(_, j, _)| j)
                        .collect();
                    if !states.is_empty() {
                        cells.each_state(&states, &mut |j, values| {
                            let (name, _, weight) = (cells_of.images.iter())
                                .find(|&&(_, k, _)| k == j)
                                .expect("a state of the images");
                            let first = plan.first(name, time).expect("a state written now");
                            make(name, first, values, *weight)
                        })?;
                    }
                }
                for (mri, present) in [(true, of.mri.is_some()), (false, of.ct.is_some())] {
                    let name = if mri { "mri" } else { "ct" };
                    if let (true, Some(first)) = (present, plan.first(name, time)) {
                        let view = view.as_ref().expect("a view with MRI or CT");
                        make(name, first, view.signal_floats(mri), ImageWeight::Plain)?;
                    }
                }
            }
            Now::Cuda(view) => {
                if let (Some(cells_of), Some(cells)) = (&of.cells, self.cells) {
                    let cells = cells.on_device().expect("cells on the device");
                    for (name, j, weight) in &cells_of.images {
                        if let Some(first) = plan.first(name, time) {
                            each(image(name, *weight, cells.image(*j, *weight, first)?))?;
                        }
                    }
                }
                for (mri, present) in [(true, of.mri.is_some()), (false, of.ct.is_some())] {
                    let name = if mri { "mri" } else { "ct" };
                    if let (true, Some(first)) = (present, plan.first(name, time)) {
                        each(image(name, ImageWeight::Plain, view.image(mri, first)?))?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, OnceLock};

    use super::{CellsOf, ImageWeight, LumenMap, Observation, Regions};
    use crate::Grid;

    /// An observation of a grid of 66 x 1 x 1 voxels (two levels, the second of 33 voxels, each
    /// the block of two) with the tissue fractions `tissue` and cells coupled to a field of
    /// `porosity`, no regions, MRI or CT.
    fn observation(tissue: Vec<f32>, porosity: f64) -> Observation {
        let grid = Grid {
            min_um: [0.0; 3],
            voxel_um: 10.0,
            dims: [66, 1, 1],
        };
        Observation {
            grid,
            tissue: Arc::from(tissue),
            beads: Vec::new(),
            fields: Vec::new(),
            lumen: LumenMap::default(),
            regions: Regions::new(&grid, &[]),
            mri: None,
            ct: None,
            mri_level: None,
            cells: Some(CellsOf {
                porosity,
                images: Vec::new(),
                in_cells: Vec::new(),
            }),
            columns: Vec::new(),
            device: OnceLock::new(),
        }
    }

    #[test]
    fn a_blood_image_averages_a_block_by_the_porosity_times_the_tissue_fraction() {
        // The blocks of level 1: voxels 0 and 1 (tissue 1 and 0.5), 2 and 3 (a NaN value
        // beside tissue 0.25), 4 and 5 (no tissue) and the rest (tissue 1, values 0). At
        // porosity 0.5 the blood's weights are 0.5 and 0.25, so block 0's mean is
        // (0.5 * 1 + 0.25 * 4) / 0.75 = 2 where the plain mean is 2.5; block 1 the one value;
        // block 2 has no blood, NaN, where the plain mean is 3.5.
        let mut tissue = vec![1.0f32; 66];
        tissue[1] = 0.5;
        tissue[3] = 0.25;
        (tissue[4], tissue[5]) = (0.0, 0.0);
        let mut values = vec![0.0f32; 66];
        values[..6].copy_from_slice(&[1.0, 4.0, f32::NAN, 3.0, 3.0, 4.0]);
        let of = observation(tissue.clone(), 0.5);
        let levels = of.image_levels(values.clone(), ImageWeight::Blood, 0);
        assert_eq!(levels.len(), 2);
        assert_eq!(levels[0].len(), 66);
        assert_eq!(levels[1].len(), 33);
        assert_eq!(levels[1][..2], [2.0, 3.0]);
        assert!(levels[1][2].is_nan(), "{:?}", &levels[1][..3]);
        assert!(levels[1][3..].iter().all(|&x| x == 0.0));
        let plain = of.image_levels(values.clone(), ImageWeight::Plain, 0);
        assert_eq!(plain[1][..3], [2.5, 3.0, 3.5]);
        // From level 1 alone: the same level 1.
        let coarse = of.image_levels(values.clone(), ImageWeight::Blood, 1);
        assert_eq!(coarse.len(), 1);
        assert!(
            coarse[0]
                .iter()
                .zip(&levels[1])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        // At porosity 1 the blood is the whole tissue (the same means) and the cells have none:
        // the cells' image is NaN in every coarse voxel.
        let all_blood = observation(tissue, 1.0);
        let blood = all_blood.image_levels(values.clone(), ImageWeight::Blood, 1);
        assert!(
            blood[0]
                .iter()
                .zip(&levels[1])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let cells = all_blood.image_levels(values, ImageWeight::Cells, 1);
        assert!(cells[0].iter().all(|x| x.is_nan()));
    }
}
