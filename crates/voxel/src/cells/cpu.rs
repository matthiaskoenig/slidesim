//! The cells on the CPU: the cell of each tissue cell of the transports of the linked fields,
//! stepped in blocks of cells on a rayon pool, each cell by [`couple`] in double precision, the
//! reference.

use std::sync::Arc;

use contracts::Phase;
use rayon::ThreadPool;
use rayon::prelude::*;

use super::coupling::{CellScratch, CellState, HostIntegrator, LinkState, Voxel, couple};
use super::{
    CellAmounts, CellInitial, CellModel, CellStats, EachState, PhaseShares, failure, size,
};
use crate::VoxelError;
use crate::reduce::{Accumulator, Neumaier, grid_sum};
use crate::transport::plan::NONE;
use crate::transport::{TransportPlan, as_value};

/// The cells of a block, the unit of work of the pool.
const BLOCK: usize = 16;

/// The cells of the transports of the linked fields on the CPU ([`super::Cells::Cpu`]), in
/// double precision.
#[derive(Debug)]
pub struct CpuCells {
    /// The cell model.
    model: Arc<CellModel>,
    /// Its integrator, in double.
    integrator: HostIntegrator<f64>,
    /// The plan of the transport of each linked field, in the order of the model's links: their
    /// tissue cells are the same, in the same order.
    plans: Vec<Arc<TransportPlan>>,
    /// The shares of the tissue's phases, the blood's the porosity of the fields of the blood
    /// phase.
    shares: PhaseShares,
    /// The pool the blocks run on.
    pool: ThreadPool,
    /// The voxel of each cell, its position in the whole grid ([`crate::Grid::index`]).
    voxels: Vec<u64>,
    /// Per cell its step and then its stored states, a cell after the other.
    cells: Vec<f64>,
    /// Per cell the values of the mapped parameters ([`CellModel::mapped_at`] of its voxel's
    /// map), a cell after the other; empty for a model without mapped parameters.
    mapped: Vec<f64>,
    /// The links in no law ([`super::CellLink::law`]), by their places among the model's links:
    /// the fields whose exchange with the cells the cells book.
    unlawed: Vec<usize>,
    /// Per link of `unlawed` the amount each cell gave its field in the last split step, `A' -
    /// A` in mM um^3.
    exchange: Vec<Vec<f64>>,
    /// Per link of `unlawed` the amount the cells gave its field since time 0, the sum of each
    /// split step's fixed-brick sum ([`grid_sum`]).
    exchanged: Vec<Neumaier>,
    /// The counts of the steps so far.
    stats: CellStats,
}

/// What a block of cells did in a split step.
#[derive(Debug, Clone, Copy, Default)]
struct Block {
    /// The accepted step attempts.
    accepted: u64,
    /// The rejected step attempts.
    rejected: u64,
    /// The largest projection.
    projection: f64,
    /// The first cell of the block which failed and its status.
    failure: Option<(usize, i32)>,
}

impl CpuCells {
    /// The cells of the tissue cells of the plans `plans` of the linked fields (one per link of
    /// `model`, in their order) with the cell model `model` and the tissue's phases `shares`, on
    /// a pool of `threads` threads, each cell's stored states from [`CellModel::initial`] in its
    /// voxel, its step 0, its values of the mapped parameters at the value of `map` (one per
    /// voxel of the grid; `None` for a model without mapped parameters) in its voxel.
    ///
    /// Errors: [`VoxelError::Contract`] for other than a plan per link, for plans whose tissue
    /// cells are not the first's, and for a model with mapped parameters without a map or a map
    /// of another number of values than the grid's voxels; [`VoxelError::Cells`] where the host
    /// build of the model fails;
    /// [`VoxelError::Solver`] where the pool cannot be built.
    pub(crate) fn new(
        model: Arc<CellModel>,
        plans: Vec<Arc<TransportPlan>>,
        shares: PhaseShares,
        threads: usize,
        map: Option<&[f32]>,
    ) -> Result<CpuCells, VoxelError> {
        if plans.len() != model.links.len() {
            return Err(super::invalid(format!(
                "the cells take a transport per linked field, {}, got {}",
                model.links.len(),
                plans.len()
            )));
        }
        let plan = &plans[0];
        for other in &plans[1..] {
            if !(other.fractions.shares_samples_with(&plan.fractions)
                && other.dims == plan.dims
                && other.tissue_cells == plan.tissue_cells)
            {
                return Err(super::invalid(
                    "the cells link the fields of one tissue: the linked fields' plans have \
                     other tissue cells"
                        .into(),
                ));
            }
        }
        // The map again here, the cells' own: a mapped parameter read without one would read past
        // the cells' values.
        let map = super::check_map(&model, map, plan.voxel_cell.len())?;
        let integrator = HostIntegrator::new(&model)?;
        let pool = (rayon::ThreadPoolBuilder::new().num_threads(threads).build())
            .map_err(|e| VoxelError::Solver(format!("a pool of {threads} threads: {e}")))?;
        // The voxel of each cell, its 64-bit position in the whole grid.
        let mut voxels = vec![0u64; plan.tissue_cells];
        for (v, &c) in plan.voxel_cell.iter().enumerate() {
            if c != NONE {
                voxels[c as usize] = v as u64;
            }
        }
        let width = model.stored.len() + 1;
        let volume = plan.grid.voxel_volume_um3();
        let mut cells = vec![0.0; voxels.len() * width];
        for (cell, &v) in cells.chunks_mut(width).zip(&voxels) {
            let t = f64::from(plan.fractions.tissue(v as usize));
            for (value, &k) in cell[1..].iter_mut().zip(&model.stored) {
                *value = match model.initial[k] {
                    CellInitial::Concentration(c) => c * size(&model, shares, k, t, volume),
                    CellInitial::Value(value) => value,
                };
            }
        }
        let mapped: Vec<f64> = match map {
            Some(map) => (voxels.iter())
                .flat_map(|&v| model.mapped_at(f64::from(map[v as usize])))
                .collect(),
            None => Vec::new(),
        };
        let unlawed: Vec<usize> = (model.links.iter().enumerate())
            .filter(|(_, l)| l.law.is_none())
            .map(|(l, _)| l)
            .collect();
        Ok(CpuCells {
            exchange: vec![vec![0.0; voxels.len()]; unlawed.len()],
            exchanged: vec![Neumaier::default(); unlawed.len()],
            unlawed,
            model,
            integrator,
            plans,
            shares,
            pool,
            voxels,
            cells,
            mapped,
            stats: CellStats::default(),
        })
    }

    /// The plans of the transports of the linked fields, in the order of the model's links.
    pub(crate) fn plans(&self) -> &[Arc<TransportPlan>] {
        &self.plans
    }

    /// The plan the cells' voxels and tissue fractions are read from, the first link's.
    fn plan(&self) -> &TransportPlan {
        &self.plans[0]
    }

    /// The step of every cell from `t0` s to `t1` s with the concentrations `fields` of the
    /// tissue cells of the linked fields, one per link in their order ([`couple`]), the cells in
    /// blocks on the pool, each block with its working arrays; for each link in no law the
    /// amount each cell gave its field, `S u' - S u`, summed per fixed brick of the grid into
    /// what the cells gave it since time 0 ([`CellAmounts::exchanged`]).
    ///
    /// Errors: [`VoxelError::CellStep`] naming the lowest failing voxel;
    /// [`VoxelError::Solver`] for a status the integrator does not define. After an error the
    /// cells and the fields are partly stepped (the blocks before and beside the failing one
    /// have stepped, a failing block up to its failing cell), so the run cannot continue from
    /// them.
    ///
    /// # Panics
    ///
    /// Where `fields` is not one per link.
    pub(crate) fn step(
        &mut self,
        fields: Vec<&mut [f64]>,
        t0: f64,
        t1: f64,
    ) -> Result<(), VoxelError> {
        assert_eq!(fields.len(), self.model.links.len(), "a field per link");
        let width = self.model.stored.len() + 1;
        let (model, integrator, plans, voxels, shares) = (
            &self.model,
            &self.integrator,
            &self.plans,
            &self.voxels,
            self.shares,
        );
        let (mapped, per_cell) = (&self.mapped, model.mapped_count());
        let plan = &plans[0];
        // The storage of a cell in a field of each phase, from a plan of the phase.
        let of_phase = |phase: Phase| (model.phase_links(phase).next()).map(|(l, _)| &plans[l]);
        let (blood_plan, bile_plan) = (of_phase(Phase::Blood), of_phase(Phase::Bile));
        let volume = plan.grid.voxel_volume_um3();
        let cells = &mut self.cells;
        let unlawed = &self.unlawed;
        // Per block of cells the block of each link's exchange in no law.
        let mut exchange_chunks: Vec<_> = (self.exchange.iter_mut())
            .map(|e| e.chunks_mut(BLOCK))
            .collect();
        let exchange_blocks: Vec<Vec<&mut [f64]>> = (0..voxels.len().div_ceil(BLOCK))
            .map(|_| {
                (exchange_chunks.iter_mut())
                    .map(|c| c.next().expect("a block of each exchange"))
                    .collect()
            })
            .collect();
        // Per block of cells the block of each field.
        let mut chunks: Vec<_> = fields.into_iter().map(|u| u.chunks_mut(BLOCK)).collect();
        let field_blocks: Vec<Vec<&mut [f64]>> = (0..voxels.len().div_ceil(BLOCK))
            .map(|_| {
                (chunks.iter_mut())
                    .map(|c| c.next().expect("a block of each field"))
                    .collect()
            })
            .collect();
        let blocks: Vec<Block> = self.pool.install(|| {
            (cells.par_chunks_mut(BLOCK * width))
                .zip(field_blocks)
                .zip(exchange_blocks)
                .enumerate()
                .map(|(b, ((cells, mut fields), mut exchange))| {
                    let mut block = Block::default();
                    let mut scratch = CellScratch::new(model);
                    // The fields in double: no rounding for the registers to keep.
                    let mut registers = vec![0.0; fields.len()];
                    for (i, cell) in cells.chunks_mut(width).enumerate() {
                        let c = b * BLOCK + i;
                        let voxel = Voxel {
                            tissue: plan.fractions.tissue(voxels[c] as usize),
                            shares,
                            volume,
                            storage: [
                                blood_plan.map_or(0.0, |p| p.storage[c]),
                                bile_plan.map_or(0.0, |p| p.storage[c]),
                            ],
                            mapped: &mapped[c * per_cell..(c + 1) * per_cell],
                        };
                        let (h, stored) = cell.split_first_mut().expect("a cell's step");
                        // The amount of each field in no law before the step.
                        let held = |fields: &[&mut [f64]], k: usize| {
                            let l = unlawed[k];
                            plans[l].storage[c] * fields[l][i]
                        };
                        for (k, e) in exchange.iter_mut().enumerate() {
                            e[i] = held(&fields, k);
                        }
                        let links = (fields.iter_mut())
                            .zip(registers.iter_mut())
                            .map(|(u, register)| LinkState {
                                u: &mut u[i],
                                register,
                            })
                            .collect();
                        let state = CellState { links, stored, h };
                        let coupled = couple(model, integrator, t0, t1, voxel, state, &mut scratch);
                        block.accepted += coupled.accepted;
                        block.rejected += coupled.rejected;
                        if coupled.status != 0 {
                            block.failure = Some((c, coupled.status));
                            break;
                        }
                        block.projection = block.projection.max(coupled.projection);
                        for (k, e) in exchange.iter_mut().enumerate() {
                            e[i] = held(&fields, k) - e[i];
                        }
                    }
                    block
                })
                .collect()
        });
        if let Some((c, status)) = blocks.iter().filter_map(|b| b.failure).min() {
            let voxel = plan.grid.ijk(voxels[c] as usize);
            return Err(failure(model, voxel, t0, t1, status));
        }
        // What the cells gave each field in no law, per fixed brick of the grid.
        let plan = &self.plans[0];
        let (dims, exchange) = (plan.dims, &self.exchange);
        let sums: Vec<Neumaier> = self.pool.install(|| {
            (exchange.iter())
                .map(|e| {
                    grid_sum::<Neumaier>(dims, |v| {
                        let c = plan.voxel_cell[v as usize];
                        (c != NONE).then(|| e[c as usize])
                    })
                })
                .collect()
        });
        for (total, sum) in self.exchanged.iter_mut().zip(sums) {
            total.merge(sum);
        }
        let stats = &mut self.stats;
        stats.split_steps += 1;
        for block in &blocks {
            stats.accepted += block.accepted;
            stats.rejected += block.rejected;
            stats.projection = stats.projection.max(block.projection);
        }
        Ok(())
    }

    /// The cell model.
    pub(crate) fn model(&self) -> &CellModel {
        &self.model
    }

    /// The stored states of the cell in the voxel `v`, `None` where it holds none.
    pub(crate) fn stored(&self, v: u64) -> Option<&[f64]> {
        let c = self.plan().voxel_cell[v as usize];
        let width = self.model.stored.len() + 1;
        (c != NONE).then(|| &self.cells[c as usize * width + 1..(c as usize + 1) * width])
    }

    /// The amounts of the cells ([`CellAmounts`]), each a fixed-brick sum over the voxels.
    pub(crate) fn amounts(&self) -> CellAmounts {
        let model = &self.model;
        let (dims, volume) = (self.plan().dims, self.plan().grid.voxel_volume_um3());
        self.pool.install(|| {
            let states = (model.stored.iter().enumerate())
                .filter(|&(_, &k)| model.species[k])
                .map(|(j, _)| {
                    volume * grid_sum::<Neumaier>(dims, |v| self.stored(v).map(|y| y[j])).value()
                })
                .collect();
            let coupled = (0..model.links.len())
                .filter(|&l| model.closes(l))
                .map(|l| {
                    let terms = coupled_terms(model, l);
                    let sum =
                        grid_sum::<Neumaier>(dims, |v| self.stored(v).map(|y| coupled(&terms, y)));
                    volume * sum.value()
                })
                .collect();
            let exchanged = self.exchanged.iter().map(|e| e.value()).collect();
            CellAmounts {
                states,
                coupled,
                exchanged,
            }
        })
    }

    /// The concentration in its compartment per voxel of each stored state of `states`, NaN
    /// where the voxel holds no cell, handed to `each` one state after the other
    /// ([`super::Cells::each_state`]).
    ///
    /// Errors: those of `each`.
    pub(crate) fn each_state(
        &self,
        states: &[usize],
        each: &mut EachState<'_>,
    ) -> Result<(), VoxelError> {
        let (model, plan, shares) = (&self.model, self.plan(), self.shares);
        let volume = plan.grid.voxel_volume_um3();
        for &j in states {
            let k = model.stored[j];
            let values = self.pool.install(|| {
                (0..plan.voxel_cell.len())
                    .into_par_iter()
                    .map(|v| match self.stored(v as u64) {
                        None => f32::NAN,
                        Some(y) => {
                            let t = f64::from(plan.fractions.tissue(v));
                            as_value(y[j] / size(model, shares, k, t, volume))
                        }
                    })
                    .collect()
            });
            each(j, values)?;
        }
        Ok(())
    }

    /// The value of each stored state per voxel, NaN where the voxel holds none
    /// ([`super::Cells::stored`]).
    pub(crate) fn stored_values(&self) -> Vec<Vec<f64>> {
        self.pool.install(|| {
            (0..self.model.stored.len())
                .map(|j| {
                    (0..self.plan().voxel_cell.len())
                        .into_par_iter()
                        .map(|v| self.stored(v as u64).map_or(f64::NAN, |y| y[j]))
                        .collect()
                })
                .collect()
        })
    }

    /// Per mapped parameter its value per voxel, NaN where the voxel holds no cell
    /// ([`super::Cells::mapped_values`]).
    pub(crate) fn mapped_values(&self) -> Vec<Vec<f64>> {
        let per_cell = self.model.mapped_count();
        let plan = self.plan();
        (0..per_cell)
            .map(|m| {
                (plan.voxel_cell.iter())
                    .map(|&c| match c {
                        NONE => f64::NAN,
                        c => self.mapped[c as usize * per_cell + m],
                    })
                    .collect()
            })
            .collect()
    }

    /// The counts of the steps so far.
    pub(crate) fn stats(&self) -> CellStats {
        self.stats
    }

    /// Sets the stored states of every cell to `values`, a value per voxel of each stored
    /// state as [`CpuCells::stored_values`] gives them (a voxel without a cell left out).
    ///
    /// Errors: [`VoxelError::Contract`] for other than a value per voxel of each stored state.
    pub(crate) fn set_stored(&mut self, values: &[Vec<f64>]) -> Result<(), VoxelError> {
        let voxels = self.plan().voxel_cell.len();
        if values.len() != self.model.stored.len() || values.iter().any(|v| v.len() != voxels) {
            return Err(super::invalid(format!(
                "the cells' stored states are {} values of each of {voxels} voxels",
                self.model.stored.len()
            )));
        }
        let width = self.model.stored.len() + 1;
        for (c, &v) in self.voxels.iter().enumerate() {
            for (j, state) in values.iter().enumerate() {
                self.cells[c * width + 1 + j] = state[v as usize];
            }
        }
        Ok(())
    }
}

/// The states of the law of the closing link `link` of `model` but the linked ones, by their
/// place among the stored states, each with its coefficient over the closing species': the
/// closing field's amount in a cell is `sum w y_j` over them ([`coupled`]).
///
/// # Panics
///
/// Where `link` closes no law.
pub(crate) fn coupled_terms(model: &CellModel, link: usize) -> Vec<(usize, f64)> {
    let law = &model.laws[model.links[link].law.expect("a closing link's law")];
    let closing = model.links[link].state;
    let w_link = (law.states.iter())
        .find(|&&(k, _)| k == closing)
        .map(|&(_, w)| w)
        .expect("the closing species in its law");
    (law.states.iter())
        .filter(|&&(k, _)| !model.is_linked(k))
        .map(|&(k, w)| (stored_index(model, k), w / w_link))
        .collect()
}

/// The coupled field's amount in a cell of the stored states `y` over the voxel's volume: the
/// sum of `w y_j` over `terms` ([`coupled_terms`]) in their order.
pub(crate) fn coupled(terms: &[(usize, f64)], y: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &(j, w) in terms {
        sum += w * y[j];
    }
    sum
}

/// The place of the state `k` of `model` among its stored states.
fn stored_index(model: &CellModel, k: usize) -> usize {
    (model.stored.iter())
        .position(|&s| s == k)
        .expect("a stored state")
}
