//! The cells on the CPU: the cell of each tissue cell of a transport, stepped in blocks of
//! cells on a rayon pool, each cell by [`couple`] in double precision, the reference.

use std::sync::Arc;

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

/// The cells of a transport on the CPU ([`super::Cells::Cpu`]), in double precision.
#[derive(Debug)]
pub struct CpuCells {
    /// The cell model.
    model: Arc<CellModel>,
    /// Its integrator, in double.
    integrator: HostIntegrator<f64>,
    /// The plan of the transport the cells exchange with.
    plan: Arc<TransportPlan>,
    /// The plan of the transport of the bile's field, where the cells have a bile link: its
    /// tissue cells are the blood's, in the same order.
    bile: Option<Arc<TransportPlan>>,
    /// The shares of the tissue's phases, the blood's the plan's porosity.
    shares: PhaseShares,
    /// The pool the blocks run on.
    pool: ThreadPool,
    /// The voxel of each cell, its position in the whole grid ([`crate::Grid::index`]).
    voxels: Vec<u64>,
    /// Per cell its step and then its stored states, a cell after the other.
    cells: Vec<f64>,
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
    /// The cells of the tissue cells of the plan `plan` with the cell model `model` and the
    /// tissue's phases `shares` (the blood's the plan's porosity), linked to the bile's field of
    /// the plan `bile` where the model has a bile link, on a pool of `threads` threads, each
    /// cell's stored states from [`CellModel::initial`] in its voxel, its step 0.
    ///
    /// Errors: [`VoxelError::Contract`] for a bile plan whose tissue cells are not the blood's;
    /// [`VoxelError::Cells`] where the host build of the model fails; [`VoxelError::Solver`]
    /// where the pool cannot be built.
    pub(crate) fn new(
        model: Arc<CellModel>,
        plan: Arc<TransportPlan>,
        bile: Option<Arc<TransportPlan>>,
        shares: PhaseShares,
        threads: usize,
    ) -> Result<CpuCells, VoxelError> {
        if let Some(bile) = &bile
            && !(bile.fractions.shares_samples_with(&plan.fractions)
                && bile.dims == plan.dims
                && bile.tissue_cells == plan.tissue_cells)
        {
            return Err(super::invalid(
                "the cells link the blood and the bile of one tissue: the two fields' plans \
                 have other tissue cells"
                    .into(),
            ));
        }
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
        Ok(CpuCells {
            model,
            integrator,
            plan,
            bile,
            shares,
            pool,
            voxels,
            cells,
            stats: CellStats::default(),
        })
    }

    /// The plan of the transport the cells exchange with.
    pub(crate) fn plan(&self) -> &Arc<TransportPlan> {
        &self.plan
    }

    /// The plan of the transport of the bile's field, where the cells have a bile link.
    pub(crate) fn bile_plan(&self) -> Option<&Arc<TransportPlan>> {
        self.bile.as_ref()
    }

    /// The step of every cell from `t0` s to `t1` s with the blood `u` and, with a bile link,
    /// the bile `bile` of the tissue cells ([`couple`]), the cells in blocks on the pool, each
    /// block with its working arrays.
    ///
    /// Errors: [`VoxelError::CellStep`] naming the lowest failing voxel;
    /// [`VoxelError::Solver`] for a status the integrator does not define. After an error the
    /// cells and the blood are partly stepped (the blocks before and beside the failing one have
    /// stepped, a failing block up to its failing cell), so the run cannot continue from them.
    ///
    /// # Panics
    ///
    /// Where `bile` is given without a bile link or not given with one.
    pub(crate) fn step(
        &mut self,
        u: &mut [f64],
        bile: Option<&mut [f64]>,
        t0: f64,
        t1: f64,
    ) -> Result<(), VoxelError> {
        assert_eq!(
            bile.is_some(),
            self.bile.is_some(),
            "the bile of a bile link"
        );
        // Without a bile link an empty bile, whose blocks are empty.
        let mut none: [f64; 0] = [];
        let bile_u: &mut [f64] = bile.unwrap_or(&mut none);
        let linked = self.bile.is_some();
        let width = self.model.stored.len() + 1;
        let (model, integrator, plan, voxels, shares) = (
            &self.model,
            &self.integrator,
            &self.plan,
            &self.voxels,
            self.shares,
        );
        let bile_plan = self.bile.as_deref();
        let volume = plan.grid.voxel_volume_um3();
        let cells = &mut self.cells;
        let blocks: Vec<Block> = self.pool.install(|| {
            let bile_blocks: Vec<&mut [f64]> = match linked {
                true => bile_u.chunks_mut(BLOCK).collect(),
                false => (0..voxels.len().div_ceil(BLOCK))
                    .map(|_| Default::default())
                    .collect(),
            };
            (cells.par_chunks_mut(BLOCK * width))
                .zip(u.par_chunks_mut(BLOCK))
                .zip(bile_blocks)
                .enumerate()
                .map(|(b, ((cells, u), bile_u))| {
                    let mut block = Block::default();
                    let mut scratch = CellScratch::new(model);
                    for (i, (cell, u)) in cells.chunks_mut(width).zip(u).enumerate() {
                        let c = b * BLOCK + i;
                        let voxel = Voxel {
                            tissue: plan.fractions.tissue(voxels[c] as usize),
                            shares,
                            volume,
                            storage: plan.storage[c],
                            bile_storage: bile_plan.map_or(0.0, |p| p.storage[c]),
                        };
                        let (h, stored) = cell.split_first_mut().expect("a cell's step");
                        // The fields in double: no rounding for the registers to keep.
                        let (mut register, mut bile_register) = (0.0, 0.0);
                        let bile = (bile_u.get_mut(i)).map(|u| LinkState {
                            u,
                            register: &mut bile_register,
                        });
                        let state = CellState {
                            u,
                            register: &mut register,
                            bile,
                            stored,
                            h,
                        };
                        let coupled = couple(model, integrator, t0, t1, voxel, state, &mut scratch);
                        block.accepted += coupled.accepted;
                        block.rejected += coupled.rejected;
                        if coupled.status != 0 {
                            block.failure = Some((c, coupled.status));
                            break;
                        }
                        block.projection = block.projection.max(coupled.projection);
                    }
                    block
                })
                .collect()
        });
        if let Some((c, status)) = blocks.iter().filter_map(|b| b.failure).min() {
            let voxel = plan.grid.ijk(voxels[c] as usize);
            return Err(failure(model, voxel, t0, t1, status));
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
        let c = self.plan.voxel_cell[v as usize];
        let width = self.model.stored.len() + 1;
        (c != NONE).then(|| &self.cells[c as usize * width + 1..(c as usize + 1) * width])
    }

    /// The amounts of the cells ([`CellAmounts`]), each a fixed-brick sum over the voxels.
    pub(crate) fn amounts(&self) -> CellAmounts {
        let model = &self.model;
        let (dims, volume) = (self.plan.dims, self.plan.grid.voxel_volume_um3());
        let terms = coupled_terms(model);
        self.pool.install(|| {
            let states = (model.stored.iter().enumerate())
                .filter(|&(_, &k)| model.species[k])
                .map(|(j, _)| {
                    volume * grid_sum::<Neumaier>(dims, |v| self.stored(v).map(|y| y[j])).value()
                })
                .collect();
            let coupled =
                grid_sum::<Neumaier>(dims, |v| self.stored(v).map(|y| coupled(&terms, y)));
            CellAmounts {
                states,
                coupled: volume * coupled.value(),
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
        let (model, plan, shares) = (&self.model, &self.plan, self.shares);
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
                    (0..self.plan.voxel_cell.len())
                        .into_par_iter()
                        .map(|v| self.stored(v as u64).map_or(f64::NAN, |y| y[j]))
                        .collect()
                })
                .collect()
        })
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
        let voxels = self.plan.voxel_cell.len();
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

/// The states of the conservation law of the linked species of `model` but the linked ones, by
/// their place among the stored states, each with its coefficient over the blood species'.
pub(crate) fn coupled_terms(model: &CellModel) -> Vec<(usize, f64)> {
    let w_link = model.law_weight(model.blood_link().state);
    (model.law.iter())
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
