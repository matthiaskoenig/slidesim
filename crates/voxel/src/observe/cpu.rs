//! The observation on the CPU ([`View`]): the per-voxel operators over the transports' and the
//! cells' states on the host, and the region sums per fixed brick of the grid.

use rayon::prelude::*;

use contracts::Phase;

use super::signal::{hounsfield, rate, spgr};
use super::{Agent, Observation, RegionSums, Regions, invalid, phase_index};
use crate::cells::{Cells, CpuCells, coupled};
use crate::reduce::{Accumulator, BRICK, LANES, Neumaier, bricks, tree_combine};
use crate::transport::plan::NONE;
use crate::transport::{Transport, TransportPlan, as_value};

/// The observation of the states of a run on the CPU now.
pub(super) struct View<'a> {
    /// The observation.
    of: &'a Observation,
    /// Per field the concentration of each cell of its transport and its plan.
    fields: Vec<(&'a [f64], &'a TransportPlan)>,
    /// The cells, where the study has them.
    cells: Option<&'a CpuCells>,
    /// Per field and group of its phase's lumen map the amount and the volume of the group's
    /// pieces.
    groups: Vec<Vec<(f64, f64)>>,
}

impl<'a> View<'a> {
    /// The view of `of` over the transports `transports`, one per field of the study in their
    /// order, and the cells `cells`.
    ///
    /// Errors: [`crate::VoxelError::Contract`] for transports other than one per field, cells
    /// missing where the study has them, and a transport or cells on a CUDA device.
    pub(super) fn new(
        of: &'a Observation,
        transports: &[&'a Transport],
        cells: Option<&'a Cells>,
    ) -> Result<View<'a>, crate::VoxelError> {
        let ids: Vec<&str> = transports.iter().map(|t| t.field()).collect();
        let expected: Vec<&str> = of.fields.iter().map(|f| f.id.as_str()).collect();
        if ids != expected {
            return Err(invalid(format!(
                "the observation takes a transport per field of the study, {expected:?}, got \
                 {ids:?}"
            )));
        }
        let on_device = || {
            invalid(
                "the observation on the CPU takes transports and cells on the CPU, these are on \
                 a CUDA device"
                    .into(),
            )
        };
        let fields = (transports.iter())
            .map(|t| t.on_cpu().ok_or_else(on_device))
            .collect::<Result<Vec<_>, _>>()?;
        let cells = match (&of.cells, cells) {
            (None, _) => None,
            (Some(_), None) => return Err(invalid("the observation needs the cells".into())),
            (Some(_), Some(cells)) => Some(cells.on_cpu().ok_or_else(on_device)?),
        };
        let groups = (fields.iter().zip(&of.fields))
            .map(|(&(u, plan), field)| {
                let lumen = of.lumen(field.phase);
                let nodes = &u[plan.tissue_cells..];
                (0..lumen.groups() as u32)
                    .into_par_iter()
                    .map(|g| {
                        let (mut amount, mut volume) = (0.0, 0.0);
                        for &n in lumen.group(g) {
                            let s = lumen.storage()[n as usize];
                            amount += s * nodes[n as usize];
                            volume += s;
                        }
                        (amount, volume)
                    })
                    .collect()
            })
            .collect();
        Ok(View {
            of,
            fields,
            cells,
            groups,
        })
    }

    /// Whether the voxel `v` is held.
    fn held_voxel(&self, v: usize) -> bool {
        self.of.held.get(v).is_some_and(|&b| b != 0)
    }

    /// The MRI signal (`mri`) or the CT attenuation of the voxel `v`, NaN in a held voxel.
    fn signal(&self, v: usize, mri: bool) -> f64 {
        if self.held_voxel(v) {
            return f64::NAN;
        }
        let of = self.of;
        let t = f64::from(of.fractions.tissue(v));
        // The lumen of each phase, its share and its group: transported in the trees mode alone.
        let trees = of.held.is_empty();
        let lumen = |phase: Phase| {
            (of.lumen(phase).lumen_of(v as u64))
                .filter(|_| trees)
                .unwrap_or((0.0, None))
        };
        let lumen = [lumen(Phase::Blood), lumen(Phase::Bile)];
        // The terms of the agent `a` with the coefficients `k` in the compartments of its field's
        // phase, in their order, and their count: of the blood its blood, its lumen and its
        // cells, of the bile its bile and its lumen.
        let terms = |a: &Agent, k: &[f64; 3]| -> ([(f64, f64, f64); 3], usize) {
            let field = &of.fields[a.field];
            let (u, plan) = self.fields[a.field];
            let p = field.porosity;
            let c = plan.voxel_cell[v];
            let own = if c == NONE { 0.0 } else { u[c as usize] };
            let (share, group) = lumen[phase_index(field.phase)];
            let in_lumen = group.map_or(0.0, |g| {
                let (amount, volume) = self.groups[a.field][g as usize];
                amount / volume
            });
            let mut terms = [(k[0], p * t, own), (k[1], share, in_lumen), (0.0, 0.0, 0.0)];
            if field.phase == Phase::Bile {
                return (terms, 2);
            }
            // Only an agent of a field of the blood the cells link has a cell species (the
            // study's check): the hepatocytes' share is that of its field's porosity and the
            // bile's.
            let cells = (1.0 - p - of.bile_share) * t;
            let in_cells = match (a.cell, self.cells.and_then(|cells| cells.stored(v as u64))) {
                (Some(j), Some(y)) => y[j] / cells,
                _ => 0.0,
            };
            terms[2] = (k[2], cells, in_cells);
            (terms, 3)
        };
        if mri {
            let (constants, agents) = of.mri.as_ref().expect("an MRI protocol");
            let (mut r1, mut r2s) = (constants.r1_0, constants.r2s_0);
            for a in agents {
                let (first, n) = terms(a, &a.first);
                r1 = rate(r1, &first[..n]);
                let (second, n) = terms(a, &a.second);
                r2s = rate(r2s, &second[..n]);
            }
            spgr(constants, r1, r2s)
        } else {
            let (hu0, agents) = of.ct.as_ref().expect("a CT protocol");
            (agents.iter()).fold(*hu0, |hu, a| {
                let (first, n) = terms(a, &a.first);
                hounsfield(hu, &first[..n])
            })
        }
    }

    /// The MRI signal (`mri`) or the CT attenuation of every voxel.
    pub(super) fn signal_values(&self, mri: bool) -> Vec<f64> {
        (0..self.of.grid.len())
            .into_par_iter()
            .map(|v| self.signal(v, mri))
            .collect()
    }

    /// [`View::signal_values`] as `float`, a NaN `f32::NAN`.
    pub(super) fn signal_floats(&self, mri: bool) -> Vec<f32> {
        (0..self.of.grid.len())
            .into_par_iter()
            .map(|v| as_value(self.signal(v, mri)))
            .collect()
    }

    /// The quantities of the voxel `v` ([`Observation::quantities`]), `None` for one it adds
    /// nothing to.
    fn voxel(&self, v: u64, x: &mut [Option<f64>]) {
        let of = self.of;
        let vi = v as usize;
        let volume = of.grid.voxel_volume_um3();
        let pieces = [Phase::Blood, Phase::Bile].map(|phase| of.lumen(phase).piece_group(v));
        let cell = self.cells.and_then(|cells| cells.stored(v));
        let mut q = 0;
        for (f, field) in of.fields.iter().enumerate() {
            let (u, plan) = self.fields[f];
            let c = plan.voxel_cell[vi];
            let (amount, held) = if c == NONE {
                (None, None)
            } else {
                let s = plan.storage[c as usize];
                (Some(s * u[c as usize]), Some(s))
            };
            x[q] = amount;
            x[q + 1] = held;
            let group = pieces[phase_index(field.phase)].map(|g| self.groups[f][g as usize]);
            x[q + 2] = group.map(|(amount, _)| amount);
            x[q + 3] = group.map(|(_, volume)| volume);
            q += 4;
            if let Some(in_cells) = &field.cells {
                let of_cells = of.cells.as_ref().expect("the cells of the field");
                let t = f64::from(of.fractions.tissue(vi));
                x[q] = cell.map(|y| coupled(in_cells, y));
                let share = 1.0 - of_cells.porosity - of.bile_share;
                x[q + 1] = cell.map(|_| share * t * volume);
                q += 2;
            }
        }
        for (present, mri) in [(of.mri.is_some(), true), (of.ct.is_some(), false)] {
            if present {
                let s = self.signal(vi, mri);
                let finite = s.is_finite();
                x[q] = finite.then_some(s);
                x[q + 1] = finite.then_some(1.0);
                q += 2;
            }
        }
    }

    /// The sums now ([`super::Snapshot::sums`]).
    pub(super) fn sums(&self) -> RegionSums {
        let of = self.of;
        let q = of.quantities();
        let sums = region_sums(of.grid.dims, &of.regions, q, |v, x| self.voxel(v, x));
        // The pieces outside the box, ascending.
        let outside: Vec<[Neumaier; 2]> = (self.fields.iter().zip(&of.fields))
            .map(|(&(u, plan), field)| {
                let lumen = of.lumen(field.phase);
                let (mut amount, mut volume) = (Neumaier::default(), Neumaier::default());
                for &n in lumen.outside() {
                    let s = lumen.storage()[n as usize];
                    amount.add(s * u[plan.tissue_cells + n as usize]);
                    volume.add(s);
                }
                [amount, volume]
            })
            .collect();
        RegionSums {
            regions: sums,
            outside,
        }
    }
}

/// The sums of `q` quantities over the voxels of each region of `regions` of a grid of `dims`
/// voxels, `value(v, x)` setting the quantities `x` of the voxel `v` (`None` adding nothing):
/// region `r`'s quantity `k` at `r q + k`. Each is the bits of [`crate::reduce::grid_sum`] of the
/// quantity over the voxels of the region (none elsewhere): per brick the voxels dealt to the
/// lanes and the lanes merged in order, the bricks combined by [`tree_combine`]; each voxel's
/// quantities computed once for every region. On the threads of the rayon pool it is called in.
pub(crate) fn region_sums(
    dims: [usize; 3],
    regions: &Regions,
    q: usize,
    value: impl Fn(u64, &mut [Option<f64>]) + Sync,
) -> Vec<Neumaier> {
    let [bx, by, bz] = bricks(dims);
    let n = regions.len() * q;
    let partials: Vec<Vec<Neumaier>> = (0..(bx * by * bz))
        .into_par_iter()
        .map(|brick| {
            let at = [brick % bx, (brick / bx) % by, brick / (bx * by)].map(|c| c * BRICK);
            let end: [usize; 3] = std::array::from_fn(|a| (at[a] + BRICK).min(dims[a]));
            let mut total = vec![Neumaier::default(); n];
            let meets: Vec<usize> = (0..regions.len())
                .filter(|&r| regions.meets(r, at, end))
                .collect();
            if meets.is_empty() {
                return total;
            }
            let mut lane = vec![Neumaier::default(); n];
            let mut x = vec![None; q];
            for l in 0..LANES {
                for &r in &meets {
                    lane[r * q..(r + 1) * q].fill(Neumaier::default());
                }
                for p in (l..BRICK * BRICK * BRICK).step_by(LANES) {
                    let ijk = [
                        at[0] + p % BRICK,
                        at[1] + p / BRICK % BRICK,
                        at[2] + p / (BRICK * BRICK),
                    ];
                    if (0..3).any(|a| ijk[a] >= dims[a]) {
                        continue;
                    }
                    let v = ijk[0] as u64
                        + dims[0] as u64 * (ijk[1] as u64 + dims[1] as u64 * ijk[2] as u64);
                    x.fill(None);
                    value(v, &mut x);
                    for &r in &meets {
                        if regions.contains(r, ijk) {
                            for (sum, x) in lane[r * q..(r + 1) * q].iter_mut().zip(&x) {
                                if let Some(x) = *x {
                                    sum.add(x);
                                }
                            }
                        }
                    }
                }
                for &r in &meets {
                    for k in r * q..(r + 1) * q {
                        total[k].merge(lane[k]);
                    }
                }
            }
            total
        })
        .collect();
    (0..n)
        .into_par_iter()
        .map(|k| {
            let column: Vec<Neumaier> = partials.iter().map(|p| p[k]).collect();
            tree_combine(&column)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use contracts::VoxelRegion;

    use super::*;
    use crate::Grid;
    use crate::reduce::grid_sum;

    #[test]
    fn region_sums_are_the_bits_of_the_grid_sums_of_each_region() {
        // A grid of 40 x 20 x 18 voxels (bricks cut short), two regions besides `all`, two
        // quantities of which the second is missing in some voxels.
        let grid = Grid::new([[0.0; 3], [40.0, 20.0, 18.0]], 1.0).unwrap();
        let box_of = |id: &str, min_um: [f64; 3], max_um: [f64; 3]| VoxelRegion {
            id: id.into(),
            min_um,
            max_um,
        };
        let regions = Regions::new(
            &grid,
            &[
                box_of("a", [3.0, 0.0, 5.0], [33.0, 20.0, 17.0]),
                box_of("b", [17.0, 16.5, 0.0], [18.0, 20.0, 1.0]),
            ],
        );
        let x = |v: u64| ((v * 2654435761) % 1000) as f64 * 1e-3 + 1e10 * (v % 7) as f64;
        let value = |v: u64, out: &mut [Option<f64>]| {
            out[0] = Some(x(v));
            out[1] = (!v.is_multiple_of(3)).then(|| -x(v + 1));
        };
        let sums = region_sums(grid.dims, &regions, 2, value);
        for r in 0..3 {
            for k in 0..2 {
                let expected = grid_sum::<Neumaier>(grid.dims, |v| {
                    if !regions.contains(r, grid.ijk(v as usize)) {
                        return None;
                    }
                    let mut out = [None; 2];
                    value(v, &mut out);
                    out[k]
                });
                assert_eq!(sums[r * 2 + k], expected, "region {r}, quantity {k}");
            }
        }
    }
}
