//! The observation on the CPU ([`View`]): the per-voxel operators over the transports' and the
//! cells' states on the host, and the region sums per fixed brick of the grid.

use rayon::prelude::*;

use super::signal::{hounsfield, rate, spgr};
use super::{Agent, Observation, Regions, invalid};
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
    /// Per field and group of the lumen map the amount and the volume of the group's pieces.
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
                "the observation runs on the CPU alone so far: its transports and cells are on \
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
        let lumen = &of.lumen;
        let groups = (fields.iter())
            .map(|&(u, plan)| {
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

    /// Whether the voxel `v` is a bead's.
    fn bead(&self, v: usize) -> bool {
        self.of.beads.get(v).is_some_and(|&b| b != 0)
    }

    /// The MRI signal (`mri`) or the CT attenuation of the voxel `v`, NaN in a bead voxel.
    fn signal(&self, v: usize, mri: bool) -> f64 {
        if self.bead(v) {
            return f64::NAN;
        }
        let of = self.of;
        let t = f64::from(of.tissue[v]);
        // The lumen is transported in the trees mode alone.
        let lumen = if of.beads.is_empty() { 1.0 - t } else { 0.0 };
        let group = if lumen > 0.0 {
            of.lumen.group_of(v as u32)
        } else {
            None
        };
        let terms = |a: &Agent, k: &[f64; 3]| -> [(f64, f64, f64); 3] {
            let (u, plan) = self.fields[a.field];
            let p = of.fields[a.field].porosity;
            let c = plan.voxel_cell[v];
            let blood = if c == NONE { 0.0 } else { u[c as usize] };
            let in_lumen = group.map_or(0.0, |g| {
                let (amount, volume) = self.groups[a.field][g as usize];
                amount / volume
            });
            // Only the agent of the cells' field has a cell species (the study's check), so the
            // cells' share is that of its field's porosity.
            let in_cells = match (a.cell, self.cells.and_then(|cells| cells.stored(v as u64))) {
                (Some(j), Some(y)) => y[j] / ((1.0 - p) * t),
                _ => 0.0,
            };
            [
                (k[0], p * t, blood),
                (k[1], lumen, in_lumen),
                (k[2], (1.0 - p) * t, in_cells),
            ]
        };
        if mri {
            let (constants, agents) = of.mri.as_ref().expect("an MRI protocol");
            let (mut r1, mut r2s) = (constants.r1_0, constants.r2s_0);
            for a in agents {
                r1 = rate(r1, &terms(a, &a.first));
                r2s = rate(r2s, &terms(a, &a.second));
            }
            spgr(constants, r1, r2s)
        } else {
            let (hu0, agents) = of.ct.as_ref().expect("a CT protocol");
            (agents.iter()).fold(*hu0, |hu, a| hounsfield(hu, &terms(a, &a.first)))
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

    /// The quantities of each region summed: per field the blood's amount and volume, the
    /// lumen's, and for the cells' field the hepatocytes' (the amount of the law's species in
    /// them over the voxel volume, and their share of the voxel); then the
    /// MRI's sum and count of finite signals, and the CT's.
    fn quantities(&self) -> usize {
        let per_field: usize = (self.of.fields.iter())
            .map(|f| if f.cells { 6 } else { 4 })
            .sum();
        per_field + 2 * usize::from(self.of.mri.is_some()) + 2 * usize::from(self.of.ct.is_some())
    }

    /// The quantities of the voxel `v` ([`View::quantities`]), `None` for one it adds nothing to.
    fn voxel(&self, v: u64, x: &mut [Option<f64>]) {
        let of = self.of;
        let vi = v as usize;
        let volume = of.grid.voxel_volume_um3();
        let pieces = of.lumen.piece_group(v as u32);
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
            let group = pieces.map(|g| self.groups[f][g as usize]);
            x[q + 2] = group.map(|(amount, _)| amount);
            x[q + 3] = group.map(|(_, volume)| volume);
            q += 4;
            if field.cells {
                let of_cells = of.cells.as_ref().expect("the cells of the field");
                let t = f64::from(of.tissue[vi]);
                x[q] = cell.map(|y| coupled(&of_cells.in_cells, y));
                x[q + 1] = cell.map(|_| (1.0 - of_cells.porosity) * t * volume);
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

    /// The curves now ([`super::Snapshot::curves`]).
    pub(super) fn curves(&self) -> Vec<f64> {
        let of = self.of;
        let q = self.quantities();
        let mut sums = region_sums(of.grid.dims, &of.regions, q, |v, x| self.voxel(v, x));
        // The pieces outside the box count in `all` alone, ascending.
        let mut at = 0;
        for (f, field) in of.fields.iter().enumerate() {
            let (u, plan) = self.fields[f];
            let (mut amount, mut volume) = (Neumaier::default(), Neumaier::default());
            for &n in of.lumen.outside() {
                let s = of.lumen.storage()[n as usize];
                amount.add(s * u[plan.tissue_cells + n as usize]);
                volume.add(s);
            }
            sums[at + 2].merge(amount);
            sums[at + 3].merge(volume);
            at += if field.cells { 6 } else { 4 };
        }
        let volume = of.grid.voxel_volume_um3();
        let mean = |amount: f64, volume: f64| {
            if volume > 0.0 {
                amount / volume
            } else {
                f64::NAN
            }
        };
        let mut curves = Vec::new();
        for r in 0..of.regions.len() {
            let sums: Vec<f64> = sums[r * q..(r + 1) * q].iter().map(|s| s.value()).collect();
            let mut at = 0;
            for field in &of.fields {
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
            for _ in (of.mri.iter().map(|_| ())).chain(of.ct.iter().map(|_| ())) {
                curves.push(mean(sums[at], sums[at + 1]));
                at += 2;
            }
        }
        curves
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
