//! The flows across the domain's boundary and their balance: the beads' flows from the free
//! voxels beside their faces alone, the roots' flows from the nodes, and the imbalance
//! `|inflow - outflow| / inflow` in compensated sums.
//!
//! The solve checks the imbalance where its residual has converged, every iteration until it
//! holds too: the check reads the pressures of the voxels on a bead face only ([`BeadFaces`]),
//! which the GPU gathers on the device, so a check costs those voxels and not the grid.
//!
//! Every sum is a Neumaier sum ([`Neumaier`]) in a fixed order, the faces in blocks of
//! [`BLOCK`] whose sums are added in their order: the result does not depend on the threads, and
//! its rounding error stays near `eps` times the sum of the flows' magnitudes over the inflow
//! however many faces the beads have, where a plain sum's grows with their number.

use rayon::prelude::*;

use super::BLOCK;
use crate::graph::INDEX_LIMIT;
use crate::{PerfusionProblem, VoxelError};

/// A compensated (Neumaier) sum: the running sum and the rounding errors of its additions,
/// carried apart and added at the end.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Neumaier {
    /// The running sum.
    sum: f64,
    /// The rounding errors of the additions to `sum`.
    compensation: f64,
}

impl Neumaier {
    /// `value` added.
    pub(crate) fn add(&mut self, value: f64) {
        let t = self.sum + value;
        self.compensation += if self.sum.abs() >= value.abs() {
            (self.sum - t) + value
        } else {
            (value - t) + self.sum
        };
        self.sum = t;
    }

    /// The sum `other` added: its running sum, then its compensation.
    pub(crate) fn merge(&mut self, other: Neumaier) {
        self.add(other.sum);
        self.add(other.compensation);
    }

    /// The sum of the running sum `sum` and the rounding errors `compensation` of its additions,
    /// as a device keeps them.
    pub(crate) fn from_parts(sum: f64, compensation: f64) -> Neumaier {
        Neumaier { sum, compensation }
    }

    /// The compensated sum.
    pub(crate) fn value(self) -> f64 {
        self.sum + self.compensation
    }
}

/// The pressure on one side of a bead face.
#[derive(Debug, Clone, Copy)]
enum Side {
    /// A bead voxel's: its bead's pressure.
    Held(f64),
    /// A free voxel's: its position in [`BeadFaces::voxels`].
    Free(u32),
}

/// A face between a bead voxel and a voxel of another tag (a free voxel or another bead's).
#[derive(Debug, Clone, Copy)]
struct Face {
    /// The conductance.
    g: f64,
    /// The tags of the voxel below (`-d`) and the one above (`+d`), 0 for a free voxel.
    tags: [u8; 2],
    /// The pressures of the voxel below and the one above.
    sides: [Side; 2],
}

/// The faces of a problem's beads to the voxels of other tags: the flows out of the beads from
/// the pressures of the free voxels beside them alone.
///
/// A face of conductance `g > 0` beside a bead voxel has a free voxel (whose diagonal holds `g`)
/// or another bead's voxel on its other side, never a voxel without a pressure.
#[derive(Debug, Clone, Default)]
pub(crate) struct BeadFaces {
    /// The free voxels on a bead face by their linear index, each once, ascending: the
    /// pressures the flows read, in this order.
    pub(crate) voxels: Vec<u32>,
    /// The faces in the order of the voxel below them and then of the axis.
    faces: Vec<Face>,
    /// Whether the problem has beads (its voxels' tags), even without a face.
    beads: bool,
}

impl BeadFaces {
    /// The bead faces of `problem`, one layer of voxels at a time on the threads of the rayon
    /// pool; empty without beads.
    ///
    /// Errors: [`VoxelError::Capacity`] for a grid with beads of more voxels than a 32-bit index
    /// holds (the free voxels are indexed as a well's), before any work.
    pub(crate) fn new(problem: &PerfusionProblem) -> Result<BeadFaces, VoxelError> {
        let tags = &problem.bead_tag;
        if tags.is_empty() {
            return Ok(BeadFaces::default());
        }
        let grid = &problem.grid;
        if grid.len() as u64 > INDEX_LIMIT {
            return Err(VoxelError::Capacity {
                what: "voxels of a grid with beads",
                count: grid.len() as u64,
                limit: INDEX_LIMIT,
                within: "a 32-bit index holds",
            });
        }
        let [nx, ny, nz] = grid.dims;
        let layer = nx * ny;
        let stride = [1, nx, layer];
        // Below INDEX_LIMIT, checked above.
        let index = |i: usize| i as u32;
        let side = |i: usize| match tags[i] {
            0 => Side::Free(index(i)),
            tag => Side::Held(problem.bead_pa[tag as usize]),
        };
        let layers: Vec<Vec<Face>> = (0..nz)
            .into_par_iter()
            .map(|k| {
                let mut faces = Vec::new();
                for j in 0..ny {
                    for i in 0..nx {
                        let at = i + nx * j + layer * k;
                        let ijk = [i, j, k];
                        for d in 0..3 {
                            let g = problem.face_g[d][at];
                            if ijk[d] + 1 == grid.dims[d] || g == 0.0 {
                                continue;
                            }
                            let next = at + stride[d];
                            let (a, b) = (tags[at], tags[next]);
                            if a != b {
                                faces.push(Face {
                                    g,
                                    tags: [a, b],
                                    sides: [side(at), side(next)],
                                });
                            }
                        }
                    }
                }
                faces
            })
            .collect();
        let mut faces: Vec<Face> = layers.into_iter().flatten().collect();
        let mut voxels: Vec<u32> = (faces.iter())
            .flat_map(|face| face.sides)
            .filter_map(|side| match side {
                Side::Free(v) => Some(v),
                Side::Held(_) => None,
            })
            .collect();
        voxels.sort_unstable();
        voxels.dedup();
        for side in faces.iter_mut().flat_map(|face| &mut face.sides) {
            if let Side::Free(v) = side {
                *v = voxels.binary_search(v).expect("a voxel of a bead face") as u32;
            }
        }
        Ok(BeadFaces {
            voxels,
            faces,
            beads: true,
        })
    }

    /// The pressures of [`BeadFaces::voxels`] from the free voxels' `x_t`, a value per voxel of
    /// the grid.
    pub(crate) fn gather(&self, x_t: &[f64]) -> Vec<f64> {
        self.voxels.iter().map(|&v| x_t[v as usize]).collect()
    }

    /// The flow out of the beads of each tag 1, 2 and 3 into the voxels around them
    /// ([`super::PerfusionSolution::bead_flow`]) with `pressures` those of
    /// [`BeadFaces::voxels`]; empty without beads. Each tag's flow a Neumaier sum over the faces
    /// in their order, on the threads of the rayon pool in blocks of [`BLOCK`] faces.
    pub(crate) fn flows(&self, pressures: &[f64]) -> Vec<f64> {
        assert_eq!(
            pressures.len(),
            self.voxels.len(),
            "a pressure per voxel of a bead face"
        );
        if !self.beads {
            return Vec::new();
        }
        let pressure = |side: Side| match side {
            Side::Held(p) => p,
            Side::Free(m) => pressures[m as usize],
        };
        let blocks: Vec<[Neumaier; 3]> = (self.faces.par_chunks(BLOCK))
            .map(|faces| {
                let mut sums = [Neumaier::default(); 3];
                for face in faces {
                    let flux = face.g * (pressure(face.sides[0]) - pressure(face.sides[1]));
                    let [a, b] = face.tags;
                    if a != 0 {
                        sums[a as usize - 1].add(flux);
                    }
                    if b != 0 {
                        sums[b as usize - 1].add(-flux);
                    }
                }
                sums
            })
            .collect();
        let mut total = [Neumaier::default(); 3];
        for sums in blocks {
            for (total, sum) in total.iter_mut().zip(sums) {
                total.merge(sum);
            }
        }
        total.iter().map(|sum| sum.value()).collect()
    }
}

/// The flow from each root's Dirichlet point into its node with the nodes at `x_n`.
pub(crate) fn root_flows(problem: &PerfusionProblem, x_n: &[f64]) -> Vec<f64> {
    (problem.graph.roots.iter().zip(&problem.root_pa))
        .map(|(root, pa)| root.conductance * (pa - x_n[root.node as usize]))
        .collect()
}

/// The balance of the flows across the domain's boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Balance {
    /// `|inflow - outflow| / inflow`, 0 where nothing flows.
    pub(crate) imbalance: f64,
    /// The flow into the domain, the sum of the positive flows.
    pub(crate) inflow: f64,
}

/// The balance of `flows` into the domain (those out of it negative): `|inflow - outflow| /
/// inflow`, 0 where nothing flows, with the net flow and the inflow as Neumaier sums in the
/// order of `flows`.
pub(crate) fn balance_of(flows: impl Iterator<Item = f64>) -> Balance {
    let (mut net, mut inflow, mut outflow) = (Neumaier::default(), Neumaier::default(), 0.0);
    for q in flows {
        net.add(q);
        if q > 0.0 {
            inflow.add(q);
        } else {
            outflow -= q;
        }
    }
    let inflow = inflow.value();
    let imbalance = if inflow == 0.0 && outflow == 0.0 {
        0.0
    } else {
        net.value().abs() / inflow
    };
    Balance { imbalance, inflow }
}

/// The balance of the roots' flows with the nodes at `x_n` and the beads' with `pressures`,
/// those of the bead faces' voxels ([`BeadFaces::voxels`]).
pub(crate) fn balance(
    problem: &PerfusionProblem,
    faces: &BeadFaces,
    x_n: &[f64],
    pressures: &[f64],
) -> Balance {
    let roots = root_flows(problem, x_n);
    let beads = faces.flows(pressures);
    balance_of(roots.into_iter().chain(beads))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fractions, Grid, VesselGraph};

    /// A box of 24 x 20 x 18 voxels of tags 0 to 3 drawn at random (half of them free), so that
    /// every axis has faces between a bead and a free voxel and between two beads, with face
    /// conductances drawn from [0.5, 1.5) and every tenth 0; and pressures of the free voxels.
    fn random_box() -> (PerfusionProblem, Vec<f64>) {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let grid = Grid::new([[0.0; 3], [240.0, 200.0, 180.0]], 10.0).unwrap();
        let n = grid.len();
        let bead_tag: Vec<u8> = (0..n)
            .map(|_| match next() {
                u if u < 0.5 => 0,
                u => (1.0 + (u - 0.5) * 6.0) as u8,
            })
            .collect();
        let face_g = std::array::from_fn(|_| {
            (0..n)
                .map(|_| {
                    let u = next();
                    if u < 0.1 { 0.0 } else { 0.5 + u }
                })
                .collect()
        });
        let x_t = (0..n).map(|_| 1000.0 * next()).collect();
        let problem = PerfusionProblem {
            grid,
            face_g,
            bead_pa: [f64::NAN, 2000.0, 1500.0, 100.0],
            bead_tag,
            wells: std::sync::Arc::new(crate::Wells::default()),
            graph: VesselGraph {
                nodes: Vec::new(),
                edges: Vec::new(),
                roots: Vec::new(),
                terminals: Vec::new(),
            },
            root_pa: Vec::new(),
            fractions: Fractions::new(&grid, &[], false),
        };
        (problem, x_t)
    }

    #[test]
    fn bead_faces_find_the_flows_of_a_scan_of_all_faces() {
        let (problem, x_t) = random_box();
        let grid = &problem.grid;
        let tags = &problem.bead_tag;
        let pressure = |i: usize| match tags[i] {
            0 => x_t[i],
            tag => problem.bead_pa[tag as usize],
        };
        // Every face of the grid: the flows out of each tag, the free voxels beside a bead and
        // the faces of each kind on each axis.
        let mut flows = [0.0; 3];
        let mut magnitude = 0.0;
        let mut voxels = Vec::new();
        let mut kinds = [[0; 2]; 3];
        for at in 0..grid.len() {
            let ijk = grid.ijk(at);
            for d in 0..3 {
                let g = problem.face_g[d][at];
                if ijk[d] + 1 == grid.dims[d] || g == 0.0 {
                    continue;
                }
                let mut above = ijk;
                above[d] += 1;
                let next = grid.index(above);
                let (a, b) = (tags[at], tags[next]);
                if a == b {
                    continue;
                }
                let q = g * (pressure(at) - pressure(next));
                magnitude += q.abs();
                if a != 0 {
                    flows[a as usize - 1] += q;
                }
                if b != 0 {
                    flows[b as usize - 1] -= q;
                }
                for (side, tag) in [(at, a), (next, b)] {
                    if tag == 0 {
                        voxels.push(side as u32);
                    }
                }
                kinds[d][usize::from(a != 0 && b != 0)] += 1;
            }
        }
        voxels.sort_unstable();
        voxels.dedup();
        for (d, kind) in kinds.iter().enumerate() {
            assert!(kind.iter().all(|&count| count > 0), "axis {d}: {kind:?}");
        }
        // On one thread, as a test without its entry in .config/nextest.toml.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let faces = pool.install(|| BeadFaces::new(&problem)).unwrap();
        assert!(faces.faces.len() > 2 * BLOCK, "{} faces", faces.faces.len());
        assert_eq!(faces.voxels, voxels);
        let found = pool.install(|| faces.flows(&faces.gather(&x_t)));
        assert_eq!(found.len(), 3);
        for (tag, (found, scanned)) in found.iter().zip(flows).enumerate() {
            assert!(
                (found - scanned).abs() <= 1e-12 * magnitude,
                "tag {}: {found:e} against {scanned:e}",
                tag + 1
            );
        }
    }

    /// An inflow of 1 and a million of 1e-16, below half a unit in the last place of 1: their
    /// sum is 1 + 1e-10, and an outflow of 1.
    fn flows() -> impl Iterator<Item = f64> {
        std::iter::once(1.0)
            .chain(std::iter::repeat_n(1e-16, 1_000_000))
            .chain(std::iter::once(-1.0))
    }

    #[test]
    fn a_neumaier_sum_keeps_what_a_plain_sum_loses() {
        let plain: f64 = flows().take(1_000_001).sum();
        assert_eq!(plain, 1.0, "the plain sum drops every 1e-16");
        let mut sum = Neumaier::default();
        flows().take(1_000_001).for_each(|q| sum.add(q));
        let exact = 1.0 + 1e-10;
        assert!(
            (sum.value() - exact).abs() <= f64::EPSILON * exact,
            "{}",
            sum.value()
        );
    }

    #[test]
    fn the_imbalance_keeps_what_a_plain_sum_loses() {
        // The true imbalance is 1e-10 / (1 + 1e-10); plain sums of the inflow and the outflow
        // give 0.
        let (mut inflow, mut outflow) = (0.0, 0.0);
        for q in flows() {
            if q > 0.0 {
                inflow += q;
            } else {
                outflow -= q;
            }
        }
        assert_eq!(
            (inflow - outflow) / inflow,
            0.0,
            "the plain sums lose the imbalance"
        );
        let imbalance = balance_of(flows()).imbalance;
        let exact = 1e-10 / (1.0 + 1e-10);
        assert!((imbalance - exact).abs() <= 1e-6 * exact, "{imbalance:e}");
    }

    #[test]
    fn merged_blocks_keep_the_compensated_sum() {
        // The blocks' sums merged in their order keep the small flows as the sum over them all
        // does: both near 1e-10, within a billionth of it (the compensations' own rounding).
        let values: Vec<f64> = flows().collect();
        let mut whole = Neumaier::default();
        values.iter().for_each(|&q| whole.add(q));
        let mut merged = Neumaier::default();
        for block in values.chunks(4096) {
            let mut sum = Neumaier::default();
            block.iter().for_each(|&q| sum.add(q));
            merged.merge(sum);
        }
        assert!(
            (merged.value() - whole.value()).abs() <= 1e-9 * whole.value(),
            "{merged:?} {whole:?}"
        );
    }
}
