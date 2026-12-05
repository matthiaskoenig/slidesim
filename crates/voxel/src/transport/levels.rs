//! The levels of the multirate transport: each cell steps with `dt / 2^l` for the level `l` of
//! its own stability limit, each face with the finer level of its two cells.
//!
//! A cell's level is the least `l >= 0` with `dt / 2^l <= cfl S_c / rate_c`, its own stable
//! step (the least of which is [`TransportPlan::stable_dt`]), then the levels are raised until
//! the cells of every face differ by at most one: a cell then has faces of its own level and of
//! the level above, no finer. A face (and a well link) takes the higher level of its cells, a
//! boundary face its cell's. The transport steps the cells of each level with the faces of the
//! level and the registers of their finer faces over each of the level's intervals.

use contracts::{ContractError, LEVELS_MAX_LIMIT};
use rayon::prelude::*;

use super::plan::{BoundaryFace, Face, FaceKind, NONE, TransportPlan};
use crate::VoxelError;

/// The time step levels of the cells and faces of a [`TransportPlan`] for a base step: a cell or
/// face of level `l` steps with `dt / 2^l`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Levels {
    /// The level of each cell, in the order of the plan's cells.
    pub cell: Vec<u8>,
    /// The level of each face (the higher of its two cells'), then of each boundary face (its
    /// cell's), in the order of the plan's faces and boundary faces.
    pub face: Vec<u8>,
    /// The number of well links at each level (the higher of the levels of a link's node and
    /// voxel), from level 0 to [`Levels::max`]: none without wells.
    pub well_links: Vec<u64>,
    /// Whether each well, in the order of the wells, has a link of the level above its node's
    /// (to a voxel of that level): none without wells.
    pub well_above: Vec<bool>,
    /// The highest level, 0 where every cell is stable at the base step.
    pub max: u8,
}

impl Levels {
    /// The levels of the cells and faces of `plan` for the base step `dt` in s with the Courant
    /// number `cfl` and at most `cap` levels above level 0.
    ///
    /// Each cell `c` takes the least level `l >= 0` with `dt / 2^l <= cfl S_c / rate_c`, its own
    /// stable step (the least of which is [`TransportPlan::stable_dt`]):
    /// `max(0, ceil(log2(dt rate_c / (cfl S_c))))`, the level 0 for a cell without a rate. The
    /// levels are then raised, from the highest down, until neighbouring cells (the two cells of
    /// a face) differ by at most one: every cell ends at the highest of its own level and
    /// `l_n - k` for each cell `n` `k` faces away, the least such levels, whatever the order of
    /// the cells (the node and the voxel of a well link are neighbours too). Each face and each
    /// well link takes the higher level of its two cells, each boundary face its cell's.
    ///
    /// Errors: [`VoxelError::Contract`] for a step that is not finite and positive, a `cfl`
    /// outside `(0, 0.5]` and a cap above [`LEVELS_MAX_LIMIT`]; [`VoxelError::Levels`] where cells
    /// need a level above the cap for their own stable step, with their number and the highest
    /// level (the smoothing raises no cell above the highest, so it is not run then).
    pub fn new(plan: &TransportPlan, dt: f64, cfl: f64, cap: u32) -> Result<Levels, VoxelError> {
        let invalid = |message: String| VoxelError::Contract(ContractError::Invalid(message));
        if !(dt.is_finite() && dt > 0.0) {
            return Err(invalid(format!(
                "the transport's step must be finite and > 0, got {dt} s"
            )));
        }
        if !(cfl.is_finite() && cfl > 0.0 && cfl <= 0.5) {
            return Err(invalid(format!("voxel.cfl must be in (0, 0.5], got {cfl}")));
        }
        if cap > LEVELS_MAX_LIMIT {
            return Err(invalid(format!(
                "voxel.levels_max must be at most {LEVELS_MAX_LIMIT} (2^{LEVELS_MAX_LIMIT} substeps of \
                 a base step), got {cap}"
            )));
        }
        let rates = plan.rates();
        let mut cell: Vec<u32> = (rates.par_iter().zip(&plan.storage))
            .map(|(&rate, &s)| level(dt, limit(cfl, s, rate)))
            .collect();
        let needed = cell.iter().copied().max().unwrap_or(0);
        if needed > cap {
            let cells = cell.iter().filter(|&&l| l > cap).count();
            return Err(VoxelError::Levels {
                cells,
                needed,
                cap,
                limit: "voxel.levels_max",
                dt_max: plan.longest_dt(cap),
            });
        }
        smooth(plan, &mut cell);
        // Within the cap, at most `LEVELS_MAX_LIMIT`: a level fits a byte.
        let cell: Vec<u8> = cell.into_iter().map(|l| l as u8).collect();
        let mut face: Vec<u8> = (plan.faces.par_iter())
            .map(|f| cell[f.up as usize].max(cell[f.down as usize]))
            .collect();
        face.extend((plan.boundary_faces.iter()).map(|f| cell[f.cell as usize]));
        let count = needed as usize + 1;
        let (well_links, well_above) = match &plan.wells {
            None => (vec![0u64; count], Vec::new()),
            Some(wells) => {
                let per_well: Vec<(Vec<u64>, bool)> = (0..wells.wells.len())
                    .into_par_iter()
                    .map(|w| {
                        let (mut counts, mut above) = (vec![0u64; count], false);
                        wells.of_well(w, &plan.tissue, |link| {
                            let (node, voxel) = plan.link_cells(&link);
                            let (kn, kv) = (cell[node as usize], cell[voxel as usize]);
                            counts[usize::from(kn.max(kv))] += 1;
                            above |= kv > kn;
                        });
                        (counts, above)
                    })
                    .collect();
                let mut counts = vec![0u64; count];
                for (of_well, _) in &per_well {
                    counts.iter_mut().zip(of_well).for_each(|(a, b)| *a += b);
                }
                (
                    counts,
                    per_well.into_iter().map(|(_, above)| above).collect(),
                )
            }
        };
        Ok(Levels {
            cell,
            face,
            well_links,
            well_above,
            max: needed as u8,
        })
    }

    /// The number of cells at each level, from level 0 to [`Levels::max`].
    pub fn histogram(&self) -> Vec<u64> {
        let mut counts = vec![0u64; usize::from(self.max) + 1];
        for &l in &self.cell {
            counts[usize::from(l)] += 1;
        }
        counts
    }
}

/// The largest stable step of a cell of storage `s` and rate `rate` at the Courant number
/// `cfl`, `cfl s / rate`; infinite without a rate.
pub(crate) fn limit(cfl: f64, s: f64, rate: f64) -> f64 {
    if rate > 0.0 {
        cfl * s / rate
    } else {
        f64::INFINITY
    }
}

/// The least level `l >= 0` with `dt / 2^l <= limit`, by exact halvings of `dt` (so a step equal
/// to the limit is level 0, without the rounding of a logarithm).
fn level(dt: f64, limit: f64) -> u32 {
    if dt <= limit {
        return 0;
    }
    let step = |l: u32| dt * 0.5f64.powi(l as i32);
    // An estimate within one of the level, then the exact one.
    let mut l = ((dt / limit).log2().ceil().max(1.0) as u32).min(1100);
    while l > 0 && step(l - 1) <= limit {
        l -= 1;
    }
    while step(l) > limit {
        l += 1;
    }
    l
}

/// Raises the levels `cell` of the cells of `plan` until the two cells of every face and of every
/// well link differ by at most one: from the highest level `L` down to 1, every cell below `L - 1`
/// beside a cell of level `L` rises to `L - 1`. A round reads the levels of the round before and
/// writes each cell's own, so the result does not depend on the threads.
fn smooth(plan: &TransportPlan, cell: &mut Vec<u32>) {
    let n_faces = plan.faces.len();
    let max = cell.iter().copied().max().unwrap_or(0);
    let mut next = vec![0u32; cell.len()];
    for top in (2..=max).rev() {
        let now = &*cell;
        (next.par_iter_mut().enumerate()).for_each(|(c, next)| {
            let own = now[c];
            let links = &plan.links[plan.offsets[c]..plan.offsets[c + 1]];
            let beside = || {
                let mut found = (links.iter())
                    .filter(|&&f| (f as usize) < n_faces)
                    .any(|&f| {
                        let face = &plan.faces[f as usize];
                        let other = if face.up as usize == c {
                            face.down
                        } else {
                            face.up
                        };
                        now[other as usize] == top
                    });
                if !found {
                    plan.well_links_of(c, |link, node| {
                        found |= now[plan.other_cell(&link, node) as usize] == top;
                    });
                }
                found
            };
            *next = if own + 1 < top && beside() {
                top - 1
            } else {
                own
            };
        });
        std::mem::swap(cell, &mut next);
    }
}

/// The faces of one level and the cells they touch, numbered within the group: a
/// self-contained system on which the transport takes the Heun step of the level.
///
/// Its cells are the cells of the level, which step (with their continuity compensation,
/// R21); the cells of the level below with a face of this level, which keep their value and
/// register the faces' fluxes; and the far cells of its faces of other levels, which keep their
/// value; in the order of the plan's cells. Its faces and boundary faces keep the plan's order,
/// their cells renumbered; a face reconstructs by MUSCL wherever the plan gives it a far cell,
/// across a change of level too, from the values of the far cell and the upwind cell at the
/// stage's time (a cell of a coarser level read within its interval).
#[derive(Debug, Clone)]
pub(crate) struct Group {
    /// The plan's index of each of the group's cells, ascending.
    pub(crate) cells: Vec<u32>,
    /// Whether each cell is of the level (it steps here) or of another (it keeps its value, and
    /// registers the fluxes of its faces of this level where it has any).
    pub(crate) own: Vec<bool>,
    /// The storage of each cell in um^3.
    pub(crate) storage: Vec<f64>,
    /// The continuity residual of each cell of the level in um^3/s, 0 for a cell of the level
    /// below (whose compensation belongs to its own level).
    pub(crate) continuity: Vec<f64>,
    /// The faces of the level, their cells numbered within the group.
    pub(crate) faces: Vec<Face>,
    /// The boundary faces of the level, their cells numbered within the group.
    pub(crate) boundary_faces: Vec<BoundaryFace>,
    /// The plan's index of each boundary face, in [`TransportPlan`]'s boundary faces.
    pub(crate) boundary_index: Vec<u32>,
    /// The faces of each cell of the group in compressed rows over `links`, each an index into
    /// the group's faces and then its boundary faces (`faces.len() + b`), ascending: the plan's
    /// row of the cell restricted to the level.
    pub(crate) offsets: Vec<usize>,
    /// The faces of the cells.
    pub(crate) links: Vec<u32>,
}

impl Group {
    /// Whether the group has no cell: no cell of the level and no face of it.
    pub(crate) fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

/// The faces of a plan with its well links as faces after its own, and each cell's row over them:
/// what the CPU's groups are cut from. The CPU, the reference for the grids it steps, holds a
/// face per well link, which a plan does not ([`super::plan::PlanWells`]).
struct Explicit {
    /// The plan's faces, then its well links in the order of the wells and their voxels, each
    /// oriented with its flow, first-order and without diffusion.
    faces: Vec<Face>,
    /// The level of each face, then of each boundary face.
    level: Vec<u8>,
    /// The faces of each cell in compressed rows over `links`.
    offsets: Vec<usize>,
    /// The faces of the cells, each an index into the faces and then the boundary faces
    /// (`faces.len() + b`), ascending within a cell: its row of the plan, its well links after
    /// its faces.
    links: Vec<u32>,
}

/// Refuses the faces of a CPU transport, `faces` faces of its plan, `links` well links and
/// `boundary` boundary faces, which a 32-bit index (below [`NONE`]) does not hold: the CPU
/// indexes its well links as faces, the plan's own check counts no well link.
///
/// Errors: [`VoxelError::Capacity`] where they pass it.
pub(crate) fn ensure_explicit_fits(
    faces: u64,
    links: u64,
    boundary: u64,
) -> Result<(), VoxelError> {
    let all = faces.saturating_add(links).saturating_add(boundary);
    if all >= u64::from(NONE) {
        return Err(VoxelError::Capacity {
            what: "transport faces and well links of a CPU transport",
            count: all,
            limit: u64::from(NONE),
            within: "a 32-bit index holds",
        });
    }
    Ok(())
}

impl Explicit {
    /// The faces of `plan` with `levels` and its well links.
    ///
    /// Errors: [`VoxelError::Capacity`] where the faces and the well links pass a 32-bit index
    /// ([`ensure_explicit_fits`]).
    fn of(plan: &TransportPlan, levels: &Levels) -> Result<Explicit, VoxelError> {
        let n_plan = plan.faces.len();
        let links = (plan.wells.as_ref()).map_or(0, |w| w.wells.links_total(&plan.tissue));
        ensure_explicit_fits(n_plan as u64, links, plan.boundary_faces.len() as u64)?;
        let cells = plan.cells();
        let mut faces = plan.faces.clone();
        let mut level = levels.face[..n_plan].to_vec();
        if let Some(wells) = &plan.wells {
            for w in 0..wells.wells.len() {
                wells.of_well(w, &plan.tissue, |link| {
                    let (node, voxel) = plan.link_cells(&link);
                    let (up, down) = if link.node_up() {
                        (node, voxel)
                    } else {
                        (voxel, node)
                    };
                    faces.push(Face {
                        up,
                        down,
                        far: NONE,
                        flow: link.flow(),
                        diffusive: 0.0,
                        kind: FaceKind::Well,
                    });
                    level.push(levels.cell[node as usize].max(levels.cell[voxel as usize]));
                });
            }
        }
        // The well links of each cell, ascending.
        let mut start = vec![0usize; cells + 1];
        for face in &faces[n_plan..] {
            start[face.up as usize + 1] += 1;
            start[face.down as usize + 1] += 1;
        }
        for c in 0..cells {
            start[c + 1] += start[c];
        }
        let mut next = start.clone();
        let mut of_cell = vec![0u32; start[cells]];
        for (k, face) in faces.iter().enumerate().skip(n_plan) {
            for c in [face.up, face.down] {
                of_cell[next[c as usize]] = k as u32;
                next[c as usize] += 1;
            }
        }
        let n_all = faces.len() as u32;
        level.extend_from_slice(&levels.face[n_plan..]);
        let mut offsets = Vec::with_capacity(cells + 1);
        let mut links = Vec::with_capacity(plan.links.len() + of_cell.len());
        offsets.push(0);
        for c in 0..cells {
            let (own, bounds) = plan.row(c);
            links.extend_from_slice(own);
            links.extend_from_slice(&of_cell[start[c]..start[c + 1]]);
            links.extend(bounds.iter().map(|&b| b - n_plan as u32 + n_all));
            offsets.push(links.len());
        }
        Ok(Explicit {
            faces,
            level,
            offsets,
            links,
        })
    }
}

/// The groups of `plan` with `levels`, one per level from 0 to [`Levels::max`], its well links
/// among the faces of their levels.
///
/// Errors: [`VoxelError::Capacity`] where the faces and the well links pass a 32-bit index
/// ([`ensure_explicit_fits`]).
pub(crate) fn groups(plan: &TransportPlan, levels: &Levels) -> Result<Vec<Group>, VoxelError> {
    let explicit = Explicit::of(plan, levels)?;
    let Explicit {
        faces: all_faces,
        level: face_level,
        offsets: all_offsets,
        links: all_links,
    } = &explicit;
    let n_faces = all_faces.len();
    let count = usize::from(levels.max) + 1;
    // The cells of each group, ascending: each cell in its level's, and in the level above's
    // where it has a face of that level.
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); count];
    for c in 0..plan.cells() {
        let l = levels.cell[c];
        members[usize::from(l)].push(c as u32);
        let links = &all_links[all_offsets[c]..all_offsets[c + 1]];
        if links.iter().any(|&f| face_level[f as usize] > l) {
            members[usize::from(l) + 1].push(c as u32);
        }
    }
    // The far cells of the faces, which the reconstruction reads at their value.
    for (face, &l) in all_faces.iter().zip(face_level) {
        if face.far != NONE {
            members[usize::from(l)].push(face.far);
        }
    }
    for cells in &mut members {
        cells.sort_unstable();
        cells.dedup();
    }
    // The index of each face within its group.
    let mut local_face = vec![NONE; face_level.len()];
    let mut sizes = vec![(0u32, 0u32); count];
    for (f, &l) in face_level.iter().enumerate() {
        let size = &mut sizes[usize::from(l)];
        if f < n_faces {
            local_face[f] = size.0;
            size.0 += 1;
        } else {
            local_face[f] = size.1;
            size.1 += 1;
        }
    }
    let groups = members
        .into_iter()
        .enumerate()
        .map(|(l, cells)| {
            let level = l as u8;
            let local = |c: u32| -> u32 {
                cells
                    .binary_search(&c)
                    .expect("a face's cell is in its group") as u32
            };
            let of_level = |c: u32| levels.cell[c as usize] == level;
            let faces: Vec<Face> = (all_faces.iter().zip(face_level))
                .filter(|&(_, &fl)| fl == level)
                .map(|(face, _)| Face {
                    up: local(face.up),
                    down: local(face.down),
                    far: if face.far == NONE {
                        NONE
                    } else {
                        local(face.far)
                    },
                    ..*face
                })
                .collect();
            let (mut boundary_faces, mut boundary_index) = (Vec::new(), Vec::new());
            for (b, face) in plan.boundary_faces.iter().enumerate() {
                if face_level[n_faces + b] == level {
                    boundary_faces.push(BoundaryFace {
                        cell: local(face.cell),
                        ..*face
                    });
                    boundary_index.push(b as u32);
                }
            }
            let mut offsets = Vec::with_capacity(cells.len() + 1);
            let mut links = Vec::new();
            offsets.push(0);
            for &c in &cells {
                let c = c as usize;
                for &f in &all_links[all_offsets[c]..all_offsets[c + 1]] {
                    let f = f as usize;
                    if face_level[f] == level {
                        let base = if f < n_faces { 0 } else { faces.len() as u32 };
                        links.push(base + local_face[f]);
                    }
                }
                offsets.push(links.len());
            }
            let own = cells.iter().map(|&c| of_level(c)).collect();
            let storage = cells.iter().map(|&c| plan.storage[c as usize]).collect();
            let continuity = (cells.iter())
                .map(|&c| {
                    if of_level(c) {
                        plan.continuity[c as usize]
                    } else {
                        0.0
                    }
                })
                .collect();
            Group {
                cells,
                own,
                storage,
                continuity,
                faces,
                boundary_faces,
                boundary_index,
                offsets,
                links,
            }
        })
        .collect();
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::plan::tests::plan;

    #[test]
    fn a_cpu_transport_refuses_faces_and_well_links_past_a_32_bit_index() {
        // The plan's own check counts its faces and boundary faces, not the well links the CPU
        // appends as faces: those that would pass a 32-bit index are refused, not wrapped.
        let limit = u64::from(NONE);
        assert!(ensure_explicit_fits(1000, 6_000_000, 3).is_ok());
        assert!(ensure_explicit_fits(limit - 4, 1, 2).is_ok());
        for (faces, links, boundary) in [(limit - 4, 2, 2), (1000, limit, 3), (1, u64::MAX, 1)] {
            match ensure_explicit_fits(faces, links, boundary) {
                Err(VoxelError::Capacity {
                    count, limit: l, ..
                }) => {
                    assert_eq!(l, limit);
                    assert_eq!(count, faces.saturating_add(links).saturating_add(boundary));
                }
                other => panic!("{faces} faces and {links} links: {other:?}"),
            }
        }
    }

    #[test]
    fn a_level_is_the_least_whose_step_is_within_the_limit() {
        assert_eq!(level(1.0, 1.0), 0);
        assert_eq!(level(1.0, 2.0), 0);
        assert_eq!(level(1.0, f64::INFINITY), 0);
        assert_eq!(level(1.0, 0.5), 1);
        assert_eq!(level(1.0, 0.4999), 2);
        assert_eq!(level(1.0, 0.25), 2);
        assert_eq!(level(3.0, 1.0), 2);
        assert_eq!(level(1.0, 2f64.powi(-40)), 40);
        assert_eq!(level(1.0, 2f64.powi(-40) * 0.999), 41);
    }

    #[test]
    fn smoothing_lowers_the_levels_by_one_per_face_away_from_a_fast_cell() {
        // The 5 voxels (cells 0 to 4) in a line, the nodes (cells 5 to 9): root node 5, chain
        // 5-6-7, branches 7-8 and 7-9, wells 8-3 and 9-4. Node 5 at level 4: node 6 rises to 3,
        // node 7 to 2, nodes 8 and 9 to 1; the voxels stay at 0.
        let plan = plan(1.0, 1.0);
        let mut cell = vec![0, 0, 0, 0, 0, 4, 0, 0, 0, 0];
        smooth(&plan, &mut cell);
        assert_eq!(cell, [0, 0, 0, 0, 0, 4, 3, 2, 1, 1]);
        // A fast voxel at one end of the line: the voxels fall by one per face, the nodes by one
        // per face from it through the wells (node 9 beside voxel 4, node 7 beside node 9).
        let mut cell = vec![0, 0, 0, 0, 5, 0, 0, 0, 0, 0];
        smooth(&plan, &mut cell);
        assert_eq!(cell, [1, 2, 3, 4, 5, 1, 2, 3, 3, 4]);
    }

    #[test]
    fn faces_take_the_higher_level_and_groups_hold_what_their_faces_read() {
        // Nodes of 1000 um^3 with a flow of 1000 um^3/s have the limit 0.45 s, the bifurcation
        // (node 7, two outflows) 0.225 s; the voxels of 5e5 um^3 far longer. At 1.8 s the nodes
        // take level 2, the bifurcation 3, and the voxels with a well (3 and 4) rise to 1.
        let plan = plan(1.0, 1000.0);
        let levels = Levels::new(&plan, 1.8, 0.45, 24).unwrap();
        assert_eq!(levels.cell, [0, 0, 0, 1, 1, 2, 2, 3, 2, 2]);
        assert_eq!(levels.max, 3);
        assert_eq!(levels.histogram(), [3, 2, 4, 1]);
        let expected: Vec<u8> = (plan.faces.iter())
            .map(|f| levels.cell[f.up as usize].max(levels.cell[f.down as usize]))
            .chain([levels.cell[5]])
            .collect();
        assert_eq!(levels.face, expected);

        let groups = groups(&plan, &levels).unwrap();
        assert_eq!(groups.len(), 4);
        // Each group: the cells of its level, those of the level below with a face of it and
        // the far cells of its faces.
        assert_eq!(groups[0].cells, [0, 1, 2]);
        assert_eq!(groups[1].cells, [1, 2, 3, 4]);
        assert_eq!(groups[2].cells, [3, 4, 5, 6, 8, 9]);
        assert_eq!(groups[3].cells, [5, 6, 7, 8, 9]);
        let own = |g: &Group| -> Vec<u32> {
            (g.cells.iter().zip(&g.own))
                .filter(|&(_, &own)| own)
                .map(|(&c, _)| c)
                .collect()
        };
        assert_eq!(own(&groups[1]), [3, 4]);
        assert_eq!(own(&groups[3]), [7]);
        let ends = |g: &Group| -> Vec<(u32, u32, u32)> {
            let global = |c: u32| if c == NONE { NONE } else { g.cells[c as usize] };
            (g.faces.iter())
                .map(|f| (global(f.up), global(f.down), global(f.far)))
                .collect()
        };
        // MUSCL wherever the plan has a far cell, across a change of level too (the faces 2-3
        // and 3-4 read the voxels of level 0 behind them, the edge 6-7 node 5 of level 2).
        assert_eq!(ends(&groups[0]), [(0, 1, NONE), (1, 2, 0)]);
        assert_eq!(ends(&groups[1]), [(2, 3, 1), (3, 4, 2)]);
        assert_eq!(ends(&groups[2]), [(5, 6, NONE), (8, 3, NONE), (9, 4, NONE)]);
        assert_eq!(ends(&groups[3]), [(6, 7, 5), (7, 8, NONE), (7, 9, NONE)]);
        assert_eq!(groups[2].boundary_index, [0]);
        assert_eq!(groups[2].boundary_faces[0].cell, 2);
        // The compensation belongs to each cell's own level only: voxels 1 and 2 in group 1 have
        // none.
        assert_eq!(groups[1].continuity[..2], [0.0, 0.0]);
        assert_eq!(groups[1].continuity[2], plan.continuity[3]);
        assert_ne!(plan.continuity[3], 0.0);
        // Each face and each well link is in exactly one group, each cell's links split over its
        // groups (a well link in the rows of its two cells).
        let faces: usize = groups.iter().map(|g| g.faces.len()).sum();
        assert_eq!(faces, plan.faces.len() + 2);
        let links: usize = groups.iter().map(|g| g.links.len()).sum();
        assert_eq!(links, plan.links.len() + 4);
        // The two well links are of level 2, their nodes'.
        assert_eq!(levels.well_links, [0, 0, 2, 0]);
    }

    #[test]
    fn a_cap_above_the_limit_or_a_bad_step_is_refused() {
        let plan = plan(1.0, 1000.0);
        for (dt, cfl, cap) in [
            (0.0, 0.45, 24),
            (f64::NAN, 0.45, 24),
            (1.0, 0.6, 24),
            (1.0, 0.45, 64),
        ] {
            let error = Levels::new(&plan, dt, cfl, cap).unwrap_err();
            assert!(matches!(error, VoxelError::Contract(_)), "{error}");
        }
        let error = Levels::new(&plan, 1.8, 0.45, 1).unwrap_err();
        assert!(
            matches!(
                error,
                VoxelError::Levels {
                    cells: 5,
                    needed: 3,
                    cap: 1,
                    limit: "voxel.levels_max",
                    ..
                }
            ),
            "{error}"
        );
        // At 3.6 s the nodes need level 3 and the bifurcation 4 (the highest, the cap + 3); the
        // voxels with a well need 0 for themselves and the smoothing raises them to 2, above the
        // cap of 1. The cap is checked before the smoothing: the error names the 5 nodes that
        // need more, not the 7 cells above the cap after it, and the highest raw level.
        let smoothed = Levels::new(&plan, 3.6, 0.45, 24).unwrap();
        assert_eq!(smoothed.cell, [0, 0, 1, 2, 2, 3, 3, 4, 3, 3]);
        assert_eq!(smoothed.cell.iter().filter(|&&l| l > 1).count(), 7);
        let error = Levels::new(&plan, 3.6, 0.45, 1).unwrap_err();
        assert!(
            matches!(
                error,
                VoxelError::Levels {
                    cells: 5,
                    needed: 4,
                    cap: 1,
                    limit: "voxel.levels_max",
                    ..
                }
            ),
            "{error}"
        );
    }
}
