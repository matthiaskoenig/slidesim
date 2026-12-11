//! The finite volumes of the transport: its cells, their storages, the faces between them with
//! the perfusion's flows and the diffusive conductances, the boundary faces where the phase
//! enters and leaves, and the step.
//!
//! A field is planned on the problem of its phase and its flows ([`field_coefficients`]): a field
//! of the blood phase on the blood's perfusion, one of the bile phase on the bile's solve, whose
//! graph is the biliary tree B and whose one boundary is B's root. The cells are the free tissue
//! voxels (no bead, some tissue), whose storage is their volume of the phase `phi * tissue * h^3`
//! (`phi` the blood field's porosity, or the bile's fraction `bile.fraction`), and then the nodes
//! of the phase's graph, whose storage is their lumen `volume_um3`. The faces are the tissue faces
//! between two free voxels and the edges of the graph, and the well links from a terminal node to
//! each voxel of its ball are found from the wells' balls ([`PlanWells`]), their flows computed
//! where they are used; the boundary faces are the bead links (a bead voxel to a free neighbour)
//! and the roots of the trees. Bead voxels are no cells: an arterial or portal bead holds the
//! inflow concentration of its tag, a venous bead absorbs what reaches it.
//!
//! The step of the implicit sweep is set by [`TransportPlan::with_step`], at most the field's
//! diffusion bound ([`TransportPlan::bound_dt`]), which depends on the tissue fractions, the
//! beads and the field alone: a run checks every field's step against it before any is built
//! ([`check_step`]).

use contracts::{
    Condition, ContractError, FieldSpec, Precision, VoxelField, VoxelOptions, VoxelTerminals,
    voxel_field,
};
use rayon::prelude::*;
use vessels::TreeId;

use super::device_plan::Upwind;
use super::order::{SweepOrder, TreesApart};
pub(crate) use super::wells::{PlanWells, WellLink};
use crate::perfusion::{PerfusionSolution, VolumeSource};
use crate::problem::{ARTERIAL_BEAD, VENOUS_BEAD, harmonic_mean};
use crate::wells::BallSum;
use crate::{Fractions, Grid, PerfusionProblem, VoxelError, WellSizes};

/// The index of no cell: a voxel that is no cell, a face without a second upwind cell.
pub(crate) const NONE: u32 = u32::MAX;

/// The position of no voxel in the whole grid (positions are 64-bit): a root's boundary face's
/// outside, the worst cell's voxel where nothing diffuses.
pub(crate) const NO_VOXEL: u64 = u64::MAX;

/// The share of a cell's diffusive time `S_c / sum_f D_f` the implicit sweep's step may take at
/// most ([`TransportPlan::bound_dt`]): its explicit diffusion keeps every value within its
/// neighbours' then, and none goes negative.
pub const DIFFUSION_SAFETY: f64 = 0.45;

/// A [`VoxelError::Contract`] error with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

/// The concentration of a field at an inflow tag over time: linear between its points, constant
/// before the first and after the last (`VoxelOptions::inflow`'s tables, or a constant).
#[derive(Debug, Clone, PartialEq)]
pub struct InflowTable {
    /// `[time s, concentration mM]`, the times strictly increasing.
    points: Vec<[f64; 2]>,
}

impl InflowTable {
    /// The table of `points`, `[time s, concentration mM]` pairs.
    ///
    /// Errors: [`VoxelError::Contract`] for no points, a time or a concentration that is not
    /// finite, a concentration below 0, and times that do not strictly increase.
    pub fn new(points: Vec<[f64; 2]>) -> Result<InflowTable, VoxelError> {
        if points.is_empty() {
            return Err(invalid("an inflow table needs at least one point".into()));
        }
        for &[t, c] in &points {
            if !(t.is_finite() && c.is_finite() && c >= 0.0) {
                return Err(invalid(format!(
                    "an inflow table's point [{t}, {c}] must have a finite time and a finite \
                     concentration >= 0"
                )));
            }
        }
        if let Some(w) = points.windows(2).find(|w| w[0][0] >= w[1][0]) {
            return Err(invalid(format!(
                "an inflow table's times must strictly increase, got {} after {}",
                w[1][0], w[0][0]
            )));
        }
        Ok(InflowTable { points })
    }

    /// The constant concentration `c` mM at all times.
    pub fn constant(c: f64) -> InflowTable {
        InflowTable {
            points: vec![[0.0, c]],
        }
    }

    /// The largest concentration of the table in mM, the largest of its points' (a piecewise
    /// linear table takes no other).
    pub fn max(&self) -> f64 {
        self.points.iter().fold(0.0, |c, &[_, x]| c.max(x))
    }

    /// The concentration in mM at time `t` s.
    pub fn at(&self, t: f64) -> f64 {
        let points = &self.points;
        let after = points.partition_point(|p| p[0] <= t);
        match after {
            0 => points[0][1],
            n if n == points.len() => points[n - 1][1],
            n => {
                let ([t0, c0], [t1, c1]) = (points[n - 1], points[n]);
                c0 + (c1 - c0) * (t - t0) / (t1 - t0)
            }
        }
    }
}

/// Where the phase crosses the domain's boundary: the beads of one tag, or one root of a tree.
#[derive(Debug, Clone, PartialEq)]
pub struct Boundary {
    /// The tag: `A_terminal`, `P_terminal` or `V_terminal` for the beads, `A_root`, `P_root` or
    /// `V_root` for a root of the blood's trees, `B_root` for the biliary tree's.
    pub tag: String,
    /// The concentration of the fluid that enters here (0 at `B_root`, where nothing enters).
    pub inflow: InflowTable,
}

/// What a face joins: a tissue face along an axis or an edge of the graph (a well link is no
/// face of the plan: [`PlanWells`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FaceKind {
    /// Two voxels along x.
    TissueX,
    /// Two voxels along y.
    TissueY,
    /// Two voxels along z.
    TissueZ,
    /// Two nodes of the graph.
    Edge,
}

impl FaceKind {
    /// The kind of the tissue faces along the axis `d` (0, 1 or 2 for x, y or z).
    fn tissue(d: usize) -> FaceKind {
        [FaceKind::TissueX, FaceKind::TissueY, FaceKind::TissueZ][d]
    }
}

/// A face between two cells of the transport, oriented with the flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Face {
    /// The cell the flow comes from (either cell where nothing flows).
    pub(crate) up: u32,
    /// The cell the flow goes to.
    pub(crate) down: u32,
    /// The volumetric flow from `up` to `down` in um^3/s, `>= 0`.
    pub(crate) flow: f64,
    /// The diffusive conductance in um^3/s, `d * phi * h * hmean(tissue)` on a tissue face, 0
    /// on an edge (and on a well link).
    pub(crate) diffusive: f64,
    /// What the face joins.
    pub(crate) kind: FaceKind,
}

/// A face between a cell and the outside: a bead link or a root.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BoundaryFace {
    /// The cell.
    pub(crate) cell: u32,
    /// The boundary, by its index in [`TransportPlan::boundaries`].
    pub(crate) boundary: u32,
    /// The volumetric flow into the cell in um^3/s, negative where blood leaves.
    pub(crate) flow: f64,
    /// The diffusive conductance to the outside's concentration in um^3/s: that of the tissue
    /// face for an arterial or portal bead link, 0 for a venous bead link (an outflow) and a
    /// root.
    pub(crate) diffusive: f64,
    /// The voxel on the other side of a bead link, the bead's (its position in the whole grid,
    /// 64-bit); [`NO_VOXEL`] for a root.
    pub(crate) outside: u64,
}

/// The key of a bead link whose cell is the voxel of global index `voxel` and whose bead lies in
/// the `direction` of it, in the order of a cell's row (0 to 5: `-z, -y, -x, +x, +y, +z`):
/// `6 voxel + direction`. A boundary's totals sum its bead links in the order of their keys
/// ([`TransportPlan::boundary_order`]; `kernels/plan.cu`'s `tissue_flows` writes the same).
pub(crate) fn bead_link_key(voxel: u64, direction: u64) -> u64 {
    6 * voxel + direction
}

/// The boundary faces in the order their totals sum them in, of the keys `keys` of the first
/// faces, the bead links ([`bead_link_key`]), and `faces` faces in all: the bead links by their
/// keys, then the other faces, the roots, in their order.
pub(crate) fn boundary_order(keys: &[u64], faces: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..keys.len() as u32).collect();
    order.par_sort_unstable_by_key(|&f| keys[f as usize]);
    order.extend(keys.len() as u32..faces as u32);
    order
}

/// What a tissue cell's storage and its tissue faces' diffusive conductances are of the tissue
/// fractions `t` of its voxels: the storage `porosity * t * volume`, the conductance of a face
/// between the voxels `v` below and `w` above it `open * hmean(t_v, t_w)`, each computed in
/// double in this order (so a device that holds the fractions computes the same values).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TissueCoefficients {
    /// The field's porosity.
    pub(crate) porosity: f64,
    /// The volume of a voxel in um^3.
    pub(crate) volume: f64,
    /// `d * porosity * h` in um^3/s for the diffusion coefficient `d` and the voxel size `h`: a
    /// face's area `h^2` over the distance `h` between the voxels' centres.
    pub(crate) open: f64,
}

impl TissueCoefficients {
    /// The coefficients of the field of `coefficients` in the tissue of `problem`'s grid: the
    /// one place they are computed, so that the plan's diffusion bound and the run's check of a
    /// step before any plan ([`check_step`]) are the same bits.
    pub(crate) fn of(problem: &PerfusionProblem, coefficients: &VoxelField) -> TissueCoefficients {
        let grid = &problem.grid;
        TissueCoefficients {
            porosity: coefficients.porosity,
            volume: grid.voxel_volume_um3(),
            // `d phi A / h` with `A = h^2`.
            open: coefficients.diffusion * coefficients.porosity * grid.voxel_um,
        }
    }

    /// The storage in um^3 of a tissue cell of the tissue fraction `t`.
    pub(crate) fn storage(&self, t: f32) -> f64 {
        self.porosity * f64::from(t) * self.volume
    }

    /// The diffusive conductance in um^3/s of a tissue face between the voxels of the tissue
    /// fractions `below` and `above`.
    pub(crate) fn diffusive(&self, below: f32, above: f32) -> f64 {
        self.open * hmean(below, above)
    }
}

/// The finite volumes of a transport ([`crate::transport::Transport`]), the order of its sweep
/// and its step, built once from a perfusion problem and its steady flows.
///
/// The cells are the free tissue voxels (no bead and a tissue fraction above 0), in the order of
/// the voxels, then the nodes of the graph in their order. The faces are the tissue faces and the
/// edges; the well links of the trees mode are found from the wells' balls (`PlanWells`), none
/// kept, and a cell's row runs over its faces, its well links, then its boundary faces.
#[derive(Debug, Clone)]
pub struct TransportPlan {
    /// The cell of each voxel, [`NONE`] for a voxel that is no cell.
    pub(crate) voxel_cell: Vec<u32>,
    /// The number of tissue cells, the first cells.
    pub(crate) tissue_cells: usize,
    /// The voxels of the grid along x, y and z.
    pub(crate) dims: [usize; 3],
    /// The voxels' fractions, of whose tissue fractions a tissue cell's storage and its tissue
    /// faces' diffusive conductances follow ([`TissueCoefficients`]): the problem's, shared by
    /// every field's plan and the observation.
    pub(crate) fractions: Fractions,
    /// The field's porosity: a voxel's blood volume fraction is `porosity * tissue`.
    pub(crate) porosity: f64,
    /// The grid: its voxels' volume and their `(i, j, k)` for the cells coupled to the transport.
    pub(crate) grid: Grid,
    /// The storage of each cell in um^3: a voxel's blood volume, a node's lumen.
    pub(crate) storage: Vec<f64>,
    /// The faces between cells: the tissue faces (the first [`TransportPlan::tissue_faces`]),
    /// then the edges.
    pub(crate) faces: Vec<Face>,
    /// The number of tissue faces, the first faces, in the order of the voxel below each face
    /// and then of its axis.
    pub(crate) tissue_faces: usize,
    /// The boundary faces: the bead links, then the roots.
    pub(crate) boundary_faces: Vec<BoundaryFace>,
    /// The boundaries: the beads of each tag where the problem has beads, then the roots.
    pub(crate) boundaries: Vec<Boundary>,
    /// The well links of the trees mode, `None` without wells.
    pub(crate) wells: Option<PlanWells>,
    /// The tree of each node, in the order of the nodes.
    pub(crate) node_tree: Vec<TreeId>,
    /// The faces of each cell, in compressed rows over `links`: the cell `c`'s are
    /// `links[offsets[c]..offsets[c + 1]]` (its well links are not among them).
    pub(crate) offsets: Vec<usize>,
    /// The faces of the cells, each an index into the faces and then the boundary faces
    /// (`faces.len() + b` for the boundary face `b`), ascending within a cell.
    pub(crate) links: Vec<u32>,
    /// The volume source of each tissue cell in um^3/s ([`TransportPlan::source`]), the volume
    /// its out-flows carry beyond its in-flows; empty where the perfusion has no source or the
    /// field is not advected.
    pub(crate) source: Vec<f64>,
    /// The rate of the volume source per s, of which [`TransportPlan::source`] follows; 0 where
    /// the plan has none.
    pub(crate) source_rate: f64,
    /// The continuity residual of each cell in um^3/s: the flows out of it less the flows into
    /// it over its faces (the boundary faces among them), each a sum in the order of its faces,
    /// less its volume source. The scheme adds `u_c * continuity_c` to the cell's rate, so a
    /// constant field stays constant whatever the perfusion's residual (R19).
    pub(crate) continuity: Vec<f64>,
    /// The concentration of every cell at time 0, in mM.
    pub(crate) initial: f64,
    /// The diffusion bound in s ([`TransportPlan::bound_dt`]).
    pub(crate) bound: f64,
    /// The voxel of the worst cell of the diffusion bound (its position in the whole grid), the
    /// first of the least bound ([`NO_VOXEL`] where nothing diffuses).
    pub(crate) bound_voxel: u64,
    /// The step in s, NaN until [`TransportPlan::with_step`] sets it.
    pub(crate) dt: f64,
    /// The cells in the wavefronts of the upwind graph of the flows, the order of the implicit
    /// sweep.
    pub(crate) order: SweepOrder,
    /// The order with the trees apart from the tissue, which the CPU's sweep takes; `None` where
    /// a flow runs against it (a tissue cell draining into a node of an inflow tree, a node of a
    /// draining tree feeding a tissue cell) and the sweep keeps the trees in the chain.
    pub(crate) apart: Option<TreesApart>,
    /// The id of the field.
    pub(crate) field: String,
}

/// The sizes of the plan of a field through a problem ([`PlanSizes::of`]), which neither the
/// field nor the flows change but for the volume source ([`PlanSizes::source`]): known as soon as
/// the problem is assembled, before its perfusion is solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanSizes {
    /// The voxels of the grid.
    pub voxels: u64,
    /// The voxels of the grid along x, y and z.
    pub dims: [usize; 3],
    /// The cells: the free tissue voxels and the nodes.
    pub cells: u64,
    /// The nodes of the graph, the last cells.
    pub nodes: u64,
    /// The faces between cells: the tissue faces and the edges.
    pub faces: u64,
    /// The edges, the faces that are no tissue faces.
    pub edges: u64,
    /// The links of the wells to their voxels, each between a node and a tissue cell.
    pub well_links: u64,
    /// The counts of the wells' arrays.
    pub wells: WellSizes,
    /// The boundary faces: the bead links and the roots.
    pub boundary_faces: u64,
    /// The boundaries: the bead tags where the problem has beads, and the roots.
    pub boundaries: u64,
    /// Whether the tissue cells have a volume source ([`TransportPlan::source`], from the
    /// perfusion's [`VolumeSource`]): the flows on a device hold its voxels' bits.
    /// [`PlanSizes::of`] takes the problem's ([`PerfusionProblem::volume_source`]), which its
    /// solve carries into the solution.
    pub source: bool,
    /// Whether the problem has beads (the beads mode, [`contracts::VoxelTerminals::Beads`]).
    pub beads: bool,
}

impl PlanSizes {
    /// The sizes of the plan of any field through `problem` ([`TransportPlan::new`]), counted
    /// over the voxels on the threads of the rayon pool without building a face.
    pub fn of(problem: &PerfusionProblem) -> PlanSizes {
        let grid = &problem.grid;
        let [nx, ny, nz] = grid.dims;
        let layer = nx * ny;
        let stride = [1, nx, layer];
        let bead = |v: usize| problem.bead_tag.get(v).copied().unwrap_or(0);
        let (cells, faces, links) = (0..nz)
            .into_par_iter()
            .map(|k| {
                let (mut cells, mut faces, mut links) = (0u64, 0u64, 0u64);
                for v in k * layer..(k + 1) * layer {
                    let free_v = free(problem, v);
                    cells += u64::from(free_v);
                    let ijk = grid.ijk(v);
                    for d in 0..3 {
                        if ijk[d] + 1 == grid.dims[d] {
                            continue;
                        }
                        let w = v + stride[d];
                        match (free_v, free(problem, w)) {
                            (true, true) => faces += 1,
                            (true, false) => links += u64::from(bead(w) != 0),
                            (false, true) => links += u64::from(bead(v) != 0),
                            (false, false) => {}
                        }
                    }
                }
                (cells, faces, links)
            })
            .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let graph = &problem.graph;
        let count = |n: usize| n as u64;
        let beads = if problem.bead_tag.is_empty() {
            0
        } else {
            count(VoxelTerminals::Beads.tags().len())
        };
        let nodes = count(graph.nodes.len());
        let edges = count(graph.edges.len());
        PlanSizes {
            voxels: count(grid.len()),
            dims: grid.dims,
            cells: cells + nodes,
            nodes,
            faces: faces + edges,
            edges,
            boundary_faces: links + count(graph.roots.len()),
            boundaries: beads + count(graph.roots.len()),
            well_links: problem.wells.links_total(&problem.fractions),
            wells: problem.wells.sizes(),
            source: problem.volume_source.is_some(),
            beads: !problem.bead_tag.is_empty(),
        }
    }
}

/// The inflow concentration of `field` at `tag`: its table in `options`, else its constant
/// `dirichlet` boundary on the tag, else 0 (blood that brings none of the field).
fn inflow(field: &FieldSpec, options: &VoxelOptions, tag: &str) -> Result<InflowTable, VoxelError> {
    if let Some(table) = (options.inflow.iter()).find(|i| i.tag == tag && i.field == field.id) {
        return InflowTable::new(table.points.clone()).map_err(|e| {
            invalid(format!(
                "voxel.inflow (tag '{tag}', field '{}'): {e}",
                field.id
            ))
        });
    }
    let dirichlet = field.boundaries.iter().find_map(|b| match b.condition {
        Condition::Dirichlet { value } if b.tag == tag => Some(value),
        _ => None,
    });
    match dirichlet {
        Some(c) if c.is_finite() && c >= 0.0 => Ok(InflowTable::constant(c)),
        Some(c) => Err(invalid(format!(
            "field '{}': boundary '{tag}': the concentration must be finite and >= 0, got {c}",
            field.id
        ))),
        None => Ok(InflowTable::constant(0.0)),
    }
}

/// The boundaries of the transport of `field` through `problem` with `options`
/// ([`TransportPlan::boundaries`]): the beads of each tag where the problem has beads, then the
/// roots, each with its inflow table.
///
/// Errors: [`VoxelError::Contract`] for an inflow table that is no table and a dirichlet value
/// that is not finite and `>= 0`.
pub(crate) fn boundaries_of(
    problem: &PerfusionProblem,
    field: &FieldSpec,
    options: &VoxelOptions,
) -> Result<Vec<Boundary>, VoxelError> {
    let mut boundaries = Vec::new();
    if !problem.bead_tag.is_empty() {
        for tag in VoxelTerminals::Beads.tags() {
            boundaries.push(Boundary {
                tag: tag.into(),
                inflow: inflow(field, options, tag)?,
            });
        }
    }
    for root in &problem.graph.roots {
        let tag = format!("{}_root", root.tree.letter());
        let inflow = inflow(field, options, &tag)?;
        boundaries.push(Boundary { tag, inflow });
    }
    Ok(boundaries)
}

/// The coefficients of `field` for its transport through `problem` ([`voxel_field`] with the
/// problem's bile section, [`PerfusionProblem::bile`]): a field is planned on the problem of its
/// phase, a field of the bile phase living in `bile.fraction` of the tissue.
///
/// Errors: those of [`voxel_field`]; [`VoxelError::Contract`] for a field of another phase than
/// the problem's, naming the field and both phases.
pub(crate) fn field_coefficients(
    problem: &PerfusionProblem,
    field: &FieldSpec,
) -> Result<VoxelField, VoxelError> {
    if field.phase != problem.phase {
        return Err(invalid(format!(
            "field '{}' of the {} phase: planned on the problem of the {} phase",
            field.id,
            field.phase.name(),
            problem.phase.name()
        )));
    }
    Ok(voxel_field(field, problem.bile.as_ref())?)
}

/// The harmonic mean of two tissue fractions, that of the perfusion's face conductances.
fn hmean(a: f32, b: f32) -> f64 {
    harmonic_mean(f64::from(a), f64::from(b))
}

/// The boundary of the beads of `tag` (a value of [`PerfusionProblem::bead_tag`] above 0) in
/// [`TransportPlan::boundaries`]: the bead tags come first, in the order of
/// [`VoxelTerminals::Beads`]' tags, arterial, portal, venous, as the tags count from
/// [`ARTERIAL_BEAD`].
fn bead_boundary(tag: u8) -> u32 {
    u32::from(tag - ARTERIAL_BEAD)
}

/// Checks that the step `dt` s of the transport of `field` through `problem` is within its
/// diffusion bound ([`TransportPlan::bound_dt`]), computed from the problem's tissue fractions and
/// beads and the field's coefficients alone, as the plan computes it: before the perfusion is
/// solved and any plan is built, so that a run refuses a step too long for any of its fields
/// before the first field steps. Returns the bound in s.
///
/// Errors: [`VoxelError::Contract`] for a field the voxel transport does not take
/// ([`voxel_field`]), a field of another phase than the problem's ([`PerfusionProblem::phase`])
/// and a step that is not finite and positive; [`VoxelError::Step`] for a step above the bound,
/// naming the field, the bound and the voxel of its worst cell.
pub fn check_step(
    problem: &PerfusionProblem,
    field: &FieldSpec,
    dt: f64,
) -> Result<f64, VoxelError> {
    let tissue = TissueCoefficients::of(problem, &field_coefficients(problem, field)?);
    let (bound, voxel) = diffusion_bound(problem, &tissue);
    step_within(&field.id, dt, bound, voxel, problem.grid.dims)?;
    Ok(bound)
}

/// Checks the step `dt` s of the field `field` against its diffusion bound `bound`, the bound of
/// the voxel at the position `voxel` of a grid of `dims` voxels.
///
/// Errors: [`VoxelError::Contract`] for a step that is not finite and positive;
/// [`VoxelError::Step`] for a step above the bound.
pub(crate) fn step_within(
    field: &str,
    dt: f64,
    bound: f64,
    voxel: u64,
    dims: [usize; 3],
) -> Result<(), VoxelError> {
    if !(dt.is_finite() && dt > 0.0) {
        return Err(invalid(format!(
            "the transport step of field '{field}' must be finite and > 0, got {dt} s"
        )));
    }
    if dt > bound {
        return Err(VoxelError::Step {
            field: field.into(),
            dt,
            bound,
            voxel: crate::grid::ijk(dims, voxel as usize),
        });
    }
    Ok(())
}

/// The diffusion bound of `problem` for the tissue coefficients `coefficients`, `DIFFUSION_SAFETY
/// S_c / sum_f D_f` least over the tissue cells, and the voxel of its cell, the first of the least
/// bound (infinite and [`NO_VOXEL`] where nothing diffuses), on the threads of the rayon pool. Each
/// cell's sum runs in the order of its row in the plan, which
/// [`TransportPlan::diffusive_conductances`] sums: its tissue faces towards -z, -y, -x, +x, +y,
/// +z, then its bead links in the same order, a venous one adding 0. The nodes do not diffuse.
fn diffusion_bound(problem: &PerfusionProblem, coefficients: &TissueCoefficients) -> (f64, u64) {
    let grid = &problem.grid;
    let [nx, ny, nz] = grid.dims;
    let layer = nx * ny;
    let stride = [1, nx, layer];
    let tissue = &problem.fractions;
    let bead = |v: usize| problem.bead_tag.get(v).copied().unwrap_or(0);
    let free = |v: usize| free(problem, v);
    // The diffusive conductance of the face between the voxels `below` and `above` of a cell,
    // its neighbour `other` one of them, and whether it is a bead link: a tissue face to a free
    // neighbour, a bead link to a bead (0 to a venous bead), no face to a voxel without tissue.
    let face = |below: usize, above: usize, other: usize| -> Option<(f64, bool)> {
        if free(other) {
            Some((
                coefficients.diffusive(tissue.tissue(below), tissue.tissue(above)),
                false,
            ))
        } else {
            match bead(other) {
                0 => None,
                VENOUS_BEAD => Some((0.0, true)),
                _ => Some((
                    coefficients.diffusive(tissue.tissue(below), tissue.tissue(above)),
                    true,
                )),
            }
        }
    };
    (0..nz)
        .into_par_iter()
        .map(|k| {
            let mut least = (f64::INFINITY, NO_VOXEL);
            for v in (k * layer..(k + 1) * layer).filter(|&v| free(v)) {
                let ijk = grid.ijk(v);
                // The faces of the cell in the order of its row: below along z, y, x, then above
                // along x, y, z.
                let mut faces = [None; 6];
                for (n, d) in [2, 1, 0].into_iter().enumerate() {
                    if ijk[d] > 0 {
                        let w = v - stride[d];
                        faces[n] = face(w, v, w);
                    }
                }
                for d in 0..3 {
                    if ijk[d] + 1 < grid.dims[d] {
                        let w = v + stride[d];
                        faces[3 + d] = face(v, w, w);
                    }
                }
                let mut sum = 0.0;
                for (d, link) in faces.iter().flatten() {
                    if !link {
                        sum += d;
                    }
                }
                for (d, link) in faces.iter().flatten() {
                    if *link {
                        sum += d;
                    }
                }
                if sum > 0.0 {
                    let bound = DIFFUSION_SAFETY * coefficients.storage(tissue.tissue(v)) / sum;
                    if bound < least.0 {
                        least = (bound, v as u64);
                    }
                }
            }
            least
        })
        .reduce(
            || (f64::INFINITY, NO_VOXEL),
            |a, b| {
                if b.0 < a.0 || (b.0 == a.0 && b.1 < a.1) {
                    b
                } else {
                    a
                }
            },
        )
}

impl TransportPlan {
    /// The plan of the transport of `field` through `problem`, the problem of the field's phase
    /// (the blood's, or the bile's for a field of the bile phase), with its steady flows `flow`
    /// ([`crate::perfusion::solve`]), without a step yet: its diffusion bound
    /// ([`TransportPlan::bound_dt`]) is known, and [`TransportPlan::with_step`] sets the step a
    /// transport takes. Its last pass builds the order of the sweep from the pressures of `flow`
    /// ([`TransportPlan::order`]).
    ///
    /// The faces carry the flows of `flow` as it defines them (a tissue face's from its
    /// conductance and the pressures, an edge's and a root's), as do the well links (each
    /// `g (p_node - p_voxel)` from its conductance and the pressures, `PlanWells`), and none
    /// where the field is not advected. A tissue face (and an arterial or portal bead link)
    /// diffuses with the conductance `d * phi * A / h * hmean(tissue)` for the field's diffusion
    /// coefficient `d` and porosity `phi` (of a field of the bile phase the bile's fraction
    /// `beta`), the face's area `A = h^2` and the voxel size `h`; the edges and the wells do not
    /// diffuse. The inflow concentration of each boundary is the table of its tag and the field
    /// in `options.inflow`, else the field's `dirichlet` boundary on the tag, else 0 (a field of
    /// the bile phase has neither: nothing enters at `B_root`).
    ///
    /// Errors: [`VoxelError::Contract`] for a field the voxel transport does not take (a
    /// coefficient by map, a decay or a source, a flux boundary, a porosity outside `(0, 1]`) or
    /// of another phase than `problem`'s ([`PerfusionProblem::phase`]), an inflow table that is
    /// no table, a `flow` that is not the solution of `problem` (its arrays'
    /// lengths), wells beside beads or a node without storage; [`VoxelError::Capacity`] for more
    /// cells or faces than a 32-bit index holds; [`VoxelError::Cycle`] for a flow against the
    /// pressures of `flow` ([`SweepOrder`]).
    pub fn new(
        problem: &PerfusionProblem,
        flow: &PerfusionSolution,
        field: &FieldSpec,
        options: &VoxelOptions,
    ) -> Result<TransportPlan, VoxelError> {
        let coefficients = field_coefficients(problem, field)?;
        if field.advection {
            check_flow(problem, flow)?;
        }
        let boundaries = boundaries_of(problem, field, options)?;
        let first_root = boundaries.len() - problem.graph.roots.len();

        let (voxel_cell, tissue_cells) = cells_of_voxels(problem);
        let nodes = problem.graph.nodes.len();
        let cells = tissue_cells as u64 + nodes as u64;
        if cells >= u64::from(NONE) {
            return Err(VoxelError::Capacity {
                what: "transport cells".into(),
                count: cells,
                limit: u64::from(NONE),
                within: "a 32-bit index holds",
            });
        }
        let node_cell = |n: u32| (tissue_cells as u32) + n;
        let tissue = TissueCoefficients::of(problem, &coefficients);
        let storage = storages(problem, &voxel_cell, tissue_cells, &tissue)?;
        let source = match &flow.volume_source {
            Some(volume) if field.advection => {
                sources(problem, volume, &voxel_cell, tissue_cells, &tissue)
            }
            _ => Vec::new(),
        };

        let (mut faces, mut boundary_faces) =
            tissue_faces(problem, flow, field.advection, &voxel_cell, &tissue);
        let tissue_face_count = faces.len();
        faces.extend(edge_faces(problem, flow, field.advection, node_cell));
        if !problem.wells.is_empty() && !problem.bead_tag.is_empty() {
            return Err(invalid(
                "a problem with both wells and beads: the transport takes the one or the other"
                    .into(),
            ));
        }
        let wells = (!problem.wells.is_empty()).then(|| {
            let pressures = field
                .advection
                .then_some((&flow.node_pa[..], &flow.tissue_pa));
            PlanWells::new(
                problem.wells.clone(),
                &voxel_cell,
                tissue_cells,
                nodes,
                pressures,
            )
        });
        for (r, root) in problem.graph.roots.iter().enumerate() {
            boundary_faces.push(BoundaryFace {
                cell: node_cell(root.node),
                boundary: (first_root + r) as u32,
                flow: if field.advection {
                    flow.root_flow[r]
                } else {
                    0.0
                },
                diffusive: 0.0,
                outside: NO_VOXEL,
            });
        }
        let all = faces.len() as u64 + boundary_faces.len() as u64;
        if all >= u64::from(NONE) {
            return Err(VoxelError::Capacity {
                what: "transport faces".into(),
                count: all,
                limit: u64::from(NONE),
                within: "a 32-bit index holds",
            });
        }
        let (offsets, links) = links(cells as usize, &faces, &boundary_faces);
        let (bound, bound_voxel) = diffusion_bound(problem, &tissue);
        let mut plan = TransportPlan {
            voxel_cell,
            tissue_cells,
            dims: problem.grid.dims,
            fractions: problem.fractions.clone(),
            porosity: tissue.porosity,
            grid: problem.grid,
            storage,
            source_rate: if source.is_empty() {
                0.0
            } else {
                flow.volume_source.as_ref().map_or(0.0, |q| q.rate_per_s)
            },
            source,
            faces,
            tissue_faces: tissue_face_count,
            boundary_faces,
            boundaries,
            wells,
            node_tree: problem.graph.nodes.iter().map(|n| n.tree).collect(),
            offsets,
            links,
            continuity: Vec::new(),
            initial: field.initial,
            bound,
            bound_voxel,
            dt: f64::NAN,
            order: SweepOrder::empty(),
            apart: None,
            field: field.id.clone(),
        };
        plan.continuity = plan.net_outflows();
        // The order of a wavefront's cells, sorted once for the one chain and the trees apart.
        let spatial = super::order::Spatial::of(&plan)?;
        plan.order = SweepOrder::new(&plan, flow, &spatial)?;
        plan.apart = TreesApart::of_plan(&plan, &spatial);
        Ok(plan)
    }

    /// The plan with the step `dt` in s of the implicit sweep ([`crate::transport`]): first-order
    /// upwind backward Euler, solved exactly by one pass over the wavefronts of its order
    /// ([`TransportPlan::order`]), the diffusion explicit. Any step solves the advection; the
    /// diffusion bounds it ([`TransportPlan::bound_dt`]), and so does a sink its in-flow cannot
    /// carry ([`TransportPlan::source`]): a cell takes `S_c + dt q_out` with `q_out = q_in + Q_c`
    /// as the denominator of its step, which must stay above 0.
    ///
    /// Errors: [`VoxelError::Contract`] for a step that is not finite and positive, and for a
    /// step at which a tissue cell has `S_c + dt q_out <= 0`, naming the voxel of the first such
    /// cell, its in-flow and its source; [`VoxelError::Step`] for a step above the diffusion
    /// bound, naming the field, the bound and the voxel of its worst cell.
    pub fn with_step(mut self, dt: f64) -> Result<TransportPlan, VoxelError> {
        step_within(&self.field, dt, self.bound, self.bound_voxel, self.dims)?;
        self.sinks_within(dt)?;
        self.dt = dt;
        Ok(self)
    }

    /// Checks that each tissue cell's in-flow carries its sink at the step `dt` s: `S_c + dt
    /// (q_in + Q_c) > 0` with the sum of its in-flows `q_in` ([`TransportPlan::in_flows`]) and
    /// its source `Q_c`. A cell whose sink exceeds its in-flow (a stagnant voxel, or one of little
    /// flow where the perfusion's residual is the larger) has `q_out < 0` and steps exactly and
    /// positively below the step at which the denominator reaches 0.
    ///
    /// Errors: [`VoxelError::Contract`] naming the voxel of the first cell, in the order of the
    /// voxels, whose denominator is not above 0, its in-flow and its source.
    fn sinks_within(&self, dt: f64) -> Result<(), VoxelError> {
        if self.source.is_empty() {
            return Ok(());
        }
        let in_flows = self.in_flows();
        let short = |c: usize| {
            let room = self.storage[c] + dt * (in_flows[c] + self.source[c]);
            room <= 0.0 || room.is_nan()
        };
        let Some(c) = (0..self.tissue_cells).find(|&c| short(c)) else {
            return Ok(());
        };
        let voxel = (self.voxel_cell.iter())
            .position(|&cell| cell as usize == c)
            .expect("a tissue cell has a voxel");
        Err(sink_error(
            self.dims,
            voxel,
            in_flows[c],
            self.source[c],
            dt,
        ))
    }

    /// The longest step of the implicit sweep in s, at which the explicit diffusion of every cell
    /// stays stable and keeps the values within their neighbours': `DIFFUSION_SAFETY * min_c S_c
    /// / sum_f D_f` over the cells, with the storage `S_c` and the diffusive conductances of its
    /// tissue faces and bead links ([`TransportPlan::diffusive_conductances`]); infinite where
    /// nothing diffuses. In a partial tissue voxel the harmonic means of its faces' tissue
    /// fractions let `sum D / S` reach `12 d / h^2` for the diffusion coefficient `d` and the voxel
    /// size `h`, twice a full voxel's. It follows from the tissue fractions, the beads and the
    /// field alone, as [`check_step`] computes it before a plan is built.
    pub fn bound_dt(&self) -> f64 {
        self.bound
    }

    /// The Courant number of the step `dt` s, `dt max_c in_c / S_c` over the cells with the sum
    /// of the flows into each ([`TransportPlan::in_flows`]): how many times its own blood volume
    /// the fastest cell takes in during a step, which the implicit sweep allows at any value.
    pub fn courant(&self, dt: f64) -> f64 {
        let rate = (self.in_flows().par_iter().zip(&self.storage))
            .map(|(&q, &s)| q / s)
            .reduce(|| 0.0, f64::max);
        dt * rate
    }

    /// The sum of the flows into each cell in um^3/s over its faces, its well links and its
    /// boundary faces, each in the order of the cell's row, a node's links of each of its wells
    /// in the shape of every ball sum ([`crate::wells::ball_sum`]).
    pub fn in_flows(&self) -> Vec<f64> {
        let n_faces = self.faces.len();
        (0..self.cells())
            .into_par_iter()
            .map_init(BallSum::default, |scratch, c| {
                let mut q_in = 0.0;
                let (faces, bounds) = self.row(c);
                for &f in faces {
                    let face = &self.faces[f as usize];
                    if face.down as usize == c && face.flow > 0.0 {
                        q_in += face.flow;
                    }
                }
                match &self.wells {
                    Some(wells) if c >= self.tissue_cells => {
                        for &w in wells.wells_of_node(c - self.tissue_cells) {
                            let w = w as usize;
                            scratch.start(wells.box_rows(w));
                            wells.of_well_in_segments(w, &self.fractions, |row, segment, link| {
                                if link.q < 0.0 {
                                    scratch.add(row, segment, link.flow());
                                }
                            });
                            q_in += scratch.finish();
                        }
                    }
                    _ => self.well_links_of(c, |link, _| {
                        if link.q > 0.0 {
                            q_in += link.flow();
                        }
                    }),
                }
                for &f in bounds {
                    q_in += self.boundary_faces[f as usize - n_faces].flow.max(0.0);
                }
                q_in
            })
            .collect()
    }

    /// The sum of the diffusive conductances of each cell in um^3/s over its tissue faces and
    /// its arterial and portal bead links, in the order of the cell's row (0 for a node: the
    /// edges, the wells and the roots do not diffuse).
    pub fn diffusive_conductances(&self) -> Vec<f64> {
        let n_faces = self.faces.len();
        (0..self.cells())
            .into_par_iter()
            .map(|c| {
                let mut sum = 0.0;
                let (faces, bounds) = self.row(c);
                for &f in faces {
                    sum += self.faces[f as usize].diffusive;
                }
                for &f in bounds {
                    sum += self.boundary_faces[f as usize - n_faces].diffusive;
                }
                sum
            })
            .collect()
    }

    /// The flows into each cell above 0 in um^3/s, each with the cell or the boundary it comes
    /// from, in the order of the cell's row, as the device's flows have them
    /// ([`crate::transport::FlowsView::in_flows`]): a tissue cell's tissue faces towards -z, -y,
    /// -x, +x, +y, +z, its well links, its bead links; a node's edges, its wells' links, its
    /// roots.
    pub fn upwind_flows(&self) -> Vec<Vec<(Upwind, f64)>> {
        self.upwind_flows_in(Precision::Double)
    }

    /// [`TransportPlan::upwind_flows`] as a device's flows in `precision` have them: in single
    /// each flow rounded to float, the well links' flows those of single precision
    /// (`wells.cuh`'s `link_flow_single`, in float from the pressures as pairs of floats).
    pub fn upwind_flows_in(&self, precision: Precision) -> Vec<Vec<(Upwind, f64)>> {
        let n_faces = self.faces.len();
        let single = precision == Precision::Single;
        let held = |q: f64| if single { f64::from(q as f32) } else { q };
        (0..self.cells())
            .into_par_iter()
            .map(|c| {
                let mut into = Vec::new();
                let (faces, bounds) = self.row(c);
                for &f in faces {
                    let face = &self.faces[f as usize];
                    if face.down as usize == c && face.flow > 0.0 {
                        into.push((Upwind::Cell(face.up), held(face.flow)));
                    }
                }
                let mut link = |link: WellLink, node: bool| {
                    if (node && link.q < 0.0) || (!node && link.q > 0.0) {
                        let flow = held(link.flow());
                        into.push((Upwind::Cell(self.other_cell(&link, node)), flow));
                    }
                };
                match (&self.wells, single) {
                    (Some(wells), true) => wells.of_cell_single(c, &self.fractions, &mut link),
                    _ => self.well_links_of(c, &mut link),
                }
                for &f in bounds {
                    let face = &self.boundary_faces[f as usize - n_faces];
                    if face.flow > 0.0 {
                        into.push((Upwind::Boundary(face.boundary), held(face.flow)));
                    }
                }
                into
            })
            .collect()
    }

    /// The continuity residual of each cell as a device's flows in `precision` hold it: in double
    /// [`TransportPlan::continuity`]; in single summed from the flows as single precision holds
    /// them and rounded to float, as a device's build in single precision sums them.
    pub fn continuity_in(&self, precision: Precision) -> Vec<f64> {
        match precision {
            Precision::Double => self.continuity.clone(),
            Precision::Single => (self.net_outflows_single().into_iter())
                .map(f64::from)
                .collect(),
        }
    }

    /// The number of the links into each node whose balls flow into it (a link of its wells
    /// whose flow runs into it), per segment of its wells' boxes' rows
    /// ([`crate::wells::segments`]), as the device's flows have them
    /// ([`crate::transport::FlowsView::segment_links`]): its wells in their order, each box's
    /// segments row after row, each row's left to right; none for another cell.
    pub fn ball_segment_links(&self) -> Vec<Vec<u32>> {
        self.ball_segment_links_in(Precision::Double)
    }

    /// [`TransportPlan::ball_segment_links`] as a device's flows in `precision` have them: in
    /// single of the well links' flows of single precision.
    pub fn ball_segment_links_in(&self, precision: Precision) -> Vec<Vec<u32>> {
        let Some(wells) = &self.wells else {
            return vec![Vec::new(); self.cells()];
        };
        (0..self.cells())
            .into_par_iter()
            .map(|c| {
                let mut counts = Vec::new();
                if c < self.tissue_cells {
                    return counts;
                }
                for &w in wells.wells_of_node(c - self.tissue_cells) {
                    let w = w as usize;
                    let well = &wells.wells.wells()[w];
                    let first = counts.len();
                    let per_row = (well.box_segments() as usize) / wells.box_rows(w);
                    let leftmost = well.origin[0] as usize / crate::partition::ALIGN;
                    counts.resize(first + well.box_segments() as usize, 0);
                    let mut count = |row: usize, segment: usize, link: WellLink| {
                        if link.q < 0.0 {
                            counts[first + row * per_row + segment - leftmost] += 1;
                        }
                    };
                    if precision == Precision::Single {
                        wells.of_well_in_segments_single(w, &self.fractions, &mut count);
                    } else {
                        wells.of_well_in_segments(w, &self.fractions, &mut count);
                    }
                }
                if counts.iter().all(|&n| n == 0) {
                    counts.clear();
                }
                counts
            })
            .collect()
    }

    /// The order of the implicit sweep: the cells in the wavefronts of the upwind graph of the
    /// plan's flows, which [`TransportPlan::new`] builds.
    pub fn order(&self) -> &SweepOrder {
        &self.order
    }

    /// The order of the implicit sweep with the trees apart from the tissue, which the CPU's
    /// sweep takes ([`crate::transport::Transport::sweep_order`]): `None` where a flow runs
    /// against it (a tissue cell draining into a node of an inflow tree, a node of a draining
    /// tree feeding a tissue cell), and the sweep keeps the trees in the chain
    /// ([`TransportPlan::order`]).
    pub fn trees_apart(&self) -> Option<&TreesApart> {
        self.apart.as_ref()
    }

    /// The step in s of the sweep ([`TransportPlan::with_step`]); NaN before it is set.
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// The number of cells: the tissue cells, then the nodes.
    pub fn cells(&self) -> usize {
        self.storage.len()
    }

    /// The sizes of the plan ([`PlanSizes::of`] of its problem, with its source where it has
    /// one).
    pub fn sizes(&self) -> PlanSizes {
        let count = |n: usize| n as u64;
        let nodes = self.cells() - self.tissue_cells;
        let (well_links, wells) = match &self.wells {
            Some(w) => (w.wells.links_total(&self.fractions), w.wells.sizes()),
            None => (0, WellSizes::default()),
        };
        PlanSizes {
            voxels: count(self.voxel_cell.len()),
            dims: self.dims,
            cells: count(self.cells()),
            nodes: count(nodes),
            faces: count(self.faces.len()),
            edges: count(self.faces.len() - self.tissue_faces),
            boundary_faces: count(self.boundary_faces.len()),
            boundaries: count(self.boundaries.len()),
            well_links,
            wells,
            source: !self.source.is_empty(),
            // The beads' boundaries come first where the problem has beads (`boundaries_of`).
            beads: (self.boundaries.first())
                .is_some_and(|b| VoxelTerminals::Beads.tags().contains(&b.tag.as_str())),
        }
    }

    /// The faces of the cell `c` before its well links (its tissue faces and edges) and after
    /// them (its boundary faces), each an index as in [`TransportPlan::links`].
    pub(crate) fn row(&self, c: usize) -> (&[u32], &[u32]) {
        let row = &self.links[self.offsets[c]..self.offsets[c + 1]];
        let n_faces = self.faces.len() as u32;
        row.split_at(row.partition_point(|&f| f < n_faces))
    }

    /// Calls `f` with each well link of the cell `c` in the order of its row, and whether the
    /// cell is its node; none without wells.
    pub(crate) fn well_links_of(&self, c: usize, f: impl FnMut(WellLink, bool)) {
        if let Some(wells) = &self.wells {
            wells.of_cell(c, &self.fractions, f);
        }
    }

    /// The cell at the other end of the well link `link` of a cell that is its node (`node`) or
    /// its voxel.
    pub(crate) fn other_cell(&self, link: &WellLink, node: bool) -> u32 {
        if node {
            self.voxel_cell[link.voxel as usize]
        } else {
            self.tissue_cells as u32 + link.node
        }
    }

    /// The id of the field.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// The number of tissue cells, the first [`TransportPlan::cells`].
    pub fn tissue_cells(&self) -> usize {
        self.tissue_cells
    }

    /// The tree of the node `n` (the cell `tissue_cells + n`).
    ///
    /// # Panics
    ///
    /// Where `n` is no node of the plan.
    pub fn node_tree(&self, n: usize) -> TreeId {
        self.node_tree[n]
    }

    /// The cell of voxel `voxel` (its linear index, [`crate::Grid::index`]), `None` for a voxel
    /// outside the blood compartment: a bead voxel or a voxel without tissue.
    pub fn cell_of_voxel(&self, voxel: usize) -> Option<usize> {
        let cell = *self.voxel_cell.get(voxel)?;
        (cell != NONE).then_some(cell as usize)
    }

    /// The boundary faces in the order their totals sum them in: the bead links by their keys
    /// ([`bead_link_key`]: the global voxel of the face's cell, then the direction to the bead),
    /// then the roots by their index. The order depends on the grid alone, not on how a
    /// partition cuts it.
    pub(crate) fn boundary_order(&self) -> Vec<u32> {
        boundary_order(&self.bead_link_keys(), self.boundary_faces.len())
    }

    /// The key of each bead link, the first boundary faces ([`bead_link_key`]).
    pub(crate) fn bead_link_keys(&self) -> Vec<u64> {
        let links = (self.boundary_faces.iter())
            .take_while(|face| face.outside != NO_VOXEL)
            .count();
        (self.boundary_faces[..links].par_iter())
            .map(|face| self.bead_link_key(face))
            .collect()
    }

    /// The key of the bead link `face` ([`bead_link_key`]), from its cell and its bead voxel.
    fn bead_link_key(&self, face: &BoundaryFace) -> u64 {
        let dims = self.dims;
        let bead = face.outside as usize;
        let ijk = self.grid.ijk(bead);
        let stride = [1, dims[0], dims[0] * dims[1]];
        for (d, &step) in stride.iter().enumerate() {
            // The cell below the bead along axis `d`: the bead lies towards `+d` of it.
            if ijk[d] > 0 && self.voxel_cell[bead - step] == face.cell {
                return bead_link_key((bead - step) as u64, 3 + d as u64);
            }
            if ijk[d] + 1 < dims[d] && self.voxel_cell[bead + step] == face.cell {
                return bead_link_key((bead + step) as u64, 2 - d as u64);
            }
        }
        unreachable!("a bead link's cell lies beside its bead")
    }

    /// The storage of each cell in um^3: a tissue voxel's blood volume `phi * tissue * h^3`, a
    /// node's lumen volume.
    pub fn storage(&self) -> &[f64] {
        &self.storage
    }

    /// The boundaries, in the order of [`crate::transport::BoundaryTotals`]: the beads of the
    /// tags `A_terminal`, `P_terminal` and `V_terminal` where the problem has beads, then the
    /// roots of the trees in their order.
    pub fn boundaries(&self) -> &[Boundary] {
        &self.boundaries
    }

    /// The volume source of each tissue cell in um^3/s, of the perfusion's
    /// ([`PerfusionSolution::volume_source`], [`VolumeSource::at`]): the volume its out-flows
    /// carry beyond its in-flows, positive where agent-free water enters the cell and negative
    /// where it leaves it. Empty where the perfusion has none or the field is not advected; the
    /// nodes have none.
    pub fn source(&self) -> &[f64] {
        &self.source
    }

    /// The continuity residual of each cell in um^3/s: its net volumetric outflow, the flows
    /// out of it less the flows into it over its faces and boundary faces, less its volume source
    /// ([`TransportPlan::source`]). It would be 0 for steady flows that carry the source exactly;
    /// the perfusion's flows do so per cell only to its residual and their rounding. The
    /// transport compensates it ([`crate::transport`]).
    pub fn continuity(&self) -> &[f64] {
        &self.continuity
    }

    /// The largest continuity residual of a cell relative to its storage, `max_c
    /// |continuity_c| / S_c` in 1/s: the rate at which a constant field would drift without the
    /// compensation, and the rate at which the compensation changes the amount at most.
    pub fn continuity_rate(&self) -> f64 {
        (self.continuity.iter().zip(&self.storage))
            .map(|(d, s)| (d / s).abs())
            .fold(0.0, f64::max)
    }

    /// The net volumetric outflow of each cell less its volume source
    /// ([`TransportPlan::continuity`]), a sum over its faces in the order of its row: the
    /// negative of the net inflow the update sums, so that a constant field's fluxes and its
    /// compensation cancel to rounding where nothing enters or leaves but the flows.
    fn net_outflows(&self) -> Vec<f64> {
        self.net_outflows_of(|q| q)
    }

    /// The net volumetric outflow of each cell of the flows `held(q)` of its faces (the flows
    /// as a device holds them: the plan's in double, each rounded to float in single), summed
    /// in double in the order of each cell's row, a node's links of each of its wells in the
    /// shape of every ball sum ([`crate::wells::ball_sum`]), less the cell's volume source
    /// `held(Q_c)` ([`TransportPlan::source`]) where the plan has one: the one definition of the
    /// continuity residual (R19) of every device, so a constant field stays constant to the
    /// sums' rounding with the flows the device steps with.
    pub(crate) fn net_outflows_of(&self, held: impl Fn(f64) -> f64 + Sync) -> Vec<f64> {
        let n_faces = self.faces.len();
        (0..self.cells())
            .into_par_iter()
            .map_init(BallSum::default, |scratch, c| {
                let mut inflow = 0.0;
                let (faces, bounds) = self.row(c);
                for &f in faces {
                    let face = &self.faces[f as usize];
                    inflow += if face.down as usize == c {
                        held(face.flow)
                    } else {
                        -held(face.flow)
                    };
                }
                match &self.wells {
                    Some(wells) if c >= self.tissue_cells => {
                        for &w in wells.wells_of_node(c - self.tissue_cells) {
                            let w = w as usize;
                            scratch.start(wells.box_rows(w));
                            wells.of_well_in_segments(w, &self.fractions, |row, segment, link| {
                                scratch.add(row, segment, link.flux_into(true, held(link.flow())));
                            });
                            inflow += scratch.finish();
                        }
                    }
                    _ => self.well_links_of(c, |link, node| {
                        inflow += link.flux_into(node, held(link.flow()))
                    }),
                }
                for &f in bounds {
                    inflow += held(self.boundary_faces[f as usize - n_faces].flow);
                }
                match self.source.get(c) {
                    Some(&source) => -inflow - held(source),
                    None => -inflow,
                }
            })
            .collect()
    }
}

/// The refusal of the step `dt` s at which the tissue cell of the voxel `voxel` of a grid of
/// `dims` voxels, of the in-flow `q_in` and the volume source `source` in um^3/s, has `S_c + dt
/// (q_in + Q_c) <= 0` ([`TransportPlan::with_step`]): the one message of the CPU and of a device
/// ([`super::Transport::on_device`]).
pub(crate) fn sink_error(
    dims: [usize; 3],
    voxel: usize,
    q_in: f64,
    source: f64,
    dt: f64,
) -> VoxelError {
    invalid(format!(
        "the cell of voxel {:?}: its in-flow {q_in} um^3/s cannot carry its sink {source} um^3/s \
         at the step {dt} s",
        crate::grid::ijk(dims, voxel),
    ))
}

/// Checks that `flow` has the arrays of the solution of `problem`, the bits of its volume
/// source's voxels among them (a word per 64 voxels).
fn check_flow(problem: &PerfusionProblem, flow: &PerfusionSolution) -> Result<(), VoxelError> {
    let n = problem.grid.len();
    let bits = (flow.volume_source.as_ref()).and_then(|source| source.voxels.as_ref());
    if let Some(bits) = bits
        && bits.len() != n.div_ceil(64)
    {
        return Err(invalid(format!(
            "the volume source of the perfusion has bits for {} voxels in its words of 64, the \
             problem's {n} voxels need {} words",
            64 * bits.len(),
            n.div_ceil(64)
        )));
    }
    let wells = problem.wells.is_empty()
        || (flow.tissue_pa.len() == n && flow.node_pa.len() == problem.graph.nodes.len());
    let alike = flow.face_flux.iter().all(|q| q.len() == n)
        && flow.edge_flow.len() == problem.graph.edges.len()
        && flow.root_flow.len() == problem.graph.roots.len()
        && wells;
    if alike {
        Ok(())
    } else {
        Err(invalid(
            "the perfusion solution is not that of the transport's problem: the lengths of its \
             face fluxes, edge or root flows, or of the pressures of the wells' voxels and nodes, \
             differ from the problem's voxels, edges, roots or nodes"
                .into(),
        ))
    }
}

/// Whether the voxel `v` of `problem` is a cell: free, some tissue and no bead.
pub(crate) fn free(problem: &PerfusionProblem, v: usize) -> bool {
    problem.fractions.tissue(v) > 0.0 && problem.bead_tag.get(v).is_none_or(|&t| t == 0)
}

/// The cell of each voxel of `problem` ([`NONE`] for a bead voxel or a voxel without tissue)
/// and the number of tissue cells, counted one layer of voxels at a time on the threads of the
/// rayon pool.
pub(crate) fn cells_of_voxels(problem: &PerfusionProblem) -> (Vec<u32>, usize) {
    let grid = &problem.grid;
    let layer = grid.dims[0] * grid.dims[1];
    let free = |v: usize| free(problem, v);
    let counts: Vec<usize> = (0..grid.dims[2])
        .into_par_iter()
        .map(|k| (k * layer..(k + 1) * layer).filter(|&v| free(v)).count())
        .collect();
    let mut starts = Vec::with_capacity(counts.len());
    let mut total = 0;
    for count in counts {
        starts.push(total);
        total += count;
    }
    let mut voxel_cell = vec![NONE; grid.len()];
    if layer > 0 {
        (voxel_cell.par_chunks_mut(layer).zip(starts))
            .enumerate()
            .for_each(|(k, (out, start))| {
                let mut next = start as u32;
                for (n, cell) in out.iter_mut().enumerate() {
                    if free(n + layer * k) {
                        *cell = next;
                        next += 1;
                    }
                }
            });
    }
    (voxel_cell, total)
}

/// The storage of each cell: `porosity * tissue * h^3` of each tissue cell
/// ([`TissueCoefficients::storage`]), then each node's lumen volume. Errors for a node without a
/// finite positive volume.
fn storages(
    problem: &PerfusionProblem,
    voxel_cell: &[u32],
    tissue_cells: usize,
    coefficients: &TissueCoefficients,
) -> Result<Vec<f64>, VoxelError> {
    let tissue = &problem.fractions;
    let mut storage = vec![0.0; tissue_cells];
    for (v, &cell) in voxel_cell.iter().enumerate() {
        if cell != NONE {
            storage[cell as usize] = coefficients.storage(tissue.tissue(v));
        }
    }
    for (n, node) in problem.graph.nodes.iter().enumerate() {
        let s = node.volume_um3;
        if !(s.is_finite() && s > 0.0) {
            return Err(invalid(format!(
                "the vessel node {n} of tree {} has the lumen volume {s} um^3: a cell of the \
                 transport needs a finite volume > 0",
                node.tree.letter()
            )));
        }
        storage.push(s);
    }
    Ok(storage)
}

/// The volume source of each tissue cell in um^3/s: `volume` at the cell's voxel with its tissue
/// fraction and the voxel's volume ([`VolumeSource::at`]).
fn sources(
    problem: &PerfusionProblem,
    volume: &VolumeSource,
    voxel_cell: &[u32],
    tissue_cells: usize,
    coefficients: &TissueCoefficients,
) -> Vec<f64> {
    let mut source = vec![0.0; tissue_cells];
    for (v, &cell) in voxel_cell.iter().enumerate() {
        if cell != NONE {
            let tissue = problem.fractions.tissue(v);
            source[cell as usize] = volume.at(v, tissue, coefficients.volume);
        }
    }
    source
}

/// The face of `kind` between the cells `a` and `b` with the flow `q` from `a` to `b`, oriented
/// with it (from `a` where nothing flows).
fn oriented(kind: FaceKind, (a, b): (u32, u32), q: f64, diffusive: f64) -> Face {
    let (up, down, flow) = if q > 0.0 {
        (a, b, q)
    } else if q < 0.0 {
        (b, a, -q)
    } else {
        (a, b, 0.0)
    };
    Face {
        up,
        down,
        flow,
        diffusive,
        kind,
    }
}

/// The tissue faces between two cells and the bead links of `problem`, in the order of the
/// voxel below each face and then of its axis, one layer of voxels at a time on the threads of
/// the rayon pool.
fn tissue_faces(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    advection: bool,
    voxel_cell: &[u32],
    coefficients: &TissueCoefficients,
) -> (Vec<Face>, Vec<BoundaryFace>) {
    let grid = &problem.grid;
    let [nx, ny, nz] = grid.dims;
    let layer = nx * ny;
    let stride = [1, nx, layer];
    let tissue = &problem.fractions;
    let bead = |v: usize| problem.bead_tag.get(v).copied().unwrap_or(0);
    let layers: Vec<(Vec<Face>, Vec<BoundaryFace>)> = (0..nz)
        .into_par_iter()
        .map(|k| {
            let (mut faces, mut links) = (Vec::new(), Vec::new());
            for v in k * layer..(k + 1) * layer {
                let ijk = grid.ijk(v);
                for d in 0..3 {
                    if ijk[d] + 1 == grid.dims[d] {
                        continue;
                    }
                    let w = v + stride[d];
                    let q = if advection { flow.face_flux[d][v] } else { 0.0 };
                    let (cv, cw) = (voxel_cell[v], voxel_cell[w]);
                    if cv != NONE && cw != NONE {
                        let diffusive = coefficients.diffusive(tissue.tissue(v), tissue.tissue(w));
                        faces.push(oriented(FaceKind::tissue(d), (cv, cw), q, diffusive));
                        continue;
                    }
                    // A bead link: a bead voxel beside a cell, the flow into the cell.
                    let (cell, tag, into, outside) = match (cv, cw) {
                        (NONE, NONE) => continue,
                        (NONE, cw) => (cw, bead(v), q, v),
                        (cv, _) => (cv, bead(w), -q, w),
                    };
                    if tag == 0 {
                        // A cell beside a voxel without tissue: a closed face.
                        continue;
                    }
                    // A venous bead is an outflow: no diffusion, as the finite elements'
                    // natural condition there.
                    let diffusive = if tag == VENOUS_BEAD {
                        0.0
                    } else {
                        coefficients.diffusive(tissue.tissue(v), tissue.tissue(w))
                    };
                    links.push(BoundaryFace {
                        cell,
                        boundary: bead_boundary(tag),
                        flow: into,
                        diffusive,
                        outside: outside as u64,
                    });
                }
            }
            (faces, links)
        })
        .collect();
    let mut faces = Vec::new();
    let mut links = Vec::new();
    for (f, l) in layers {
        faces.extend(f);
        links.extend(l);
    }
    (faces, links)
}

/// The faces of the edges of the graph, in their order.
fn edge_faces(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    advection: bool,
    node_cell: impl Fn(u32) -> u32,
) -> Vec<Face> {
    (problem.graph.edges.iter().enumerate())
        .map(|(e, edge)| {
            let q = if advection { flow.edge_flow[e] } else { 0.0 };
            let cells = (node_cell(edge.a), node_cell(edge.b));
            oriented(FaceKind::Edge, cells, q, 0.0)
        })
        .collect()
}

/// The faces of each of `cells` cells in compressed rows: the faces in their order, then the
/// boundary faces (`faces.len() + b`).
fn links(cells: usize, faces: &[Face], boundary_faces: &[BoundaryFace]) -> (Vec<usize>, Vec<u32>) {
    let mut offsets = vec![0usize; cells + 1];
    for face in faces {
        offsets[face.up as usize + 1] += 1;
        offsets[face.down as usize + 1] += 1;
    }
    for face in boundary_faces {
        offsets[face.cell as usize + 1] += 1;
    }
    for c in 0..cells {
        offsets[c + 1] += offsets[c];
    }
    let mut next = offsets.clone();
    let mut links = vec![0u32; offsets[cells]];
    let mut put = |cell: u32, f: usize| {
        links[next[cell as usize]] = f as u32;
        next[cell as usize] += 1;
    };
    for (f, face) in faces.iter().enumerate() {
        put(face.up, f);
        put(face.down, f);
    }
    for (b, face) in boundary_faces.iter().enumerate() {
        put(face.cell, faces.len() + b);
    }
    (offsets, links)
}

#[cfg(test)]
pub(crate) mod tests {
    use contracts::{FieldSpec, Phase, VoxelOptions};

    use super::*;
    use std::sync::Arc;

    use crate::{Edge, Fractions, Grid, Node, Root, VesselGraph, Wells};

    /// A block of 4 x 3 x 3 tissue voxels of 100 um with flows along every axis of either sign
    /// and of magnitudes over five decades (none at the box's upper faces), some 0, without
    /// vessels: its cells span several wavefronts, its faces every orientation. Each flow runs down
    /// the pressures, which take 13 values over the voxels, and none runs between two voxels of
    /// one pressure.
    pub(crate) fn block() -> (PerfusionProblem, PerfusionSolution) {
        let grid = Grid::new([[0.0; 3], [400.0, 300.0, 300.0]], 100.0).unwrap();
        let n = grid.len();
        let [nx, ny, _] = grid.dims;
        let stride = [1, nx, nx * ny];
        let pressure = |v: usize| ((v * 7919) % 13) as f64;
        let flux = |d: usize| -> Vec<f64> {
            (0..n)
                .map(|v| {
                    let ijk = grid.ijk(v);
                    if ijk[d] + 1 == grid.dims[d] {
                        return 0.0;
                    }
                    let k = (v * 7 + d * 3) % 11;
                    let drop = pressure(v) - pressure(v + stride[d]);
                    if k == 5 || drop == 0.0 {
                        0.0
                    } else {
                        drop.signum() * 10f64.powi((k % 6) as i32)
                    }
                })
                .collect()
        };
        let problem = PerfusionProblem {
            grid,
            face_g: std::array::from_fn(|_| vec![0.0; n]),
            bead_pa: [f64::NAN; 4],
            bead_tag: Vec::new(),
            wells: Arc::new(Wells::default()),
            graph: VesselGraph {
                nodes: Vec::new(),
                edges: Vec::new(),
                roots: Vec::new(),
                terminals: Vec::new(),
            },
            root_pa: Vec::new(),
            fractions: Fractions::new(&grid, &[], &[], false),
            phase: Phase::Blood,
            volume_source: None,
            bile: None,
        };
        let flow = PerfusionSolution {
            tissue_pa: (0..n).map(pressure).collect(),
            node_pa: Vec::new(),
            face_flux: [flux(0), flux(1), flux(2)],
            edge_flow: Vec::new(),
            bead_flow: Vec::new(),
            root_flow: Vec::new(),
            terminal_flow: Vec::new(),
            iterations: 0,
            residual: 0.0,
            imbalance: 0.0,
            imbalance_tolerance: 0.0,
            volume_source: None,
            well_links: None,
        };
        (problem, flow)
    }

    /// A line of 5 tissue voxels of 100 um along x and a tree of 5 nodes over them: a root on
    /// node 0, the chain 0-1-2, the bifurcation of node 2 into the terminal nodes 3 and 4, each
    /// with a well to one voxel (a ball of 30 um at the voxel's centre, which holds 8 of its
    /// samples and no other voxel's, of the conductance 1); the flows `x` along the 4 tissue faces
    /// (positive towards +x), `e` along the 4 edges (positive from `a` to `b`) and the wells
    /// (`e`): the voxel `v` at [`voxel_pa`]`(x, v)` Pa, a little pressure falling along the flows
    /// `x`, the nodes 0 to 2 at `4 e`, `3 e` and `2 e` Pa and the wells' nodes `e` Pa above their
    /// voxels, every flow running down the pressures.
    pub(crate) fn plan(x: f64, e: f64) -> TransportPlan {
        let grid = Grid::new([[0.0; 3], [500.0, 100.0, 100.0]], 100.0).unwrap();
        let node = |voxel: u64| Node {
            tree: TreeId::A,
            voxel: Some(voxel),
            centre_um: [0.0; 3],
            start_um: [0.0; 3],
            end_um: [0.0; 3],
            length_um: 10.0,
            radius_um: 5.0,
            volume_um3: 1000.0,
        };
        let edge = |a: u32, b: u32| Edge {
            a,
            b,
            conductance: 1.0,
        };
        let graph = VesselGraph {
            nodes: (0..5).map(node).collect(),
            edges: vec![edge(0, 1), edge(1, 2), edge(2, 3), edge(2, 4)],
            roots: vec![Root {
                tree: TreeId::A,
                node: 0,
                pressure_pa: Some(0.0),
                conductance: 1.0,
            }],
            terminals: Vec::new(),
        };
        let n = grid.len();
        let fractions = Fractions::new(&grid, &[], &[], false);
        let centre = |v: usize| grid.centre_um(grid.ijk(v));
        let balls = [(3, centre(3), 1.0), (4, centre(4), 1.0)];
        let wells = Wells::of_balls(&grid, &fractions, 30.0, &balls);
        let problem = PerfusionProblem {
            grid,
            face_g: std::array::from_fn(|_| vec![0.0; n]),
            bead_pa: [f64::NAN; 4],
            bead_tag: Vec::new(),
            wells: Arc::new(wells),
            graph,
            root_pa: vec![0.0],
            fractions,
            phase: Phase::Blood,
            volume_source: None,
            bile: None,
        };
        let mut face_x = vec![x; n];
        face_x[n - 1] = 0.0;
        let flow = PerfusionSolution {
            tissue_pa: (0..n).map(|v| voxel_pa(x, v)).collect(),
            node_pa: vec![
                4.0 * e,
                3.0 * e,
                2.0 * e,
                e + voxel_pa(x, 3),
                e + voxel_pa(x, 4),
            ],
            face_flux: [face_x, vec![0.0; n], vec![0.0; n]],
            edge_flow: vec![e; 4],
            bead_flow: Vec::new(),
            root_flow: vec![e],
            terminal_flow: vec![e; 2],
            iterations: 0,
            residual: 0.0,
            imbalance: 0.0,
            imbalance_tolerance: 0.0,
            volume_source: None,
            well_links: None,
        };
        let field: FieldSpec = serde_json::from_str(
            r#"{"id": "u", "diffusion": 0.0, "porosity": 0.5, "advection": true}"#,
        )
        .unwrap();
        TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()).unwrap()
    }

    /// The pressure in Pa of the voxel `v` of [`plan`] with the flows `x` along its line,
    /// `-x v / 1024`: for `x` and `e` of [`plan`] of `+-1` and 1000, `e + voxel_pa(x, v)` and
    /// `voxel_pa(x, v)` differ by `e` exactly.
    fn voxel_pa(x: f64, v: usize) -> f64 {
        -x * v as f64 / 1024.0
    }

    /// The `(up, down)` of each face of `plan`.
    fn faces(plan: &TransportPlan) -> Vec<(u32, u32)> {
        (plan.faces.iter()).map(|f| (f.up, f.down)).collect()
    }

    #[test]
    fn a_tissue_face_is_oriented_with_its_flow_either_way() {
        // Towards +x the face between voxels k and k + 1 runs from k, towards -x from k + 1.
        let along = faces(&plan(1.0, 1.0));
        assert_eq!(&along[..4], [(0, 1), (1, 2), (2, 3), (3, 4)]);
        let against = faces(&plan(-1.0, 1.0));
        assert_eq!(&against[..4], [(1, 0), (2, 1), (3, 2), (4, 3)]);
    }

    #[test]
    fn an_edge_is_oriented_with_its_flow_and_a_well_links_its_node_and_voxel() {
        // The nodes are the cells 5 to 9: from the root down the chain 0-1-2 and its branches
        // 2-3 and 2-4, or towards the root.
        let down = faces(&plan(1.0, 1.0));
        assert_eq!(&down[4..8], [(5, 6), (6, 7), (7, 8), (7, 9)]);
        let up = faces(&plan(1.0, -1.0));
        assert_eq!(&up[4..8], [(6, 5), (7, 6), (8, 7), (9, 7)]);
        // The well links are no faces of the plan: each terminal node's to its voxel, with the
        // flow from the node (`e`, whose sign orients it) and a cell at each end.
        assert_eq!(down.len(), 8);
        for (e, node_up) in [(1.0, true), (-1.0, false)] {
            let plan = plan(1.0, e);
            for (node, voxel) in [(8, 3), (9, 4)] {
                let mut links = Vec::new();
                plan.well_links_of(node, |link, at_node| links.push((link, at_node)));
                assert_eq!(links.len(), 1);
                let (link, at_node) = links[0];
                assert!(at_node);
                assert_eq!((link.q, link.flow(), link.node_up()), (e, 1.0, node_up));
                assert_eq!(plan.other_cell(&link, true) as usize, voxel);
                let mut back = Vec::new();
                plan.well_links_of(voxel, |link, at_node| back.push((link, at_node)));
                assert_eq!(back, [(link, false)]);
            }
        }
        // The root is a boundary face of node 0.
        let root = plan(1.0, 1.0).boundary_faces;
        assert_eq!((root.len(), root[0].cell, root[0].flow), (1, 5, 1.0));
    }

    #[test]
    fn the_bead_links_sum_in_the_order_of_their_cells_voxels_then_directions() {
        // An arterial bead inside the block beside six cells, below and above it along every
        // axis, and a venous bead at its last corner beside three: the plan lists the links by
        // their lower voxels, the totals sum them by their cells' voxels, then by the direction
        // to the bead in the order of a row (-z, -y, -x, +x, +y, +z).
        let (mut problem, flow) = block();
        let n = problem.grid.len();
        let [nx, ny, _] = problem.grid.dims;
        let mut tags = vec![0; n];
        tags[1 + nx * (1 + ny)] = crate::problem::ARTERIAL_BEAD;
        tags[n - 1] = crate::problem::VENOUS_BEAD;
        problem.bead_tag = tags;
        let field: FieldSpec = serde_json::from_str(
            r#"{"id": "u", "diffusion": 0.0, "porosity": 0.5, "advection": false}"#,
        )
        .unwrap();
        let plan = TransportPlan::new(&problem, &flow, &field, &VoxelOptions::default()).unwrap();
        let faces = &plan.boundary_faces;
        assert_eq!(faces.len(), 9);
        let steps = [
            -((nx * ny) as i64),
            -(nx as i64),
            -1,
            1,
            nx as i64,
            (nx * ny) as i64,
        ];
        let voxel_of = |cell: u32| plan.voxel_cell.iter().position(|&c| c == cell).unwrap();
        let keys: Vec<(usize, usize)> = (plan.boundary_order().iter())
            .map(|&f| {
                let face = &faces[f as usize];
                let voxel = voxel_of(face.cell);
                let step = face.outside as i64 - voxel as i64;
                (voxel, steps.iter().position(|&s| s == step).unwrap())
            })
            .collect();
        assert!(keys.is_sorted(), "{keys:?}");
        let mut sorted = keys.clone();
        sorted.dedup();
        assert_eq!(sorted.len(), 9);
        // The plan's own order differs: it lists the arterial bead's link to its cell above it
        // along z (voxel 29) at the bead's voxel (17), before the venous bead's link to the cell
        // below it along z (voxel 23).
        let plain: Vec<u32> = (0..9).collect();
        assert_ne!(plan.boundary_order(), plain);
    }
}
