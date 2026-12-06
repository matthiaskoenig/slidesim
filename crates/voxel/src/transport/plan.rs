//! The finite volumes of the transport: its cells, their storages, the faces between them with
//! the perfusion's flows and the diffusive conductances, the boundary faces where blood enters
//! and leaves, and the step.
//!
//! The cells are the free tissue voxels (no bead, some tissue), whose storage is their blood
//! volume `phi * tissue * h^3`, and then the nodes of the graph, whose storage is their lumen
//! `volume_um3`. The faces are the tissue faces between two free voxels and the edges of the
//! graph, and the well links from a terminal node to each voxel of its ball are found from the
//! wells' balls ([`PlanWells`]), their flows computed where they are used; the boundary faces are
//! the bead links (a bead voxel to a free neighbour) and the roots of the trees. Bead voxels are
//! no cells: an arterial or portal bead holds the inflow concentration of its tag, a venous bead
//! absorbs what reaches it.

use contracts::{Condition, ContractError, FieldSpec, VoxelOptions, VoxelTerminals, voxel_field};
use rayon::prelude::*;

use super::levels::{Levels, limit};
use super::order::SweepOrder;
pub(crate) use super::wells::{PlanWells, WellLink};
use crate::perfusion::PerfusionSolution;
use crate::problem::{ARTERIAL_BEAD, VENOUS_BEAD, harmonic_mean};
use crate::{PerfusionProblem, VoxelError, WellSizes};

/// The index of no cell: a voxel that is no cell, a face without a second upwind cell.
pub(crate) const NONE: u32 = u32::MAX;

/// The share of a cell's diffusive time `S_c / sum_f D_f` the implicit sweep's step may take at
/// most ([`TransportPlan::bound_dt`]): its explicit diffusion keeps every value within its
/// neighbours' then, and none goes negative.
pub const DIFFUSION_SAFETY: f64 = 0.45;

/// The scheme a transport plan's step is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scheme {
    /// The explicit multirate scheme ([`TransportPlan::with_dt`]).
    Multirate,
    /// The implicit upwind sweep ([`TransportPlan::with_step`]).
    Sweep,
}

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

/// Where blood crosses the domain's boundary: the beads of one tag, or one root of a tree.
#[derive(Debug, Clone, PartialEq)]
pub struct Boundary {
    /// The tag: `A_terminal`, `P_terminal` or `V_terminal` for the beads, `A_root`, `P_root` or
    /// `V_root` for a root.
    pub tag: String,
    /// The concentration of the blood that enters here.
    pub inflow: InflowTable,
}

/// What a face joins: a tissue face along an axis or an edge of the graph (a well link is no
/// face of the plan: [`PlanWells`]). A CUDA device keeps the faces of each level grouped by it,
/// in this order.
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
    /// A terminal node and a voxel of its ball: no face of the plan, a face of the CPU's
    /// groups alone.
    Well,
}

impl FaceKind {
    /// The number of kinds.
    pub(crate) const COUNT: usize = FaceKind::Well as usize + 1;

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
    /// The cell upwind of `up` along the same line of voxels or chain of nodes, for the MUSCL
    /// reconstruction; [`NONE`] where there is none (at a bifurcation, a well, a bead, a root or
    /// the box's face, and where nothing flows, and on a well link): the face is first-order
    /// upwind there.
    pub(crate) far: u32,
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
    /// The voxel on the other side of a bead link, the bead's (its linear index); [`NONE`] for a
    /// root.
    pub(crate) outside: u32,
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

/// The finite volumes of a transport ([`crate::transport::Transport`]) and its step, built once
/// from a perfusion problem and its steady flows.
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
    /// The tissue fraction of each voxel, of which a tissue cell's storage and its tissue faces'
    /// diffusive conductances follow ([`TissueCoefficients`]).
    pub(crate) tissue: Vec<f32>,
    /// What a tissue cell's storage and a tissue face's diffusive conductance are of its tissue
    /// fractions.
    pub(crate) coefficients: TissueCoefficients,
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
    /// The faces of each cell, in compressed rows over `links`: the cell `c`'s are
    /// `links[offsets[c]..offsets[c + 1]]` (its well links are not among them).
    pub(crate) offsets: Vec<usize>,
    /// The faces of the cells, each an index into the faces and then the boundary faces
    /// (`faces.len() + b` for the boundary face `b`), ascending within a cell.
    pub(crate) links: Vec<u32>,
    /// The continuity residual of each cell in um^3/s: the flows out of it less the flows into
    /// it over its faces (the boundary faces among them), each a sum in the order of its faces.
    /// The scheme adds `u_c * continuity_c` to the cell's rate, so a constant field stays
    /// constant whatever the perfusion's residual (R19).
    pub(crate) continuity: Vec<f64>,
    /// The concentration of every cell at time 0, in mM.
    pub(crate) initial: f64,
    /// The largest stable step in s, `cfl * min_c S_c / rate_c`.
    pub(crate) limit: f64,
    /// The Courant number of the step.
    pub(crate) cfl: f64,
    /// The most levels above level 0, `voxel.levels_max`.
    pub(crate) cap: u32,
    /// The step in s, NaN until [`TransportPlan::with_step`] or [`TransportPlan::with_dt`] sets
    /// it.
    pub(crate) dt: f64,
    /// The scheme the step is for, `None` until it is set.
    pub(crate) scheme: Option<Scheme>,
    /// The cells in the wavefronts of the upwind graph of the flows, the order of the implicit
    /// sweep.
    pub(crate) order: SweepOrder,
    /// The levels of the cells and faces for the base step, empty until then.
    pub(crate) levels: Levels,
    /// The id of the field.
    pub(crate) field: String,
    /// Whether the faces, their rows, the continuity residuals and the well links are released
    /// ([`TransportPlan::release_faces`]): a CUDA transport holds them on its device.
    pub(crate) released: bool,
}

/// The sizes of the plan of a field through a problem ([`PlanSizes::of`]), which neither the
/// field nor the flows change: known as soon as the problem is assembled, before its perfusion
/// is solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanSizes {
    /// The voxels of the grid.
    pub voxels: u64,
    /// The cells: the free tissue voxels and the nodes.
    pub cells: u64,
    /// The nodes of the graph, the last cells.
    pub nodes: u64,
    /// The cells with a face that is no tissue face and no well link (an edge, a bead link or a
    /// root): the tissue cells with a bead link, and every node.
    pub linked: u64,
    /// The faces between cells: the tissue faces and the edges.
    pub faces: u64,
    /// The edges, the faces that are no tissue faces.
    pub explicit_faces: u64,
    /// The links of the wells to their voxels, each between a node and a tissue cell.
    pub well_links: u64,
    /// The counts of the wells' arrays.
    pub wells: WellSizes,
    /// The boundary faces: the bead links and the roots.
    pub boundary_faces: u64,
    /// The boundaries: the bead tags where the problem has beads, and the roots.
    pub boundaries: u64,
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
        let (cells, faces, links, linked) = (0..nz)
            .into_par_iter()
            .map(|k| {
                let (mut cells, mut faces, mut links, mut linked) = (0u64, 0u64, 0u64, 0u64);
                for v in k * layer..(k + 1) * layer {
                    let free_v = free(problem, v);
                    cells += u64::from(free_v);
                    let ijk = grid.ijk(v);
                    // Whether the cell of `v` has a bead link (a bead voxel beside it).
                    let mut beside_bead = false;
                    for d in 0..3 {
                        if ijk[d] > 0 && free_v && bead(v - stride[d]) != 0 {
                            beside_bead = true;
                        }
                        if ijk[d] + 1 == grid.dims[d] {
                            continue;
                        }
                        let w = v + stride[d];
                        match (free_v, free(problem, w)) {
                            (true, true) => faces += 1,
                            (true, false) => {
                                let link = bead(w) != 0;
                                links += u64::from(link);
                                beside_bead |= link;
                            }
                            (false, true) => links += u64::from(bead(v) != 0),
                            (false, false) => {}
                        }
                    }
                    linked += u64::from(free_v && beside_bead);
                }
                (cells, faces, links, linked)
            })
            .reduce(
                || (0, 0, 0, 0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
            );
        let graph = &problem.graph;
        let count = |n: usize| n as u64;
        let beads = if problem.bead_tag.is_empty() {
            0
        } else {
            count(VoxelTerminals::Beads.tags().len())
        };
        let nodes = count(graph.nodes.len());
        let explicit_faces = count(graph.edges.len());
        PlanSizes {
            voxels: count(grid.len()),
            cells: cells + nodes,
            nodes,
            linked: linked + nodes,
            faces: faces + explicit_faces,
            explicit_faces,
            boundary_faces: links + count(graph.roots.len()),
            boundaries: beads + count(graph.roots.len()),
            well_links: problem.wells.links_total(&problem.fractions.tissue),
            wells: problem.wells.sizes(),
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

impl TransportPlan {
    /// The plan of the transport of `field` through `problem` with its steady perfusion `flow`
    /// ([`crate::perfusion::solve`]), without a step yet: its stable and base steps
    /// ([`TransportPlan::stable_dt`], [`TransportPlan::base_dt`]) and its diffusion bound
    /// ([`TransportPlan::bound_dt`]) are known, and [`TransportPlan::with_step`] (the implicit
    /// sweep) or [`TransportPlan::with_dt`] (the multirate scheme) sets the step a transport
    /// takes. Its last pass builds the order of the sweep from the pressures of `flow`
    /// ([`TransportPlan::order`]).
    ///
    /// The faces carry the flows of `flow` as it defines them (a tissue face's from its
    /// conductance and the pressures, an edge's and a root's), as do the well links (each
    /// `g (p_node - p_voxel)` from its conductance and the pressures, `PlanWells`), and none
    /// where the field is not advected. A tissue face (and an arterial or portal bead link)
    /// diffuses with the conductance `d * phi * A / h * hmean(tissue)` for the field's diffusion
    /// coefficient `d` and porosity `phi`, the face's area `A = h^2` and the voxel size `h`; the
    /// edges and the wells do not diffuse. The inflow concentration of each boundary is the
    /// table of its tag and the field in `options.inflow`, else the field's `dirichlet`
    /// boundary on the tag, else 0.
    ///
    /// A cell `c` is stable with the step `h` when `h * (outflow_c + diffusive_c + max(0,
    /// -continuity_c)) <= cfl * S_c`, with the flows out of the cell, the diffusive conductances
    /// of its faces, its net inflow, its storage `S_c` and the Courant number `options.cfl` (at
    /// most 0.5: a MUSCL face takes up to twice its upwind cell's value out of it). Each cell
    /// steps with `dt / 2^l` for its level `l` ([`TransportPlan::with_dt`]), at most
    /// `options.levels_max` above level 0.
    ///
    /// Errors: [`VoxelError::Contract`] for a field the voxel transport does not take (a
    /// coefficient by map, a decay or a source, a flux boundary, a porosity outside `(0, 1]`), a
    /// `cfl` outside `(0, 0.5]`, an inflow table that is no table, a `flow` that is not the
    /// solution of `problem` (its arrays' lengths), wells beside beads or a node without storage;
    /// [`VoxelError::Capacity`] for more cells or faces than a 32-bit index holds;
    /// [`VoxelError::Cycle`] for a flow against the pressures of `flow` ([`SweepOrder`]).
    pub fn new(
        problem: &PerfusionProblem,
        flow: &PerfusionSolution,
        field: &FieldSpec,
        options: &VoxelOptions,
    ) -> Result<TransportPlan, VoxelError> {
        let coefficients = voxel_field(field)?;
        let cfl = options.cfl;
        if !(cfl.is_finite() && cfl > 0.0 && cfl <= 0.5) {
            return Err(invalid(format!("voxel.cfl must be in (0, 0.5], got {cfl}")));
        }
        if field.advection {
            check_flow(problem, flow)?;
        }
        let mut boundaries = Vec::new();
        if !problem.bead_tag.is_empty() {
            for tag in VoxelTerminals::Beads.tags() {
                boundaries.push(Boundary {
                    tag: tag.into(),
                    inflow: inflow(field, options, tag)?,
                });
            }
        }
        let first_root = boundaries.len();
        for root in &problem.graph.roots {
            let tag = format!("{}_root", root.tree.letter());
            let inflow = inflow(field, options, &tag)?;
            boundaries.push(Boundary { tag, inflow });
        }

        let (voxel_cell, tissue_cells) = cells_of_voxels(problem);
        let nodes = problem.graph.nodes.len();
        let cells = tissue_cells as u64 + nodes as u64;
        if cells >= u64::from(NONE) {
            return Err(VoxelError::Capacity {
                what: "transport cells",
                count: cells,
                limit: u64::from(NONE),
                within: "a 32-bit index holds",
            });
        }
        let node_cell = |n: u32| (tissue_cells as u32) + n;
        let grid = &problem.grid;
        let tissue = TissueCoefficients {
            porosity: coefficients.porosity,
            volume: grid.voxel_volume_um3(),
            // `d phi A / h` with `A = h^2`.
            open: coefficients.diffusion * coefficients.porosity * grid.voxel_um,
        };
        let storage = storages(problem, &voxel_cell, tissue_cells, &tissue)?;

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
                outside: NONE,
            });
        }
        let all = faces.len() as u64 + boundary_faces.len() as u64;
        if all >= u64::from(NONE) {
            return Err(VoxelError::Capacity {
                what: "transport faces",
                count: all,
                limit: u64::from(NONE),
                within: "a 32-bit index holds",
            });
        }
        let (offsets, links) = links(cells as usize, &faces, &boundary_faces);
        let mut plan = TransportPlan {
            voxel_cell,
            tissue_cells,
            dims: grid.dims,
            tissue: problem.fractions.tissue.clone(),
            coefficients: tissue,
            storage,
            faces,
            tissue_faces: tissue_face_count,
            boundary_faces,
            boundaries,
            wells,
            offsets,
            links,
            continuity: Vec::new(),
            initial: field.initial,
            limit: f64::INFINITY,
            cfl,
            cap: options.levels_max,
            dt: f64::NAN,
            scheme: None,
            order: SweepOrder::empty(),
            levels: Levels::default(),
            field: field.id.clone(),
            released: false,
        };
        plan.continuity = plan.net_outflows();
        plan.limit = plan.stable();
        plan.order = SweepOrder::new(&plan, flow)?;
        Ok(plan)
    }

    /// The plan with the base step `dt` in s and its [`Levels`]: each cell steps with `dt / 2^l`
    /// for the least level `l` at which it is stable ([`TransportPlan::stable_dt`]), smoothed so
    /// that neighbouring cells differ by at most one level. At or below the stable step every
    /// cell is at level 0 and the transport is single rate.
    ///
    /// Errors: [`VoxelError::Contract`] for a step that is not finite and positive and for a plan
    /// whose faces are released ([`TransportPlan::faces_released`]); [`VoxelError::Levels`] where
    /// cells need more levels than `voxel.levels_max`, naming their number and the longest base
    /// step within it ([`TransportPlan::longest_dt`]).
    pub fn with_dt(mut self, dt: f64) -> Result<TransportPlan, VoxelError> {
        self.ensure_faces()?;
        self.levels = Levels::new(&self, dt, self.cfl, self.cap)?;
        self.dt = dt;
        self.scheme = Some(Scheme::Multirate);
        Ok(self)
    }

    /// The plan with the step `dt` in s of the implicit sweep ([`crate::transport`]): first-order
    /// upwind backward Euler, solved exactly by one pass over the wavefronts of its order
    /// ([`TransportPlan::order`]), the diffusion explicit. Any step solves the advection; the
    /// diffusion bounds it ([`TransportPlan::bound_dt`]).
    ///
    /// Errors: [`VoxelError::Contract`] for a step that is not finite and positive and for a plan
    /// whose faces are released ([`TransportPlan::faces_released`]); [`VoxelError::Step`] for a
    /// step above the diffusion bound, naming the field, the bound and the voxel of its worst
    /// cell.
    pub fn with_step(mut self, dt: f64) -> Result<TransportPlan, VoxelError> {
        self.ensure_faces()?;
        if !(dt.is_finite() && dt > 0.0) {
            return Err(invalid(format!(
                "the transport step of field '{}' must be finite and > 0, got {dt} s",
                self.field
            )));
        }
        let (bound, worst) = self.diffusion_bound();
        if dt > bound {
            let v = (self.voxel_cell.iter())
                .position(|&c| c as usize == worst)
                .expect("the worst cell diffuses: a tissue cell");
            let [nx, ny, _] = self.dims;
            return Err(VoxelError::Step {
                field: self.field.clone(),
                dt,
                bound,
                voxel: [v % nx, v / nx % ny, v / (nx * ny)],
            });
        }
        self.levels = Levels::default();
        self.dt = dt;
        self.scheme = Some(Scheme::Sweep);
        Ok(self)
    }

    /// The longest step of the implicit sweep in s, at which the explicit diffusion of every cell
    /// stays stable and keeps the values within their neighbours': `DIFFUSION_SAFETY * min_c S_c
    /// / sum_f D_f` over the cells, with the storage `S_c` and the diffusive conductances of its
    /// tissue faces and bead links ([`TransportPlan::diffusive_conductances`]); infinite where
    /// nothing diffuses. In a partial tissue voxel the harmonic means of its faces' tissue
    /// fractions let `sum D / S` reach `12 d / h^2` for the diffusion coefficient `d` and the voxel
    /// size `h`, twice a full voxel's.
    ///
    /// # Panics
    ///
    /// Where the plan's faces are released ([`TransportPlan::faces_released`]).
    pub fn bound_dt(&self) -> f64 {
        self.diffusion_bound().0
    }

    /// The diffusion bound ([`TransportPlan::bound_dt`]) and its cell, the first of the least
    /// bound (0 where nothing diffuses).
    fn diffusion_bound(&self) -> (f64, usize) {
        let diffusive = self.diffusive_conductances();
        (diffusive.par_iter().zip(&self.storage).enumerate())
            .map(|(c, (&d, &s))| {
                let bound = if d > 0.0 {
                    DIFFUSION_SAFETY * s / d
                } else {
                    f64::INFINITY
                };
                (bound, c)
            })
            .reduce(
                || (f64::INFINITY, 0),
                |a, b| {
                    if b.0 < a.0 || (b.0 == a.0 && b.1 < a.1) {
                        b
                    } else {
                        a
                    }
                },
            )
    }

    /// The Courant number of the step `dt` s, `dt max_c in_c / S_c` over the cells with the sum
    /// of the flows into each ([`TransportPlan::in_flows`]): how many times its own blood volume
    /// the fastest cell takes in during a step, which the implicit sweep allows at any value.
    ///
    /// # Panics
    ///
    /// Where the plan's faces are released ([`TransportPlan::faces_released`]).
    pub fn courant(&self, dt: f64) -> f64 {
        let rate = (self.in_flows().par_iter().zip(&self.storage))
            .map(|(&q, &s)| q / s)
            .reduce(|| 0.0, f64::max);
        dt * rate
    }

    /// The sum of the flows into each cell in um^3/s over its faces, its well links and its
    /// boundary faces, each in the order of the cell's row.
    ///
    /// # Panics
    ///
    /// Where the plan's faces are released ([`TransportPlan::faces_released`]).
    pub fn in_flows(&self) -> Vec<f64> {
        assert!(!self.released, "the plan's faces are released");
        let n_faces = self.faces.len();
        (0..self.cells())
            .into_par_iter()
            .map(|c| {
                let mut q_in = 0.0;
                let (faces, bounds) = self.row(c);
                for &f in faces {
                    let face = &self.faces[f as usize];
                    if face.down as usize == c && face.flow > 0.0 {
                        q_in += face.flow;
                    }
                }
                self.well_links_of(c, |link, node| {
                    if (node && link.q < 0.0) || (!node && link.q > 0.0) {
                        q_in += link.flow();
                    }
                });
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
    ///
    /// # Panics
    ///
    /// Where the plan's faces are released ([`TransportPlan::faces_released`]).
    pub fn diffusive_conductances(&self) -> Vec<f64> {
        assert!(!self.released, "the plan's faces are released");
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

    /// The order of the implicit sweep: the cells in the wavefronts of the upwind graph of the
    /// plan's flows, which [`TransportPlan::new`] builds.
    pub fn order(&self) -> &SweepOrder {
        &self.order
    }

    /// The step in s: the sweep's ([`TransportPlan::with_step`]), or the multirate scheme's base
    /// step, that of the cells and faces of level 0 ([`TransportPlan::with_dt`]); NaN before
    /// either.
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// The levels of the cells and faces for the base step; empty before
    /// [`TransportPlan::with_dt`].
    pub fn levels(&self) -> &Levels {
        &self.levels
    }

    /// The base step at which the median tissue cell's own level is 0 (the step of its
    /// stability limit `cfl S_c / rate_c`, the lower median where the count is even; the
    /// smoothing of [`Levels::new`] may raise it beside a fast cell), over all
    /// cells where there is no tissue cell; infinite where no cell has a rate. A run takes the
    /// smaller of it and the time to its next output or split.
    pub fn base_dt(&self) -> f64 {
        let rates = self.rates();
        let tissue = if self.tissue_cells > 0 {
            self.tissue_cells
        } else {
            self.cells()
        };
        let mut limits: Vec<f64> = (rates[..tissue].iter().zip(&self.storage))
            .map(|(&rate, &s)| limit(self.cfl, s, rate))
            .collect();
        if limits.is_empty() {
            return f64::INFINITY;
        }
        let median = (limits.len() - 1) / 2;
        *limits.select_nth_unstable_by(median, f64::total_cmp).1
    }

    /// The largest stable step in s, `cfl * min_c S_c / rate_c` over the cells `c` with the
    /// rate `rate_c = outflow_c + diffusive_c + max(0, -continuity_c)` (the flows out of the
    /// cell, the diffusive conductances of its faces and its net inflow) and the storage `S_c`;
    /// infinite where no cell has a rate. The step of the finest level is at most this.
    pub fn stable_dt(&self) -> f64 {
        self.limit
    }

    /// The longest base step at which no cell needs more than `levels` levels above level 0,
    /// [`TransportPlan::stable_dt`] times `2^levels` (exact: a cell's level is found by exact
    /// halvings of the step); infinite where no cell has a rate.
    pub fn longest_dt(&self, levels: u32) -> f64 {
        self.limit * 2f64.powi(levels.min(1023) as i32)
    }

    /// Drops the faces, their rows, the continuity residuals and the well links, which a CUDA
    /// transport holds on its device once it has copied them: of the plan the host keeps the
    /// cells' voxels, tissue fractions and storage, the levels and the boundaries, what the
    /// transport's outputs and totals read. A plan whose faces are released builds no transport
    /// and takes no other step ([`TransportPlan::faces_released`]).
    pub(crate) fn release_faces(&mut self) {
        self.faces = Vec::new();
        self.links = Vec::new();
        self.offsets = Vec::new();
        self.continuity = Vec::new();
        self.wells = None;
        self.released = true;
    }

    /// Whether the plan's faces, their rows, its continuity residuals and its well links are
    /// released: a CUDA transport holds them on its device ([`crate::transport::Transport::plan`]
    /// of a transport on a CUDA device), and the plan's [`TransportPlan::continuity`] is empty.
    pub fn faces_released(&self) -> bool {
        self.released
    }

    /// Errors: [`VoxelError::Contract`] where the plan's faces are released
    /// ([`TransportPlan::faces_released`]).
    pub(crate) fn ensure_faces(&self) -> Result<(), VoxelError> {
        if self.released {
            return Err(VoxelError::Contract(contracts::ContractError::Invalid(
                "the transport's plan has released its faces to a CUDA transport: build the plan \
                 again"
                    .into(),
            )));
        }
        Ok(())
    }

    /// The number of cells: the tissue cells, then the nodes.
    pub fn cells(&self) -> usize {
        self.storage.len()
    }

    /// The sizes of the plan ([`PlanSizes::of`] of its problem).
    ///
    /// # Panics
    ///
    /// Where the plan's faces are released ([`TransportPlan::faces_released`]).
    pub fn sizes(&self) -> PlanSizes {
        assert!(!self.released, "the plan's faces are released");
        let count = |n: usize| n as u64;
        let nodes = self.cells() - self.tissue_cells;
        let (well_links, wells) = match &self.wells {
            Some(w) => (w.wells.links_total(&self.tissue), w.wells.sizes()),
            None => (0, WellSizes::default()),
        };
        PlanSizes {
            voxels: count(self.voxel_cell.len()),
            cells: count(self.cells()),
            nodes: count(nodes),
            linked: count((0..self.tissue_cells).filter(|&c| self.linked(c)).count() + nodes),
            faces: count(self.faces.len()),
            explicit_faces: count(self.faces.len() - self.tissue_faces),
            boundary_faces: count(self.boundary_faces.len()),
            boundaries: count(self.boundaries.len()),
            well_links,
            wells,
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
            wells.of_cell(c, &self.tissue, f);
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

    /// The cells of the well link `link`: its node's and its voxel's.
    pub(crate) fn link_cells(&self, link: &WellLink) -> (u32, u32) {
        (
            self.tissue_cells as u32 + link.node,
            self.voxel_cell[link.voxel as usize],
        )
    }

    /// Whether the cell `c` has a face that is no tissue face and no well link: an edge, a bead
    /// link or a root (its links are ascending, the tissue faces first).
    pub(crate) fn linked(&self, c: usize) -> bool {
        let end = self.offsets[c + 1];
        end > self.offsets[c] && self.links[end - 1] as usize >= self.tissue_faces
    }

    /// The id of the field.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// The number of tissue cells, the first [`TransportPlan::cells`].
    pub fn tissue_cells(&self) -> usize {
        self.tissue_cells
    }

    /// The cell of voxel `voxel` (its linear index, [`crate::Grid::index`]), `None` for a voxel
    /// outside the blood compartment: a bead voxel or a voxel without tissue.
    pub fn cell_of_voxel(&self, voxel: usize) -> Option<usize> {
        let cell = *self.voxel_cell.get(voxel)?;
        (cell != NONE).then_some(cell as usize)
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

    /// The continuity residual of each cell in um^3/s: its net volumetric outflow, the flows
    /// out of it less the flows into it over its faces and boundary faces. It would be 0 for
    /// steady flows that conserve volume exactly; the perfusion's flows do so per cell only to
    /// its residual and their rounding. The transport compensates it ([`crate::transport`]).
    /// Empty where the plan's faces are released ([`TransportPlan::faces_released`]).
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

    /// The net volumetric outflow of each cell ([`TransportPlan::continuity`]), a sum over its
    /// faces in the order of its row: the negative of the net inflow the update sums, so that a
    /// constant field's fluxes and its compensation cancel to rounding.
    fn net_outflows(&self) -> Vec<f64> {
        self.net_outflows_of(|q| q)
    }

    /// The net volumetric outflow of each cell of the flows `held(q)` of its faces (the flows
    /// as a device holds them: the plan's in double, each rounded to float in single), summed
    /// in double in the order of each cell's row: the one definition of the continuity residual
    /// (R19) of every device, so a constant field stays constant to the sums' rounding with the
    /// flows the device steps with.
    pub(crate) fn net_outflows_of(&self, held: impl Fn(f64) -> f64 + Sync) -> Vec<f64> {
        let n_faces = self.faces.len();
        (0..self.cells())
            .into_par_iter()
            .map(|c| {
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
                self.well_links_of(c, |link, node| {
                    inflow += link.flux_into(node, held(link.flow()))
                });
                for &f in bounds {
                    inflow += held(self.boundary_faces[f as usize - n_faces].flow);
                }
                -inflow
            })
            .collect()
    }

    /// The rate of each cell in um^3/s: the flows out of it, the diffusive conductances of its
    /// faces and its net inflow where it has one (`max(0, -continuity_c)`, which the
    /// compensation takes from the cell), each cell's a sum over its faces in their order.
    pub(crate) fn rates(&self) -> Vec<f64> {
        let n_faces = self.faces.len();
        (0..self.cells())
            .into_par_iter()
            .map(|c| {
                let mut rate = 0.0;
                let (faces, bounds) = self.row(c);
                for &f in faces {
                    let face = &self.faces[f as usize];
                    if face.up as usize == c {
                        rate += face.flow;
                    }
                    rate += face.diffusive;
                }
                // A well link does not diffuse.
                self.well_links_of(c, |link, node| {
                    if node == link.node_up() {
                        rate += link.flow();
                    }
                });
                for &f in bounds {
                    let face = &self.boundary_faces[f as usize - n_faces];
                    rate += (-face.flow).max(0.0) + face.diffusive;
                }
                rate + (-self.continuity[c]).max(0.0)
            })
            .collect()
    }

    /// The stable step, `cfl * min_c S_c / rate_c`; infinite where no cell has a rate.
    fn stable(&self) -> f64 {
        let rates = self.rates();
        (rates.par_iter().zip(&self.storage))
            .map(|(&rate, &s)| limit(self.cfl, s, rate))
            .reduce(|| f64::INFINITY, f64::min)
    }
}

/// Checks that `flow` has the arrays of the solution of `problem`.
fn check_flow(problem: &PerfusionProblem, flow: &PerfusionSolution) -> Result<(), VoxelError> {
    let n = problem.grid.len();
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
fn free(problem: &PerfusionProblem, v: usize) -> bool {
    problem.fractions.tissue[v] > 0.0 && problem.bead_tag.get(v).is_none_or(|&t| t == 0)
}

/// The cell of each voxel of `problem` ([`NONE`] for a bead voxel or a voxel without tissue)
/// and the number of tissue cells, counted one layer of voxels at a time on the threads of the
/// rayon pool.
fn cells_of_voxels(problem: &PerfusionProblem) -> (Vec<u32>, usize) {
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
    let tissue = &problem.fractions.tissue;
    let mut storage = vec![0.0; tissue_cells];
    for (v, &cell) in voxel_cell.iter().enumerate() {
        if cell != NONE {
            storage[cell as usize] = coefficients.storage(tissue[v]);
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

/// The face of `kind` from `a` to `b` with the flow `q` from `a` to `b`, oriented with it:
/// `far_a` is the cell upwind of `a` (where the flow runs from `a`), `far_b` that beyond `b`
/// (where it runs from `b`).
fn oriented(
    kind: FaceKind,
    (a, b): (u32, u32),
    q: f64,
    (far_a, far_b): (u32, u32),
    diffusive: f64,
) -> Face {
    if q > 0.0 {
        Face {
            up: a,
            down: b,
            far: far_a,
            flow: q,
            diffusive,
            kind,
        }
    } else if q < 0.0 {
        Face {
            up: b,
            down: a,
            far: far_b,
            flow: -q,
            diffusive,
            kind,
        }
    } else {
        Face {
            up: a,
            down: b,
            far: NONE,
            flow: 0.0,
            diffusive,
            kind,
        }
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
    let tissue = &problem.fractions.tissue;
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
                        let far_v = if ijk[d] > 0 {
                            voxel_cell[v - stride[d]]
                        } else {
                            NONE
                        };
                        let far_w = if ijk[d] + 2 < grid.dims[d] {
                            voxel_cell[w + stride[d]]
                        } else {
                            NONE
                        };
                        let diffusive = coefficients.diffusive(tissue[v], tissue[w]);
                        let kind = FaceKind::tissue(d);
                        faces.push(oriented(kind, (cv, cw), q, (far_v, far_w), diffusive));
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
                        coefficients.diffusive(tissue[v], tissue[w])
                    };
                    links.push(BoundaryFace {
                        cell,
                        boundary: bead_boundary(tag),
                        flow: into,
                        diffusive,
                        outside: outside as u32,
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

/// The faces of the edges of the graph, in their order. An edge's far cell is the node beyond
/// its upwind node along a chain: where that node has exactly one other edge, no well and no
/// root.
fn edge_faces(
    problem: &PerfusionProblem,
    flow: &PerfusionSolution,
    advection: bool,
    node_cell: impl Fn(u32) -> u32,
) -> Vec<Face> {
    let graph = &problem.graph;
    let n = graph.nodes.len();
    // The edges at each node, and whether a well or a root is there.
    let mut at: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (e, edge) in graph.edges.iter().enumerate() {
        at[edge.a as usize].push(e as u32);
        at[edge.b as usize].push(e as u32);
    }
    let mut ends = vec![false; n];
    for well in problem.wells.wells() {
        ends[well.node as usize] = true;
    }
    for root in &graph.roots {
        ends[root.node as usize] = true;
    }
    // The node beyond `node` from the edge `e`, along a chain.
    let beyond = |node: u32, e: usize| -> u32 {
        let edges = &at[node as usize];
        if ends[node as usize] || edges.len() != 2 {
            return NONE;
        }
        let other = if edges[0] as usize == e {
            edges[1]
        } else {
            edges[0]
        };
        let other = graph.edges[other as usize];
        node_cell(if other.a == node { other.b } else { other.a })
    };
    (graph.edges.iter().enumerate())
        .map(|(e, edge)| {
            let q = if advection { flow.edge_flow[e] } else { 0.0 };
            let (far_a, far_b) = (beyond(edge.a, e), beyond(edge.b, e));
            let cells = (node_cell(edge.a), node_cell(edge.b));
            oriented(FaceKind::Edge, cells, q, (far_a, far_b), 0.0)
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
    use contracts::{FieldSpec, VoxelOptions};
    use vessels::TreeId;

    use super::*;
    use std::sync::Arc;

    use crate::{Edge, Fractions, Grid, Node, Root, VesselGraph, Wells};

    /// A block of 4 x 3 x 3 tissue voxels of 100 um with flows along every axis of either sign
    /// and of magnitudes over five decades (none at the box's upper faces), some 0, without
    /// vessels: its cells span several levels, its faces every orientation. Each flow runs down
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
            fractions: Fractions::new(&grid, &[], false),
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
        let node = |voxel: u32| Node {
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
        let fractions = Fractions::new(&grid, &[], false);
        let centre = |v: usize| grid.centre_um(grid.ijk(v));
        let balls = [(3, centre(3), 1.0), (4, centre(4), 1.0)];
        let wells = Wells::of_balls(&grid, &fractions.tissue, 30.0, &balls);
        let problem = PerfusionProblem {
            grid,
            face_g: std::array::from_fn(|_| vec![0.0; n]),
            bead_pa: [f64::NAN; 4],
            bead_tag: Vec::new(),
            wells: Arc::new(wells),
            graph,
            root_pa: vec![0.0],
            fractions,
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

    /// The `(up, down, far)` of each face of `plan`.
    fn faces(plan: &TransportPlan) -> Vec<(u32, u32, u32)> {
        (plan.faces.iter()).map(|f| (f.up, f.down, f.far)).collect()
    }

    #[test]
    fn a_tissue_face_reconstructs_from_the_voxel_behind_its_upwind_one_either_way() {
        // Towards +x: the face between voxels k and k + 1 reads voxel k - 1; towards -x, the
        // face reads voxel k + 2. None behind the line's ends: first order there.
        let along = faces(&plan(1.0, 1.0));
        assert_eq!(&along[..4], [(0, 1, NONE), (1, 2, 0), (2, 3, 1), (3, 4, 2)]);
        let against = faces(&plan(-1.0, 1.0));
        assert_eq!(
            &against[..4],
            [(1, 0, 2), (2, 1, 3), (3, 2, 4), (4, 3, NONE)]
        );
    }

    #[test]
    fn an_edge_reconstructs_along_a_chain_and_is_first_order_at_roots_bifurcations_and_wells() {
        // The nodes are the cells 5 to 9. From the root: the edge 0-1 starts at the root's
        // node (first order), the edge 1-2 reads node 0 beyond node 1, the branches 2-3 and
        // 2-4 start at the bifurcation (first order).
        let down = faces(&plan(1.0, 1.0));
        assert_eq!(
            &down[4..8],
            [(5, 6, NONE), (6, 7, 5), (7, 8, NONE), (7, 9, NONE)]
        );
        // Towards the root: the branches start at the wells' nodes (first order), the edge 1-2
        // at the bifurcation (first order), the edge 0-1 reads node 2 beyond node 1.
        let up = faces(&plan(1.0, -1.0));
        assert_eq!(
            &up[4..8],
            [(6, 5, 7), (7, 6, NONE), (8, 7, NONE), (9, 7, NONE)]
        );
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
    fn the_base_step_is_the_stable_step_of_the_median_tissue_cell() {
        // The voxels (storage 5e5 um^3): 0 to 2 pass a flow of 1 um^3/s (limit 0.45 * 5e5 / 1),
        // 3 and 4 take the wells' 1000 um^3/s besides (limit 0.45 * 5e5 / 1001). The median of
        // the five limits is the third smallest, a voxel of the line, whose own level is 0. On
        // so short a line the smoothing raises every voxel: the wells' nodes need level 19
        // (limit 0.45 s), their voxels follow at 18 and the line falls by one per face.
        let plan = plan(1.0, 1000.0);
        let dt = plan.base_dt();
        assert_eq!(dt, 0.45 * 5e5 / 1.0);
        let levels = plan.with_dt(dt).unwrap().levels().clone();
        assert_eq!(&levels.cell[..5], [15, 16, 17, 18, 18]);
    }
}
