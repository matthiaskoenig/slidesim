//! The steady perfusion problem on the voxels: the conductances of the tissue's faces, the
//! voxels held at a boundary's pressure (the beads, or a lobule's veins), the wells by which the
//! terminals of the trees exchange with the tissue, and the pressures at the roots of the trees.
//!
//! The unknowns are a pressure per voxel (Darcy flow in the tissue, cell centred) and, in the
//! trees mode, a pressure per vessel node of the graph ([`VesselGraph`], Poiseuille flow along
//! its edges). The domain's faces carry no flux. In the beads mode ([`VoxelTerminals::Beads`])
//! the voxels of the beads are held voxels, Dirichlet voxels at their tree's terminal pressure,
//! and there are no vessel nodes; in the trees mode ([`VoxelTerminals::Trees`]) each root of a
//! tree is a Dirichlet point at its root pressure and each terminal node is coupled to the voxels
//! of a ball around it by a well ([`crate::Well`]). A lobules scene
//! ([`PerfusionProblem::assemble_lobule`]) holds the voxels of its veins at the pressures of
//! their walls, and its faces from a free voxel to a held one reach only to the wall
//! ([`WallFace`]).
//!
//! The bile's problem ([`PerfusionProblem::assemble_bile`]) is the same problem on the bile phase:
//! the tissue's permeability to bile, the biliary tree B with its wells and its root, and the
//! secretion of the tissue as a volume source in the right-hand side, which the blood's problem
//! takes as the matching sink ([`PerfusionProblem::with_secretion`]).

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

use contracts::{
    Bile, Coefficient, ContractError, LobuleSpec, Perfusion, Phase, TerminalTree, VoxelSpec,
    VoxelTerminals, check_bile, check_lobule_perfusion, check_voxel_perfusion,
};
use rayon::prelude::*;
use vessels::{Capsule, TreeId, VesselTrees};

use crate::bile::Secreting;
use crate::fractions::voxel_ranges;
use crate::graph::{TerminalPoint, lumen_capsules, terminal_points};
use crate::lobule::LobuleVoxels;
use crate::perfusion::VolumeSource;
use crate::reduce::{Accumulator, Neumaier, grid_sum};
use crate::wells::Wells;
use crate::{Fractions, Grid, VesselGraph, VoxelError};

/// A boundary whose voxels are held at its pressure ([`PerfusionProblem::held`]): the beads of a
/// tree's terminals, or the veins of a lobule behind one wall.
#[derive(Debug, Clone, PartialEq)]
pub struct HeldBoundary {
    /// The study's tag of the boundary: `A_terminal`, `P_terminal` or `V_terminal` of the beads,
    /// a lobule's `corner.tag` (its portal walls) or `centre.tag` (its central walls).
    pub tag: String,
    /// The pressure in Pa the boundary's voxels are held at.
    pub pressure_pa: f64,
    /// Whether the blood enters the tissue at the boundary: its concentrations diffuse into the
    /// tissue and the transport's inflow tables hold there. An outflow (the venous beads, a
    /// lobule's central veins) takes no diffusion, as the finite elements' natural condition.
    pub inflow: bool,
}

/// A face between a free voxel and a held one of a lobule's vein, whose wall lies between their
/// centres ([`PerfusionProblem::wall_faces`]): the free voxel's pressure and concentration reach
/// the wall over the distance `theta h` from its centre, not over the distance `h` to the held
/// voxel's centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WallFace {
    /// `6 v + k` of the free voxel `v` and the direction `k` from it to the held voxel, in the
    /// order of a row (0 to 5: `-z, -y, -x, +x, +y, +z`), as the transport keys its held links.
    pub key: u64,
    /// The distance from the free voxel's centre to the wall along the face's axis over the
    /// voxel edge `h`, at least 1/8 ([`crate::lobule::MIN_THETA`]).
    pub theta: f32,
}

/// The steady perfusion problem of a voxel scene: the coefficients of the pressure system of a
/// phase, built once per run, the blood's by [`PerfusionProblem::assemble`] and, in a study with
/// the bile phase, the bile's by [`PerfusionProblem::assemble_bile`].
///
/// Every per-voxel array runs over the voxels of `grid` in the order of their indices
/// ([`Grid::index`]).
#[derive(Debug, Clone)]
pub struct PerfusionProblem {
    /// The voxel grid.
    pub grid: Grid,
    /// The conductance in um^3/(s Pa) of the face between each voxel and its neighbour along
    /// `+x`, `+y` and `+z` (`face_g[d]` along axis `d`): `sigma A / dx` times the harmonic mean of
    /// the two voxels' tissue fractions, for the tissue's conductivity `sigma = k_across /
    /// viscosity`, the face's area `A = dx^2` and the voxel size `dx`. It is 0 on the upper faces
    /// of the box, which carry no flux, and where either voxel holds no tissue: a wholly lumen
    /// voxel closes its faces, as carving the lumen does in the finite elements. A wall face
    /// ([`PerfusionProblem::wall_faces`]) takes `sigma dx t_v / theta` in place of the harmonic
    /// mean, `t_v` its free voxel's tissue fraction.
    pub face_g: [Vec<f64>; 3],
    /// The boundary each voxel is held by: 0 none (a free voxel, or one without tissue), `k` the
    /// boundary `held[k - 1]`, at whose pressure the voxel is held. A value per voxel where the
    /// problem has held voxels; empty in the trees mode, where empty means none: every voxel is
    /// free.
    ///
    /// In the beads mode the bead each voxel lies in, by the tree of its terminal: 1 arterial, 2
    /// portal, 3 venous ([`ARTERIAL_BEAD`], [`PORTAL_BEAD`], [`VENOUS_BEAD`]). A voxel lies in a
    /// bead when its centre lies within the bead's radius of the terminal point, the radius
    /// `bead_um` raised to the terminal's vessel radius as the finite elements' beads; a voxel in
    /// the beads of several terminals takes the one whose surface is farthest from its centre
    /// (the terminal nearest it, the beads of one radius), the first of equals in the order of
    /// the terminals. In a lobules scene the vein each voxel's centre lies in: 1 a portal vein,
    /// 2 a central vein ([`LobuleVoxels::held_tag`]).
    pub held_tag: Vec<u8>,
    /// The boundaries of [`PerfusionProblem::held_tag`], in the order of their tags: in the beads
    /// mode the study's `A_terminal`, `P_terminal` (inflows) and `V_terminal` (an outflow), in a
    /// lobules scene its `corner.tag` (an inflow) and `centre.tag` (an outflow), each with the
    /// study's pressure; none in the trees mode.
    pub held: Vec<HeldBoundary>,
    /// The faces between a free voxel and a held one across a lobule's wall, sorted by their
    /// keys; empty for a vessel set, whose beads have no wall ([`WallFace`]).
    pub wall_faces: Vec<WallFace>,
    /// The well of each terminal of the trees, in the order of [`VesselGraph::terminals`], and
    /// what finds their links ([`Wells`]); none in the beads mode. Shared with the transport's
    /// plans, which find the links alike.
    pub wells: Arc<Wells>,
    /// The trees as a graph of vessel pieces. Empty in the beads mode, which does not simulate
    /// the trees.
    pub graph: VesselGraph,
    /// The pressure in Pa at each root of [`VesselGraph::roots`], in their order: the study's
    /// pressure of the tree's root tag (`A_root`, `P_root`, `V_root`) where it gives one, else the
    /// root's pressure in the vessel set ([`crate::Root::pressure_pa`]). Empty in the beads mode.
    pub root_pa: Vec<f64>,
    /// The voxels' lumen and tissue fractions: the trees' lumen carved where the scene asks for
    /// it ([`VoxelSpec::carve_lumen`]), else tissue 1 everywhere. The bile's problem shares the
    /// blood's.
    pub fractions: Fractions,
    /// The phase whose pressures the problem solves: the blood, through the arterial, portal and
    /// venous trees, or the bile, through the biliary tree.
    pub phase: Phase,
    /// The volume the tissue of each voxel adds to the phase (the bile's secretion) or takes from
    /// it (the blood's loss of the same water), in the right-hand side of the pressure system:
    /// the voxels' out-flows exceed their in-flows by it. `None` for none
    /// ([`PerfusionProblem::with_secretion`]).
    pub volume_source: Option<VolumeSource>,
    /// The study's bile section where the problem is the bile's ([`Phase::Bile`]): its
    /// `fraction` is the share of the tissue a field of the bile phase lives in
    /// ([`contracts::voxel_field`]). `None` for the blood's problem, each of whose fields gives
    /// its own share (its `porosity`).
    pub bile: Option<Bile>,
}

impl PerfusionProblem {
    /// The perfusion problem of the voxel grid `spec` with the vessel set `raw` and the study's
    /// `perfusion`: its conductivity (`k_across / viscosity`, a constant: the voxel engine takes
    /// no permeability by map and no flow direction) and the pressures of its tags. The scene and
    /// the perfusion are checked first, before any work on the vessel set
    /// ([`VoxelSpec::validate`], [`contracts::check_voxel_perfusion`]).
    ///
    /// The trees mode rasterizes the graph of the trees ([`VesselGraph::rasterize`]); the beads
    /// mode places only the terminals on the trees, for the points and the vessel radii of its
    /// beads, with the same checks of the trees and of the terminals and the same radius as the
    /// graph's terminals ([`crate::GraphTerminal`]). The voxels' fractions, the faces and the wells
    /// run on the threads of the rayon pool `assemble` is called in (`ThreadPool::install`; the
    /// global pool outside one), and the problem is the same bit for bit on any number of them.
    ///
    /// Errors: those of [`VoxelSpec::validate`], [`contracts::check_voxel_perfusion`] (a
    /// permeability by map, a flow direction or `k_along`, a permeability or viscosity that is not
    /// finite and positive, a pressure tag of the other mode or a required one missing, terminal
    /// conductances in the beads mode, a terminal ball smaller than a voxel), [`Grid::new`] and
    /// [`VesselGraph::rasterize`] (in the beads mode, those of the trees' topology and of the
    /// terminals); [`VoxelError::Contract`] for a root whose pressure neither the study (its
    /// tree's root tag) nor the vessel set gives, naming the tree and the tag, and for a terminal
    /// conductance total of a tree without terminals, naming the tree;
    /// [`VoxelError::Terminal`] naming the terminal
    /// for a bead that holds no voxel centre (its pressure would hold no voxel), a terminal ball
    /// below twice the terminal's vessel radius ([`well_conductance`]), a ball that holds no
    /// sample point of the voxels, and a ball that reaches no tissue (every voxel in it wholly
    /// lumen), whose well would couple to nothing.
    pub fn assemble(
        spec: &VoxelSpec,
        perfusion: &Perfusion,
        raw: &VesselTrees,
    ) -> Result<PerfusionProblem, VoxelError> {
        spec.validate()?;
        check_voxel_perfusion(spec, perfusion)?;
        let grid = Grid::new(spec.bounds_um, spec.voxel_um)?;
        let sigma = conductivity(perfusion);
        let (graph, points) = match spec.terminals {
            VoxelTerminals::Beads => {
                let empty = VesselGraph {
                    nodes: Vec::new(),
                    edges: Vec::new(),
                    roots: Vec::new(),
                    terminals: Vec::new(),
                };
                (empty, terminal_points(raw, &grid)?)
            }
            VoxelTerminals::Trees => (
                VesselGraph::rasterize(raw, &grid, perfusion.viscosity, Phase::Blood)?,
                Vec::new(),
            ),
        };
        let (capsules, bile) = if spec.carve_lumen {
            lumen_capsules(raw)?
        } else {
            (Vec::new(), Vec::new())
        };
        let fractions = Fractions::new(&grid, &capsules, &bile, spec.carve_lumen);
        let face_g = faces(&grid, &fractions, sigma);

        let problem = match spec.terminals {
            VoxelTerminals::Beads => {
                let held = (spec.terminals.tags().iter())
                    .map(|&tag| HeldBoundary {
                        tag: tag.into(),
                        pressure_pa: tag_pressure(perfusion, tag).expect(
                            "check_voxel_perfusion requires the pressures of the beads' tags",
                        ),
                        inflow: tag != "V_terminal",
                    })
                    .collect();
                let held_tag = beads(&grid, &points, spec.bead_um)?;
                PerfusionProblem {
                    grid,
                    face_g,
                    held_tag,
                    held,
                    wall_faces: Vec::new(),
                    wells: Arc::new(Wells::default()),
                    graph,
                    root_pa: Vec::new(),
                    fractions,
                    phase: Phase::Blood,
                    volume_source: None,
                    bile: None,
                }
            }
            VoxelTerminals::Trees => {
                // At least a voxel, check_voxel_perfusion checks.
                let ball_um = (spec.terminal_ball_um)
                    .expect("a trees scene has a terminal ball, VoxelSpec::validate checks");
                let terminal_g = terminal_conductances(&graph, perfusion)?;
                let wells = Wells::new(&grid, &graph, &fractions, sigma, ball_um, &terminal_g)?;
                let root_pa = root_pressures(&graph, perfusion)?;
                PerfusionProblem {
                    grid,
                    face_g,
                    held_tag: Vec::new(),
                    held: Vec::new(),
                    wall_faces: Vec::new(),
                    wells: Arc::new(wells),
                    graph,
                    root_pa,
                    fractions,
                    phase: Phase::Blood,
                    volume_source: None,
                    bile: None,
                }
            }
        };
        Ok(problem)
    }

    /// The bile's problem of the voxel grid `spec` and the vessel set `raw` beside the blood's
    /// problem `blood` of the same scene, with the study's `bile`: `blood`'s grid and tissue
    /// fractions (shared, [`PerfusionProblem::fractions`]); the graph of the biliary tree B
    /// ([`VesselGraph::rasterize`] of [`Phase::Bile`]) with the bile's viscosity; the faces'
    /// conductances of the bile phase's conductivity `sigma_b = k / viscosity`; a well at each of
    /// B's terminals, of the ball `bile.terminal_ball_um` (the scene's `mesh.terminal_ball_um`
    /// where it gives none) and the conductivity `sigma_b`, in series with B's share of
    /// `bile.terminal_conductance_total_um3_per_s_pa` where the study gives a total (by the rule of
    /// the blood's trees' totals); and each root of B at `bile.root_pressure_pa`. No volume source
    /// yet: the secretion comes with [`PerfusionProblem::with_secretion`], once the voxels that
    /// secrete are known ([`crate::bile::secreting`]). The faces and the wells run on the threads
    /// of the rayon pool it is called in, the same bit for bit on any number of them.
    ///
    /// Errors: those of [`contracts::check_bile`] (checked first), of [`VesselGraph::rasterize`]
    /// for B, of a total on a set without a terminal of B (naming the key and the tree), and of the
    /// wells (a ball below twice its vessel radius, a ball that reaches no tissue);
    /// [`VoxelError::Contract`] where `blood` is not a problem of the blood in the trees mode,
    /// where the vessel set has no tree B, naming it, and where B has no terminal, so that no
    /// tissue reaches a ball of one.
    pub fn assemble_bile(
        spec: &VoxelSpec,
        bile: &Bile,
        raw: &VesselTrees,
        blood: &PerfusionProblem,
    ) -> Result<PerfusionProblem, VoxelError> {
        check_bile(bile, spec)?;
        if blood.phase != Phase::Blood || spec.terminals != VoxelTerminals::Trees {
            return Err(invalid(
                "bile: the bile's problem is assembled beside the blood's problem of a scene of \
                 mesh.terminals 'trees'"
                    .into(),
            ));
        }
        let has_b =
            (raw.trees.iter()).any(|tree| tree.id == TreeId::B && !tree.segments.is_empty());
        if !has_b {
            return Err(invalid(format!(
                "bile: the vessel set {} has no biliary tree B (graphs/B.arrow), which drains the \
                 bile",
                spec.path.display()
            )));
        }
        let grid = blood.grid;
        let graph = VesselGraph::rasterize(raw, &grid, bile.viscosity, Phase::Bile)?;
        let mut terminal_g = HashMap::new();
        if let Some(total) = bile.terminal_conductance_total_um3_per_s_pa {
            terminal_g.insert(TreeId::B, terminal_share(&graph, TreeId::B, total)?);
        }
        if graph.terminals.is_empty() {
            return Err(invalid(
                "bile: no tissue voxel reaches a ball of a terminal of B: nothing can secrete"
                    .into(),
            ));
        }
        let sigma = bile.k / bile.viscosity;
        let fractions = blood.fractions.clone();
        let face_g = faces(&grid, &fractions, sigma);
        let ball_um = (bile.terminal_ball_um.or(spec.terminal_ball_um))
            .expect("a trees scene has a terminal ball, VoxelSpec::validate checks");
        let wells = Wells::new(&grid, &graph, &fractions, sigma, ball_um, &terminal_g)?;
        let root_pa = vec![bile.root_pressure_pa; graph.roots.len()];
        Ok(PerfusionProblem {
            grid,
            face_g,
            held_tag: Vec::new(),
            held: Vec::new(),
            wall_faces: Vec::new(),
            wells: Arc::new(wells),
            graph,
            root_pa,
            fractions,
            phase: Phase::Bile,
            volume_source: None,
            bile: Some(bile.clone()),
        })
    }

    /// The perfusion problem of the voxelized lobules `voxels` of the scene `spec` with the
    /// study's `perfusion`: the tissue's conductivity `sigma = k_across / viscosity` (a constant,
    /// the tissue isotropic), the voxels of the portal veins held at the pressure of `corner.tag`
    /// (an inflow) and those of the central veins at that of `centre.tag` (an outflow); no trees,
    /// no wells, no volume source. Each face between two voxels takes the harmonic mean of their
    /// tissue fractions, as [`PerfusionProblem::assemble`]'s, but a wall face
    /// ([`LobuleVoxels::wall_faces`]), whose conductance is `sigma h t_v / theta` for the free
    /// voxel's tissue fraction `t_v`: the pressure drop runs from its centre to the wall, `theta
    /// h` away, through its tissue. The faces run on the threads of the rayon pool it is called
    /// in, the same bit for bit on any number of them.
    ///
    /// Errors: those of [`contracts::check_lobule_perfusion`] (a permeability by map, a flow
    /// direction or `k_along`, a permeability or viscosity that is not finite and positive,
    /// terminal conductances, the pressure of a tag other than the two walls', a wall's missing,
    /// or the portal pressure not above the central one); [`VoxelError::Contract`] where `voxels`
    /// holds another number of voxels than its grid, a held tag other than 0,
    /// [`crate::lobule::PORTAL_VEIN`] and [`crate::lobule::CENTRAL_VEIN`], or wall faces that are
    /// not as [`LobuleVoxels::new`] makes them: keys not strictly ascending, a key whose voxel or
    /// neighbour lies outside the grid, a voxel that is not free or a neighbour that is not held,
    /// a `theta` outside `[MIN_THETA, 1]` ([`crate::lobule::MIN_THETA`]).
    pub fn assemble_lobule(
        voxels: &LobuleVoxels,
        spec: &LobuleSpec,
        perfusion: &Perfusion,
    ) -> Result<PerfusionProblem, VoxelError> {
        check_lobule_perfusion(perfusion, spec)?;
        let grid = voxels.grid;
        let n = grid.len();
        if voxels.fractions.len() != n || voxels.held_tag.len() != n {
            return Err(invalid(format!(
                "the lobules' voxels hold {} fractions and {} held tags for a grid of {n} voxels",
                voxels.fractions.len(),
                voxels.held_tag.len()
            )));
        }
        check_wall_faces(voxels)?;
        let sigma = conductivity(perfusion);
        let mut face_g = faces(&grid, &voxels.fractions, sigma);
        let [nx, ny, _] = grid.dims;
        let stride = [1, nx, nx * ny];
        for face in &voxels.wall_faces {
            let (v, k) = ((face.key / 6) as usize, (face.key % 6) as usize);
            // The face is kept at its lower voxel, towards `+d`.
            let (d, lower) = if k < 3 {
                (2 - k, v - stride[2 - k])
            } else {
                (k - 3, v)
            };
            face_g[d][lower] =
                wall_conductance(sigma, grid.voxel_um, voxels.fractions.tissue(v), face.theta);
        }
        let pressure = |tag: &str| {
            tag_pressure(perfusion, tag)
                .expect("check_lobule_perfusion requires both walls' pressures")
        };
        let held = vec![
            HeldBoundary {
                tag: spec.corner.tag.clone(),
                pressure_pa: pressure(&spec.corner.tag),
                inflow: true,
            },
            HeldBoundary {
                tag: spec.centre.tag.clone(),
                pressure_pa: pressure(&spec.centre.tag),
                inflow: false,
            },
        ];
        Ok(PerfusionProblem {
            grid,
            face_g,
            held_tag: voxels.held_tag.clone(),
            held,
            wall_faces: voxels.wall_faces.clone(),
            wells: Arc::new(Wells::default()),
            graph: VesselGraph {
                nodes: Vec::new(),
                edges: Vec::new(),
                roots: Vec::new(),
                terminals: Vec::new(),
            },
            root_pa: Vec::new(),
            fractions: voxels.fractions.clone(),
            phase: Phase::Blood,
            volume_source: None,
            bile: None,
        })
    }

    /// The boundary voxel `v` is held by ([`PerfusionProblem::held_tag`]): 0 for none, `k` for
    /// `held[k - 1]`.
    pub fn held_at(&self, v: usize) -> u8 {
        self.held_tag.get(v).copied().unwrap_or(0)
    }

    /// The pressure in Pa of the held voxels of the tag `tag` > 0 ([`PerfusionProblem::held`]).
    pub fn held_pa(&self, tag: u8) -> f64 {
        self.held[usize::from(tag) - 1].pressure_pa
    }

    /// The wall face of the key `key` ([`WallFace::key`]), where the problem has one.
    pub fn wall_face(&self, key: u64) -> Option<&WallFace> {
        (self
            .wall_faces
            .binary_search_by_key(&key, |face| face.key)
            .ok())
        .map(|at| &self.wall_faces[at])
    }

    /// The problem with the secretion of bile fluid at `rate_per_s` per s and um^3 of tissue
    /// (the study's `bile.secretion_per_s`, > 0) in the voxels of `secreting`
    /// ([`crate::bile::secreting`]), as its volume source ([`PerfusionProblem::volume_source`]):
    /// the bile's problem gains `rate_per_s` and closes the faces of its other voxels, so that
    /// the dry tissue holds no unknown but at the balls of B (elsewhere its bile pressure is NaN)
    /// rather than a block without an outlet; the blood's problem loses `rate_per_s` in the same
    /// voxels, the water the bile gains, and keeps its faces. The faces are closed one layer of
    /// voxels at a time on the threads of the rayon pool.
    pub fn with_secretion(mut self, secreting: &Secreting, rate_per_s: f64) -> PerfusionProblem {
        let bits = &secreting.voxels;
        let rate = match self.phase {
            Phase::Bile => {
                close_faces(&self.grid, &mut self.face_g, bits);
                rate_per_s
            }
            Phase::Blood => -rate_per_s,
        };
        self.volume_source = Some(VolumeSource {
            rate_per_s: rate,
            voxels: Some(Arc::clone(bits)),
        });
        self
    }

    /// The flow in um^3/s the volume source ([`PerfusionProblem::volume_source`]) brings into
    /// the domain: its sum over the voxels that are not held ([`VolumeSource::at`]), per brick
    /// ([`crate::reduce::grid_sum`]), the same on any number of threads; 0 without a source. The
    /// bile's secretion, and the blood's loss of it (negative). The one sum of it: the solve's
    /// balance takes it as the source's flow ([`crate::perfusion`]).
    pub fn volume_source_total(&self) -> f64 {
        let Some(source) = &self.volume_source else {
            return 0.0;
        };
        let fractions = &self.fractions;
        let volume = self.grid.voxel_um.powi(3);
        grid_sum::<Neumaier>(self.grid.dims, |v| {
            let v = v as usize;
            (self.held_at(v) == 0).then(|| source.at(v, fractions.tissue(v), volume))
        })
        .value()
    }
}

/// Closes each face of `face_g` on `grid` that has a voxel without its bit in `bits` on either
/// side (a bit per voxel, [`VolumeSource::voxels`]), one layer of voxels at a time on the
/// threads of the rayon pool. A face already closed stays closed, the upper faces of the box
/// among them: their voxel past the box, outside `bits`, is never read.
fn close_faces(grid: &Grid, face_g: &mut [Vec<f64>; 3], bits: &[u64]) {
    let [nx, ny, _] = grid.dims;
    debug_assert!(
        (face_g.iter().enumerate()).all(|(d, faces)| (0..grid.len())
            .all(|v| grid.ijk(v)[d] + 1 < grid.dims[d] || faces[v] == 0.0)),
        "a face on the upper boundary of the box is open"
    );
    let layer = nx * ny;
    let stride = [1, nx, layer];
    let on = |v: usize| (bits[v / 64] >> (v % 64)) & 1 == 1;
    for (d, faces) in face_g.iter_mut().enumerate() {
        faces
            .par_chunks_mut(layer)
            .enumerate()
            .for_each(|(k, out)| {
                for (n, g) in out.iter_mut().enumerate() {
                    let v = n + layer * k;
                    if *g != 0.0 && !(on(v) && on(v + stride[d])) {
                        *g = 0.0;
                    }
                }
            });
    }
}

/// The conductance in um^3/(s Pa) between a terminal node and the tissue of its ball: the flow
/// from the node per pressure difference between the node and the mean pressure of the ball.
///
/// `4 pi sigma / (1/r_w - 6/(5 ball_r))` for the tissue's conductivity `sigma` in um^2/(s Pa)
/// (`k_across / viscosity`), the lumen radius `r_w` of the terminal's vessel and the ball's
/// radius `ball_r`, both in um (docs/methods/voxel/perfusion.md, "The well conductance"). The
/// tissue around the terminal is taken as unbounded and homogeneous, and the flow `Q` of the
/// terminal is modelled by two sources, one for each end of the well:
///
/// - the voxels see the mean pressure of a source spread uniformly over the ball of radius `R`,
///   `Q (3 R^2 - r^2) / (8 pi sigma R^3)` inside it; its mean over the ball, `3 Q / (10 pi sigma
///   R)`, is the pressure `Q / (4 pi sigma r)` of a point source at `r_e = 5R/6`;
/// - the node sits at the opening of the terminal's vessel, where the flow leaves as from a point
///   source: its pressure is the point source's at the lumen radius `r_w`.
///
/// The conductance is therefore that of the spherical shell from `r_w` to `r_e` around a point
/// source, `Q / (p_node - mean)`: a well index in Peaceman's sense. Combining the two sources is
/// an assumption of the model, and `r_e = 5R/6` is exact only for the continuous mean over the
/// ball; on the grid that mean is approximated by the weighted voxels of the ball, which is where
/// the voxel size enters, so the conductance stops depending on it once the ball spans a few
/// voxels.
///
/// Errors: [`VoxelError::Contract`] for a `sigma`, `r_w` or `ball_r` that is not finite and
/// positive, and for a ball smaller than twice the lumen radius, naming both: the lumen of the
/// terminal fills a good share of so small a ball, and at `ball_r = 6/5 r_w` the conductance is
/// infinite.
pub fn well_conductance(sigma: f64, r_w: f64, ball_r: f64) -> Result<f64, VoxelError> {
    let invalid = |message: String| VoxelError::Contract(ContractError::Invalid(message));
    for (what, value) in [
        ("the conductivity", sigma),
        ("the lumen radius", r_w),
        ("the terminal ball", ball_r),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(format!(
                "{what} of a well must be finite and > 0, got {value}"
            )));
        }
    }
    if ball_r < 2.0 * r_w {
        return Err(invalid(format!(
            "the terminal ball of {ball_r} um is smaller than twice the lumen radius {r_w} um of \
             its vessel: mesh.terminal_ball_um (bile.terminal_ball_um for the terminals of B) \
             must be at least {} um",
            2.0 * r_w
        )));
    }
    Ok(4.0 * PI * sigma / (1.0 / r_w - 6.0 / (5.0 * ball_r)))
}

/// The conductance of each terminal of the blood's trees that have one in um^3/(s Pa): each
/// tree's total (`perfusion.terminal_conductance_total_um3_per_s_pa`) shared by its terminals in
/// `graph` ([`terminal_share`]).
///
/// Errors: [`VoxelError::Contract`] for a tree with a total but no terminal in `graph`, naming
/// the tree.
pub(crate) fn terminal_conductances(
    graph: &VesselGraph,
    perfusion: &Perfusion,
) -> Result<HashMap<TreeId, f64>, VoxelError> {
    (perfusion.terminal_conductance_total_um3_per_s_pa.iter())
        .map(|(&tree, &total)| {
            let tree = tree_id(tree);
            Ok((tree, terminal_share(graph, tree, total)?))
        })
        .collect()
}

/// The conductance in um^3/(s Pa) of each terminal of `tree` in `graph` given the tree's
/// `total`: `total / T` over the tree's `T` terminals, so that one total holds for vessel sets
/// of any density. The one rule for every tree's total, A, P and V of the blood
/// ([`terminal_conductances`]) and B of the bile (`bile.terminal_conductance_total_um3_per_s_pa`).
///
/// Errors: [`VoxelError::Contract`] if `graph` has no terminal of `tree`, naming the study's key
/// and the tree.
pub(crate) fn terminal_share(
    graph: &VesselGraph,
    tree: TreeId,
    total: f64,
) -> Result<f64, VoxelError> {
    let count = (graph.terminals.iter())
        .filter(|terminal| terminal.tree == tree)
        .count();
    if count == 0 {
        let key = match tree {
            TreeId::B => "bile.terminal_conductance_total_um3_per_s_pa",
            TreeId::A | TreeId::P | TreeId::V => {
                "perfusion.terminal_conductance_total_um3_per_s_pa"
            }
        };
        return Err(invalid(format!(
            "{key}: tree '{}' has a total but the vessel set has no terminal of it",
            tree.letter()
        )));
    }
    Ok(total / count as f64)
}

/// The vessel set's tree of a blood tree of the study.
fn tree_id(tree: TerminalTree) -> TreeId {
    match tree {
        TerminalTree::A => TreeId::A,
        TerminalTree::P => TreeId::P,
        TerminalTree::V => TreeId::V,
    }
}

/// A [`VoxelError::Contract`] error with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

/// The tissue's conductivity `k_across / viscosity` in um^2/(s Pa), of a perfusion
/// [`check_voxel_perfusion`] took: a constant, finite and positive `k_across`.
fn conductivity(perfusion: &Perfusion) -> f64 {
    let Coefficient::Constant(k) = perfusion.k_across else {
        unreachable!("check_voxel_perfusion refuses a permeability by map");
    };
    k / perfusion.viscosity
}

/// The study's pressure of `tag` in Pa, where it gives one.
fn tag_pressure(perfusion: &Perfusion, tag: &str) -> Option<f64> {
    (perfusion.boundaries.iter())
        .find(|b| b.tag == tag)
        .map(|b| b.pressure)
}

/// Checks the held tags and the wall faces of `voxels` before the perfusion reads them: every
/// held tag 0, [`crate::lobule::PORTAL_VEIN`] or [`crate::lobule::CENTRAL_VEIN`]; the faces'
/// keys strictly ascending ([`PerfusionProblem::wall_face`] and the device's plan search them),
/// each `6 v + k` of a voxel `v` of the grid towards a neighbour `w` in the grid along the
/// direction `k` (-z, -y, -x, +x, +y, +z), `v` free (some tissue, not held) and `w` held; each
/// `theta` in `[MIN_THETA, 1]` ([`crate::lobule::MIN_THETA`]).
///
/// Errors: [`VoxelError::Contract`] naming the first voxel or face that breaks a rule.
fn check_wall_faces(voxels: &LobuleVoxels) -> Result<(), VoxelError> {
    use crate::lobule::{CENTRAL_VEIN, MIN_THETA, PORTAL_VEIN};
    let grid = voxels.grid;
    let dims = grid.dims;
    let stride = [1, dims[0], dims[0] * dims[1]];
    let known = |t: u8| t == 0 || t == PORTAL_VEIN || t == CENTRAL_VEIN;
    if let Some(v) = voxels.held_tag.iter().position(|&t| !known(t)) {
        return Err(invalid(format!(
            "the lobules' voxel {v} has the held tag {}: 0, {PORTAL_VEIN} (a portal vein) or \
             {CENTRAL_VEIN} (a central vein)",
            voxels.held_tag[v]
        )));
    }
    let free = |v: usize| voxels.held_tag[v] == 0 && voxels.fractions.tissue(v) > 0.0;
    for (f, face) in voxels.wall_faces.iter().enumerate() {
        let what = || format!("the lobules' wall face {f} (key {})", face.key);
        if f > 0 && face.key <= voxels.wall_faces[f - 1].key {
            return Err(invalid(format!(
                "{}: the wall faces are not sorted by their keys, each above the one before",
                what()
            )));
        }
        let (v, k) = ((face.key / 6) as usize, (face.key % 6) as usize);
        let (axis, below) = if k < 3 { (2 - k, true) } else { (k - 3, false) };
        let neighbour = (v < grid.len()).then(|| grid.ijk(v)[axis]).and_then(|at| {
            if below {
                (at > 0).then(|| v - stride[axis])
            } else {
                (at + 1 < dims[axis]).then(|| v + stride[axis])
            }
        });
        let Some(w) = neighbour else {
            return Err(invalid(format!(
                "{}: its voxel or the neighbour it faces lies outside the grid of {dims:?} voxels",
                what()
            )));
        };
        if !free(v) {
            return Err(invalid(format!(
                "{}: its voxel {v} is not free (held, or without tissue)",
                what()
            )));
        }
        if voxels.held_tag[w] == 0 {
            return Err(invalid(format!(
                "{}: the voxel {w} it faces is not held",
                what()
            )));
        }
        if !(face.theta >= MIN_THETA && face.theta <= 1.0) {
            return Err(invalid(format!(
                "{}: theta {} outside [{MIN_THETA}, 1]",
                what(),
                face.theta
            )));
        }
    }
    Ok(())
}

/// The conductance in um^3/(s Pa) of a wall face ([`WallFace`]) of a free voxel of the tissue
/// fraction `t_v`, the wall `theta h` from its centre: `sigma h t_v / theta` for the tissue's
/// conductivity `sigma` and the voxel edge `h` (`sigma A / (theta h)` with `A = h^2`, through
/// the voxel's share of tissue).
pub(crate) fn wall_conductance(sigma: f64, h: f64, t_v: f32, theta: f32) -> f64 {
    sigma * h * f64::from(t_v) / f64::from(theta)
}

/// The harmonic mean of two tissue fractions, 0 where either is 0.
pub(crate) fn harmonic_mean(a: f64, b: f64) -> f64 {
    if a > 0.0 && b > 0.0 {
        2.0 * a * b / (a + b)
    } else {
        0.0
    }
}

/// The conductances of the faces towards `+x`, `+y` and `+z` of each voxel
/// ([`PerfusionProblem::face_g`]), one layer of voxels (one `k`) at a time on the threads of the
/// rayon pool.
fn faces(grid: &Grid, fractions: &Fractions, sigma: f64) -> [Vec<f64>; 3] {
    let [nx, ny, _] = grid.dims;
    let layer = nx * ny;
    let stride = [1, nx, layer];
    // `sigma A / dx` with `A = dx^2`.
    let open = sigma * grid.voxel_um;
    std::array::from_fn(|d| {
        let mut g = vec![0.0; grid.len()];
        g.par_chunks_mut(layer).enumerate().for_each(|(k, out)| {
            for (n, face) in out.iter_mut().enumerate() {
                let index = n + layer * k;
                if grid.ijk(index)[d] + 1 == grid.dims[d] {
                    continue;
                }
                let (a, b) = (fractions.tissue(index), fractions.tissue(index + stride[d]));
                *face = open * harmonic_mean(f64::from(a), f64::from(b));
            }
        });
        g
    })
}

/// The value of [`PerfusionProblem::held_tag`] of a voxel in an arterial bead.
pub const ARTERIAL_BEAD: u8 = 1;

/// The value of [`PerfusionProblem::held_tag`] of a voxel in a portal bead.
pub const PORTAL_BEAD: u8 = 2;

/// The value of [`PerfusionProblem::held_tag`] of a voxel in a venous bead.
pub const VENOUS_BEAD: u8 = 3;

/// The code of a tree in [`PerfusionProblem::held_tag`].
fn bead_code(tree: TreeId) -> u8 {
    match tree {
        TreeId::A => ARTERIAL_BEAD,
        TreeId::P => PORTAL_BEAD,
        TreeId::V => VENOUS_BEAD,
        TreeId::B => unreachable!("the beads are of the blood's terminals alone"),
    }
}

/// The tag of the bead of each voxel of `grid` ([`PerfusionProblem::held_tag`]) with the beads
/// of `terminals`.
fn beads(
    grid: &Grid,
    terminals: &[TerminalPoint],
    bead_um: Option<f64>,
) -> Result<Vec<u8>, VoxelError> {
    let mut bead_tag = vec![0u8; grid.len()];
    // The signed distance from each bead voxel's centre to the surface of its bead.
    let mut depth: HashMap<usize, f64> = HashMap::new();
    for terminal in terminals {
        let code = bead_code(terminal.tree);
        let r = bead_um.unwrap_or(0.0).max(terminal.radius_um);
        let bead = Capsule {
            a: terminal.at_um,
            b: terminal.at_um,
            r,
        };
        let mut centres = 0;
        if let Some([along_x, along_y, along_z]) = voxel_ranges(grid, &bead) {
            for k in along_z {
                for j in along_y.clone() {
                    for i in along_x.clone() {
                        let index = grid.index([i, j, k]);
                        let d = bead.distance(grid.centre_um([i, j, k]));
                        if d > 0.0 {
                            continue;
                        }
                        centres += 1;
                        if depth.get(&index).is_none_or(|&other| d < other) {
                            depth.insert(index, d);
                            bead_tag[index] = code;
                        }
                    }
                }
            }
        }
        if centres == 0 {
            return Err(VoxelError::Terminal {
                tree: terminal.tree,
                at_um: terminal.at_um,
                message: format!(
                    "its bead of radius {r} um holds no voxel centre of the grid of {} um voxels: \
                     raise bead_um",
                    grid.voxel_um
                ),
            });
        }
    }
    Ok(bead_tag)
}

/// The study's name of `tree`, a tree of the blood with terminals; `None` for the biliary tree,
/// whose terminals are the bile's, which the study's blood terminals do not name.
pub fn terminal_tree(tree: TreeId) -> Option<TerminalTree> {
    match tree {
        TreeId::A => Some(TerminalTree::A),
        TreeId::P => Some(TerminalTree::P),
        TreeId::V => Some(TerminalTree::V),
        TreeId::B => None,
    }
}

/// The pressure at each root of `graph` ([`PerfusionProblem::root_pa`]).
fn root_pressures(graph: &VesselGraph, perfusion: &Perfusion) -> Result<Vec<f64>, VoxelError> {
    (graph.roots.iter())
        .map(|root| {
            let letter = root.tree.letter();
            let tag = format!("{letter}_root");
            tag_pressure(perfusion, &tag)
                .or(root.pressure_pa)
                .filter(|p| p.is_finite())
                .ok_or_else(|| {
                    invalid(format!(
                        "tree {letter}: no pressure at its root, which the vessel set states \
                         none of (or none finite): give it as '{tag}' in perfusion.boundaries"
                    ))
                })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use vessels::TreeId;

    use super::terminal_share;
    use crate::VesselGraph;
    use crate::graph::GraphTerminal;

    /// A graph of nothing but terminals of `trees`.
    fn terminals_of(trees: &[TreeId]) -> VesselGraph {
        VesselGraph {
            nodes: Vec::new(),
            edges: Vec::new(),
            roots: Vec::new(),
            terminals: (trees.iter().enumerate())
                .map(|(row, &tree)| GraphTerminal {
                    tree,
                    row,
                    node: 0,
                    at_um: [0.0; 3],
                    radius_um: 10.0,
                    pressure_pa: None,
                    flow_um3_per_s: None,
                })
                .collect(),
        }
    }

    #[test]
    fn every_trees_total_is_shared_by_its_own_terminals() {
        use TreeId::{A, B, P, V};
        let graph = terminals_of(&[A, B, P, B, A, B, V, A, B]);
        for (tree, count) in [(A, 3.0), (P, 1.0), (V, 1.0), (B, 4.0)] {
            assert_eq!(terminal_share(&graph, tree, 6.0e7).unwrap(), 6.0e7 / count);
        }
    }

    #[test]
    fn a_total_of_a_tree_without_terminals_is_refused_naming_its_key_and_tree() {
        let blood = terminals_of(&[TreeId::A, TreeId::P, TreeId::V]);
        assert_eq!(
            terminal_share(&blood, TreeId::B, 1.0)
                .unwrap_err()
                .to_string(),
            "bile.terminal_conductance_total_um3_per_s_pa: tree 'B' has a total but the vessel \
             set has no terminal of it"
        );
        let bile = terminals_of(&[TreeId::B]);
        assert_eq!(
            terminal_share(&bile, TreeId::V, 1.0)
                .unwrap_err()
                .to_string(),
            "perfusion.terminal_conductance_total_um3_per_s_pa: tree 'V' has a total but the \
             vessel set has no terminal of it"
        );
    }
}
