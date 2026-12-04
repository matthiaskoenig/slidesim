//! The steady perfusion problem on the voxels: the conductances of the tissue's faces, the
//! voxels the beads hold at their pressure, the wells by which the terminals of the trees
//! exchange with the tissue, and the pressures at the roots of the trees.
//!
//! The unknowns are a pressure per voxel (Darcy flow in the tissue, cell centred) and, in the
//! trees mode, a pressure per vessel node of the graph ([`VesselGraph`], Poiseuille flow along
//! its edges). The domain's faces carry no flux. In the beads mode ([`VoxelTerminals::Beads`])
//! the voxels of the beads are Dirichlet voxels at their tree's terminal pressure and there are
//! no vessel nodes; in the trees mode ([`VoxelTerminals::Trees`]) each root of a tree is a
//! Dirichlet point at its root pressure and each terminal node is coupled to the voxels of a
//! ball around it by a well ([`Well`]).

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use contracts::{Coefficient, ContractError, Perfusion, TerminalTree, VoxelSpec, VoxelTerminals};
use rayon::prelude::*;
use vessels::{Capsule, TreeId, VesselTrees};

use crate::fractions::{SAMPLES, samples_inside, voxel_ranges};
use crate::graph::{TerminalPoint, lumen_capsules, terminal_points};
use crate::{Fractions, GraphTerminal, Grid, VesselGraph, VoxelError};

/// The coupling of one terminal node of a tree to the tissue voxels of the ball around its
/// terminal point (trees mode).
///
/// The node exchanges with voxel `voxels[n]` through the conductance `g[n]`, `G w_n` for the
/// conductance `G` of the terminal and the voxel's weight `w_n`. `G` is the well conductance
/// ([`well_conductance`]), or, where the study gives the terminals of the tree a conductance
/// `G_t` (`perfusion.terminal_conductance_um3_per_s_pa`, the vessels below the terminal the tree
/// does not resolve), the two in series, `1 / (1 / G_well + 1 / G_t)`. The weight `w_n` is the
/// voxel's overlap with the ball, the share of its [`crate::fractions::SAMPLES_PER_AXIS`] cubed
/// samples within the ball's radius of the terminal point (as [`Fractions`] samples the lumen),
/// times its tissue fraction, normalised to sum 1 over the ball. Voxels of weight 0, outside the
/// ball or wholly lumen, are left out, and the part of a ball beyond the box faces holds no
/// voxel, so the weights of a ball the box or the lumen cut are renormalised over its tissue
/// voxels and `g` always sums to `G`. Balls of terminals close to each other overlap: each lists
/// the voxels they share, and their exchanges add.
#[derive(Debug, Clone, PartialEq)]
pub struct Well {
    /// The terminal, by its index in [`VesselGraph::terminals`].
    pub terminal: u32,
    /// The terminal's node, by its index in [`VesselGraph::nodes`].
    pub node: u32,
    /// The voxels of the ball the node exchanges with, by their linear index ([`Grid::index`]),
    /// ascending.
    pub voxels: Vec<u32>,
    /// The conductance between the node and each voxel of `voxels`, in um^3/(s Pa).
    pub g: Vec<f64>,
}

/// The steady perfusion problem of a voxel scene: the coefficients of the pressure system, built
/// once per run by [`PerfusionProblem::assemble`].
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
    /// voxel closes its faces, as carving the lumen does in the finite elements.
    pub face_g: [Vec<f64>; 3],
    /// The pressure in Pa of the beads of each tag of [`PerfusionProblem::bead_tag`], indexed by
    /// the tag: NaN at 0 (no bead, a free voxel), then the study's pressures of `A_terminal`,
    /// `P_terminal` and `V_terminal`. A bead voxel `i` is held at `bead_pa[bead_tag[i]]`. All NaN
    /// in the trees mode, which has no beads.
    pub bead_pa: [f64; 4],
    /// The bead each voxel lies in, by the tree of its terminal: 0 none, 1 arterial, 2 portal, 3
    /// venous. A voxel lies in a bead when its centre lies within the bead's radius of the
    /// terminal point, the radius `bead_um` raised to the terminal's vessel radius as the finite
    /// elements' beads; a voxel in the beads of several terminals takes the one whose surface is
    /// farthest from its centre (the terminal nearest it, the beads of one radius), the first of
    /// equals in the order of the terminals. A value per voxel in the beads mode; empty in the
    /// trees mode, where empty means no beads: every voxel is free.
    pub bead_tag: Vec<u8>,
    /// The well of each terminal of the trees, in the order of [`VesselGraph::terminals`]; none
    /// in the beads mode.
    pub wells: Vec<Well>,
    /// The trees as a graph of vessel pieces. Empty in the beads mode, which does not simulate
    /// the trees.
    pub graph: VesselGraph,
    /// The pressure in Pa at each root of [`VesselGraph::roots`], in their order: the study's
    /// pressure of the tree's root tag (`A_root`, `P_root`, `V_root`) where it gives one, else the
    /// root's pressure in the vessel set ([`crate::Root::pressure_pa`]). Empty in the beads mode.
    pub root_pa: Vec<f64>,
    /// The voxels' lumen and tissue fractions: the trees' lumen carved where the scene asks for
    /// it ([`VoxelSpec::carve_lumen`]), else tissue 1 everywhere.
    pub fractions: Fractions,
}

impl PerfusionProblem {
    /// The perfusion problem of the voxel grid `spec` with the vessel set `raw` and the study's
    /// `perfusion`: its conductivity (`k_across / viscosity`, a constant: the voxel engine takes
    /// no permeability by map and no flow direction) and the pressures of its tags.
    ///
    /// The trees mode rasterizes the graph of the trees ([`VesselGraph::rasterize`]); the beads
    /// mode places only the terminals on the trees, for the points and the vessel radii of its
    /// beads, with the same checks of the trees and of the terminals and the same radius as the
    /// graph's terminals ([`GraphTerminal`]). The voxels' fractions, the faces and the wells
    /// run on the threads of the rayon pool `assemble` is called in (`ThreadPool::install`; the
    /// global pool outside one), and the problem is the same bit for bit on any number of them.
    ///
    /// Errors: those of [`VoxelSpec::validate`], [`Grid::new`] and [`VesselGraph::rasterize`] (in
    /// the beads mode, those of the trees' topology and of the terminals);
    /// [`VoxelError::Contract`] for a permeability by map, a flow direction or `k_along`, a
    /// permeability or viscosity that is not finite and positive, a pressure of the beads mode's
    /// tags that the study does not give, terminal conductances in the beads mode, a terminal
    /// ball smaller than a voxel (a well spreads over a ball of voxels), and a root whose pressure
    /// neither the study (its tree's root tag) nor the vessel set gives, naming the tree and the
    /// tag; [`VoxelError::Terminal`] naming the terminal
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
        let grid = Grid::new(spec.bounds_um, spec.voxel_um)?;
        let sigma = conductivity(perfusion)?;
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
                VesselGraph::rasterize(raw, &grid, perfusion.viscosity)?,
                Vec::new(),
            ),
        };
        let capsules = if spec.carve_lumen {
            lumen_capsules(raw)?
        } else {
            Vec::new()
        };
        let fractions = Fractions::new(&grid, &capsules, spec.carve_lumen);
        let face_g = faces(&grid, &fractions.tissue, sigma);

        let problem = match spec.terminals {
            VoxelTerminals::Beads => {
                if !perfusion.terminal_conductance_um3_per_s_pa.is_empty() {
                    return Err(invalid(
                        "perfusion.terminal_conductance_um3_per_s_pa: mesh.terminals \"beads\" \
                         holds its terminals at the beads' pressures, without wells for a \
                         conductance in series with; it is read in the trees mode alone"
                            .into(),
                    ));
                }
                let mut bead_pa = [f64::NAN; 4];
                for (pa, tag) in bead_pa[1..].iter_mut().zip(spec.terminals.tags()) {
                    *pa = tag_pressure(perfusion, tag).ok_or_else(|| {
                        invalid(format!(
                            "perfusion.boundaries: mesh.terminals \"beads\" needs the pressure \
                             of '{tag}'"
                        ))
                    })?;
                }
                let bead_tag = beads(&grid, &points, spec.bead_um)?;
                PerfusionProblem {
                    grid,
                    face_g,
                    bead_pa,
                    bead_tag,
                    wells: Vec::new(),
                    graph,
                    root_pa: Vec::new(),
                    fractions,
                }
            }
            VoxelTerminals::Trees => {
                let ball_um = (spec.terminal_ball_um)
                    .expect("a trees scene has a terminal ball, VoxelSpec::validate checks");
                if ball_um < grid.voxel_um {
                    return Err(invalid(format!(
                        "mesh.terminal_ball_um {ball_um} um is smaller than mesh.voxel_um {} um: \
                         a terminal's well spreads over a ball of voxels, so the ball spans at \
                         least a voxel",
                        grid.voxel_um
                    )));
                }
                let terminal_g = &perfusion.terminal_conductance_um3_per_s_pa;
                let wells = wells(&grid, &graph, &fractions.tissue, sigma, ball_um, terminal_g)?;
                let root_pa = root_pressures(&graph, perfusion)?;
                PerfusionProblem {
                    grid,
                    face_g,
                    bead_pa: [f64::NAN; 4],
                    bead_tag: Vec::new(),
                    wells,
                    graph,
                    root_pa,
                    fractions,
                }
            }
        };
        Ok(problem)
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
             its vessel: mesh.terminal_ball_um must be at least {} um",
            2.0 * r_w
        )));
    }
    Ok(4.0 * PI * sigma / (1.0 / r_w - 6.0 / (5.0 * ball_r)))
}

/// A [`VoxelError::Contract`] error with `message`.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(message))
}

/// The tissue's conductivity `k_across / viscosity` in um^2/(s Pa). An error for a permeability
/// by map, a flow direction or a `k_along`, which the voxel engine does not take (its tissue is
/// isotropic), and for a permeability or a viscosity that is not finite and positive: `assemble`
/// takes the perfusion as it is, not only as `Study::load` checks it.
fn conductivity(perfusion: &Perfusion) -> Result<f64, VoxelError> {
    let Coefficient::Constant(k) = perfusion.k_across else {
        return Err(invalid(
            "perfusion.k_across: the voxel engine takes a constant permeability, not a table \
             over a map"
                .into(),
        ));
    };
    if perfusion.direction.is_some() {
        return Err(invalid(
            "perfusion.direction: the voxel engine takes an isotropic permeability, k_across, \
             and no flow direction"
                .into(),
        ));
    }
    if perfusion.k_along.is_some() {
        return Err(invalid(
            "perfusion.k_along: the voxel engine takes an isotropic permeability, k_across, and \
             no permeability along a flow direction"
                .into(),
        ));
    }
    for (what, value) in [
        ("perfusion.k_across", k),
        ("perfusion.viscosity", perfusion.viscosity),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(format!(
                "{what} must be finite and > 0, got {value}"
            )));
        }
    }
    Ok(k / perfusion.viscosity)
}

/// The study's pressure of `tag` in Pa, where it gives one.
fn tag_pressure(perfusion: &Perfusion, tag: &str) -> Option<f64> {
    (perfusion.boundaries.iter())
        .find(|b| b.tag == tag)
        .map(|b| b.pressure)
}

/// The harmonic mean of two tissue fractions, 0 where either is 0.
fn harmonic_mean(a: f64, b: f64) -> f64 {
    if a > 0.0 && b > 0.0 {
        2.0 * a * b / (a + b)
    } else {
        0.0
    }
}

/// The conductances of the faces towards `+x`, `+y` and `+z` of each voxel
/// ([`PerfusionProblem::face_g`]), one layer of voxels (one `k`) at a time on the threads of the
/// rayon pool.
fn faces(grid: &Grid, tissue: &[f32], sigma: f64) -> [Vec<f64>; 3] {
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
                let (a, b) = (tissue[index], tissue[index + stride[d]]);
                *face = open * harmonic_mean(f64::from(a), f64::from(b));
            }
        });
        g
    })
}

/// The code of a tree in [`PerfusionProblem::bead_tag`].
fn bead_code(tree: TreeId) -> u8 {
    match tree {
        TreeId::A => 1,
        TreeId::P => 2,
        TreeId::V => 3,
        TreeId::B => unreachable!("the biliary tree has no terminals in the graph"),
    }
}

/// The tag of the bead of each voxel of `grid` ([`PerfusionProblem::bead_tag`]) with the beads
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

/// The well of each terminal of `graph` ([`Well`]), with the conductance of its tree's
/// terminals in series where `terminal_g` gives one, a terminal per task on the threads of the
/// rayon pool; the error of the first terminal in their order that has one.
fn wells(
    grid: &Grid,
    graph: &VesselGraph,
    tissue: &[f32],
    sigma: f64,
    ball_um: f64,
    terminal_g: &BTreeMap<TerminalTree, f64>,
) -> Result<Vec<Well>, VoxelError> {
    let wells: Vec<Result<Well, VoxelError>> = (graph.terminals.par_iter().enumerate())
        .map(|(t, terminal)| {
            let series = terminal_tree(terminal.tree).and_then(|tree| terminal_g.get(&tree));
            let series = series.copied();
            well(grid, t as u32, terminal, tissue, sigma, ball_um, series)
        })
        .collect();
    wells.into_iter().collect()
}

/// The study's name of `tree`, a tree with terminals; `None` for the biliary tree, which has
/// none.
pub fn terminal_tree(tree: TreeId) -> Option<TerminalTree> {
    match tree {
        TreeId::A => Some(TerminalTree::A),
        TreeId::P => Some(TerminalTree::P),
        TreeId::V => Some(TerminalTree::V),
        TreeId::B => None,
    }
}

/// The well of `terminal`, the terminal `t` of the graph, with the terminal conductance `series`
/// in series with its well conductance where there is one: the well's conductances sum to `1 /
/// (1 / G + 1 / series)`, split over its voxels by the same weights.
fn well(
    grid: &Grid,
    t: u32,
    terminal: &GraphTerminal,
    tissue: &[f32],
    sigma: f64,
    ball_um: f64,
    series: Option<f64>,
) -> Result<Well, VoxelError> {
    let error = |message: String| VoxelError::Terminal {
        tree: terminal.tree,
        at_um: terminal.at_um,
        message,
    };
    let g_well =
        well_conductance(sigma, terminal.radius_um, ball_um).map_err(|e| error(e.to_string()))?;
    let g_total = match series {
        Some(g_terminal) => 1.0 / (1.0 / g_well + 1.0 / g_terminal),
        None => g_well,
    };
    let ball = Capsule {
        a: terminal.at_um,
        b: terminal.at_um,
        r: ball_um,
    };
    let mut voxels = Vec::new();
    let mut weights = Vec::new();
    let mut samples = 0;
    // The terminal lies in the closed box, so its ball meets the grid.
    if let Some([along_x, along_y, along_z]) = voxel_ranges(grid, &ball) {
        for k in along_z {
            for j in along_y.clone() {
                for i in along_x.clone() {
                    let index = grid.index([i, j, k]);
                    let inside = samples_inside(grid, &ball, [i, j, k]).count_ones();
                    samples += inside;
                    let w = f64::from(inside) / SAMPLES as f64 * f64::from(tissue[index]);
                    if w > 0.0 {
                        voxels.push(index as u32);
                        weights.push(w);
                    }
                }
            }
        }
    }
    if samples == 0 {
        return Err(error(format!(
            "its ball of {ball_um} um holds no sample point of the {h} um voxels: make \
             terminal_ball_um at least {h} um, the voxel size",
            h = grid.voxel_um
        )));
    }
    let sum: f64 = weights.iter().sum();
    if sum == 0.0 {
        return Err(error(format!(
            "its ball of {ball_um} um reaches no tissue: every voxel in it is wholly lumen"
        )));
    }
    let g = weights.iter().map(|w| g_total * w / sum).collect();
    Ok(Well {
        terminal: t,
        node: terminal.node,
        voxels,
        g,
    })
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
    use super::*;

    #[test]
    fn a_ball_holding_no_sample_is_an_error_naming_the_terminal() {
        // A ball of 10 um at a corner of voxels of 100 um, whose nearest samples lie 12.5 um
        // away along each axis: `assemble` refuses a ball below the voxel size before, so the
        // well is asked for directly.
        let grid = Grid::new([[0.0; 3], [400.0; 3]], 100.0).unwrap();
        let terminal = GraphTerminal {
            tree: TreeId::P,
            node: 0,
            at_um: [200.0; 3],
            radius_um: 4.0,
            pressure_pa: None,
            flow_um3_per_s: None,
        };
        let tissue = vec![1.0; grid.len()];
        let error = well(&grid, 0, &terminal, &tissue, 1.0, 10.0, None).unwrap_err();
        let VoxelError::Terminal { tree, at_um, .. } = &error else {
            panic!("{error}");
        };
        assert_eq!((*tree, *at_um), (TreeId::P, [200.0; 3]));
        let message = error.to_string();
        assert!(message.contains("no sample"), "{message}");
        assert!(
            message.contains("10 um") && message.contains("100 um"),
            "{message}"
        );
    }
}
