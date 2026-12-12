//! The routes of the trees ([`Routes::build`]): from each inlet a depth-first walk along the
//! flows of a [`TreeGraph`] to every outlet it reaches, each route with its share of the inlet's
//! flow, its prefix weight in 63-bit fixed point and its delay `tau = sum S / q_in` over its
//! pieces; and each piece's blocks, the contiguous ranges of the routes through it with the
//! window of the routes' delays the piece holds.

use std::ops::Range;

use contracts::ContractError;
use vessels::TreeId;

use crate::VoxelError;
use crate::trees::TreeGraph;

/// The whole of an inlet's packet in the prefix weights' fixed point, 2^63: the last route of
/// every inlet has this prefix.
pub const PREFIX_ONE: u64 = 1 << 63;

/// Where a route begins or ends: a root of the graph or the well of a terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// A root, by its boundary ([`crate::trees::GraphRoot::boundary`]).
    Root {
        /// The root's boundary, by its index in the transport plan's boundaries.
        boundary: u32,
    },
    /// The well of a terminal, whose links reach the tissue.
    Well {
        /// The well, by its index in [`TreeGraph::wells`].
        well: u32,
    },
}

/// Where a field enters a tree: a root with an inflow, or a well whose ball drains the tissue
/// into its piece.
#[derive(Debug, Clone, PartialEq)]
pub struct Inlet {
    /// The root or the well.
    pub end: End,
    /// The tree of its piece.
    pub tree: TreeId,
    /// Whether it takes its packets from the tissue (a well), not from a root.
    pub tissue: bool,
    /// The flow into its piece in um^3/s, above 0: the root's flow or the well's `into`.
    pub flow: f64,
    /// Its routes, by their indices in [`Routes::routes`], in depth-first order.
    pub routes: Range<u32>,
}

/// The path along the flows from an inlet to an outlet, a plug flow that carries the inlet's
/// packets to the outlet after the delay `tau`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Route {
    /// The inlet, by its index in [`Routes::inlets`].
    pub inlet: u32,
    /// The outlet, by its index in [`Routes::outlets`].
    pub outlet: u32,
    /// The share of the inlet's flow that reaches the outlet: the product over the route's
    /// pieces of the share of each piece's out-flow it takes.
    pub share: f64,
    /// The cumulative share of the inlet's routes up to and including this one times
    /// [`PREFIX_ONE`], the double sum rounded once; the inlet's last route's exactly
    /// [`PREFIX_ONE`].
    pub prefix: u64,
    /// The delay in s, the sum over the route's pieces of each one's own transit
    /// ([`RoutePiece::own`]), the inlet's and the outlet's pieces included. A route from the
    /// tissue to the tissue whose delay is below a step is taken at one step (lagged).
    pub tau: f64,
    /// Whether the route runs from a tissue inlet to a tissue outlet (both wells).
    pub tissue_to_tissue: bool,
}

/// Where a field leaves a tree: a well whose links feed the tissue, or a root with an outflow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outlet {
    /// The root or the well.
    pub end: End,
    /// The tree of its piece.
    pub tree: TreeId,
    /// Whether it gives its packets to the tissue (a well), not to a root.
    pub tissue: bool,
    /// The flow out of its piece in um^3/s, above 0: the root's outflow or the well's `out`.
    pub flow: f64,
}

/// The window of the delays of a block's routes a piece holds: route `r`'s packets whose age
/// lies in `[start_r, start_r + own)`, [`RoutePiece::own`] the piece's own transit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Window {
    /// The routes share their inlet: each one's window starts at this delay in s from the inlet
    /// to the piece's inflow end.
    FromInlet(f64),
    /// The routes share their outlet: route `r`'s window starts at `tau_r` less this delay in s
    /// from the piece's inflow end to the outlet (the piece's own transit and those of the
    /// pieces after it).
    ToOutlet(f64),
}

/// A contiguous range of the routes through a piece that share an inlet or an outlet.
#[derive(Debug, Clone, PartialEq)]
pub struct PieceBlock {
    /// The routes, by their indices in [`Routes::routes`].
    pub routes: Range<u32>,
    /// Where each route's window in the piece starts.
    pub window: Window,
}

/// A piece of the routes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutePiece {
    /// The piece's lumen volume in um^3 ([`crate::trees::GraphPiece::storage_um3`]).
    pub storage_um3: f64,
    /// Its own transit in s, its storage over its in-flow `S / q_in`; [`f64::INFINITY`] where no
    /// route runs through it (a dead end, a piece no flow reaches): it keeps the field's initial
    /// value.
    pub own: f64,
}

/// The routes of the trees of a phase, built on the host from its flows in double, the same for
/// every precision ([`Routes::build`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Routes {
    /// The inlets, each component of the graph depth-first from its first root (the roots in
    /// their order, then the pieces without one), at each piece its roots, then its wells: the
    /// inlets upstream of any piece of a converging tree are contiguous.
    pub inlets: Vec<Inlet>,
    /// The routes, inlet after inlet, each inlet's in depth-first order: at each piece its own
    /// outlets (its roots, then its wells), then the edges out of it in the order of the edges.
    pub routes: Vec<Route>,
    /// The outlets, in the order of the inlets' walk over the components ([`Routes::inlets`]).
    pub outlets: Vec<Outlet>,
    /// The routes of each outlet, ascending, outlet after outlet ([`Routes::outlet_offsets`]).
    pub outlet_routes: Vec<u32>,
    /// Where each outlet's routes start in [`Routes::outlet_routes`], and their end: one more
    /// than the outlets.
    pub outlet_offsets: Vec<u32>,
    /// The pieces, in the order of [`TreeGraph::pieces`].
    pub pieces: Vec<RoutePiece>,
    /// The blocks of each piece, piece after piece ([`Routes::block_offsets`]): the routes
    /// through it, ascending, in as few contiguous ranges sharing an inlet
    /// ([`Window::FromInlet`]) or an outlet ([`Window::ToOutlet`]) as either gives, by inlet
    /// where both give as many; none for a piece on no route.
    pub blocks: Vec<PieceBlock>,
    /// Where each piece's blocks start in [`Routes::blocks`], and their end: one more than the
    /// pieces.
    pub block_offsets: Vec<u32>,
    /// The outlet of each well of [`TreeGraph::wells`], `u32::MAX` where its links feed no
    /// tissue.
    pub well_outlet: Vec<u32>,
    /// The inlet of each well, `u32::MAX` where its ball drains no tissue into it.
    pub well_inlet: Vec<u32>,
}

/// The routes of one tree at a step, as the run's summary reports them ([`Routes::stats`]).
#[derive(Debug, Clone, PartialEq)]
pub struct TreeStats {
    /// The tree.
    pub tree: TreeId,
    /// Its inlets.
    pub inlets: u32,
    /// Its outlets.
    pub outlets: u32,
    /// Its routes.
    pub routes: u32,
    /// Its routes from the tissue to the tissue whose delay is below the step: taken at one
    /// step.
    pub lagged: u32,
    /// The least, the median and the largest of its routes' delays in s (the median the delay
    /// at half the count of the sorted delays, rounded down), 0 for a tree without routes.
    pub tau_s: [f64; 3],
    /// The slots of its inlets' rings at the step: the sum over its inlets of `floor(tau_max /
    /// dt) + 2`, `tau_max` the longest delay of the inlet's routes, a lagged route's at least the
    /// step.
    pub ring_slots: u64,
    /// The median and the most pieces on one of its routes.
    pub path_pieces: [u32; 2],
    /// The pieces on its routes, summed over the routes.
    pub path_sum: u64,
}

/// A walk's next step: into a piece with the share of the inlet's flow that reaches it and the
/// delay from the inlet to its inflow end, or back out of the piece last entered.
enum Step {
    /// Into the piece.
    Enter {
        /// The piece.
        piece: u32,
        /// The share of the inlet's flow that reaches it.
        share: f64,
        /// The delay in s from the inlet to its inflow end.
        before: f64,
    },
    /// Back out of the piece last entered.
    Leave,
}

/// The lists of a graph's items by piece (or by any index below a count): `items[offsets[p]..
/// offsets[p + 1]]` those of the piece `p`.
struct ByPiece {
    /// Where each piece's items start, and their end.
    offsets: Vec<u32>,
    /// The items, piece after piece.
    items: Vec<u32>,
}

impl ByPiece {
    /// The items listed by piece from the pairs `(piece, item)` of `pairs`, the items ascending:
    /// an item once for each pair that names it.
    fn new(n: usize, pairs: impl Iterator<Item = (u32, u32)> + Clone) -> ByPiece {
        let mut offsets = vec![0u32; n + 1];
        for (p, _) in pairs.clone() {
            offsets[p as usize + 1] += 1;
        }
        for p in 0..n {
            offsets[p + 1] += offsets[p];
        }
        let mut next = offsets.clone();
        let mut items = vec![0u32; offsets[n] as usize];
        for (p, item) in pairs {
            items[next[p as usize] as usize] = item;
            next[p as usize] += 1;
        }
        ByPiece { offsets, items }
    }

    /// The items of the piece `p`.
    fn of(&self, p: usize) -> &[u32] {
        &self.items[self.offsets[p] as usize..self.offsets[p + 1] as usize]
    }
}

/// The contract error `message` of the routes' build.
fn invalid(message: String) -> VoxelError {
    VoxelError::Contract(ContractError::Invalid(format!(
        "the delay trees: {message}"
    )))
}

/// `count` as a `u32`, or the error that the routes' `what` exceed 32-bit indices.
fn index(count: usize, what: &str) -> Result<u32, VoxelError> {
    u32::try_from(count).map_err(|_| invalid(format!("{count} {what} exceed 32-bit indices")))
}

/// The prefix weight of the cumulative share `cumulative`: `cumulative` times [`PREFIX_ONE`]
/// rounded to the nearest integer, at most [`PREFIX_ONE`].
fn prefix(cumulative: f64) -> u64 {
    let scaled = (cumulative * PREFIX_ONE as f64).round();
    if scaled >= PREFIX_ONE as f64 {
        PREFIX_ONE
    } else if scaled > 0.0 {
        scaled as u64
    } else {
        0
    }
}

/// The element at half the count of the ascending `sorted`, rounded down; `T::default()` for
/// none.
fn median<T: Copy + Default>(sorted: &[T]) -> T {
    sorted.get(sorted.len() / 2).copied().unwrap_or_default()
}

impl Routes {
    /// The routes of `graph`: its inlets (the roots with a flow into their piece, the wells with
    /// an `into` above 0) and its outlets (the roots with a flow out of their piece, the wells
    /// with an `out` above 0), the inlets depth-first over each component of the graph from its
    /// first root; from each inlet a depth-first walk along the flows that ends a route at each
    /// outlet it reaches, a piece's share of each of its out-flows (its outlets, then its edges in
    /// their order) its flow over the piece's out-flows, the delay summing each piece's own
    /// transit `S / q_in`; each inlet's prefixes from the double cumulative sum of its routes'
    /// shares rounded once, the last [`PREFIX_ONE`]; and each piece's blocks of the routes
    /// through it.
    ///
    /// Errors: a [`VoxelError::Contract`] where a walk reaches a piece twice (the flows make no
    /// tree), where it reaches a piece without an out-flow, where an item names a piece the
    /// graph does not hold, or where the routes exceed 32-bit indices.
    pub fn build(graph: &TreeGraph) -> Result<Routes, VoxelError> {
        let n = graph.pieces.len();
        index(n, "pieces")?;
        let piece = |p: u32, what: &str, i: usize| -> Result<usize, VoxelError> {
            if (p as usize) < n {
                Ok(p as usize)
            } else {
                Err(invalid(format!("{what} {i} names the piece {p} of {n}")))
            }
        };
        let (mut q_in, mut q_out) = (vec![0.0; n], vec![0.0; n]);
        for (e, edge) in graph.edges.iter().enumerate() {
            q_out[piece(edge.a, "edge", e)?] += edge.flow;
            q_in[piece(edge.b, "edge", e)?] += edge.flow;
        }
        for (r, root) in graph.roots.iter().enumerate() {
            let p = piece(root.piece, "root", r)?;
            if root.flow > 0.0 {
                q_in[p] += root.flow;
            } else if root.flow < 0.0 {
                q_out[p] -= root.flow;
            }
        }
        for (w, well) in graph.wells.iter().enumerate() {
            let p = piece(well.piece, "well", w)?;
            if well.into > 0.0 {
                q_in[p] += well.into;
            }
            if well.out > 0.0 {
                q_out[p] += well.out;
            }
        }
        let own: Vec<f64> = (graph.pieces.iter().zip(&q_in))
            .map(|(piece, &q)| {
                if q > 0.0 {
                    piece.storage_um3 / q
                } else {
                    f64::INFINITY
                }
            })
            .collect();

        index(2 * graph.edges.len(), "edges' ends")?;
        let numbered = (0u32..).zip(&graph.edges);
        let out_edges = ByPiece::new(n, numbered.clone().map(|(e, edge)| (edge.a, e)));
        let touching = ByPiece::new(n, numbered.flat_map(|(e, edge)| [(edge.a, e), (edge.b, e)]));
        let roots_at = ByPiece::new(
            n,
            (0u32..).zip(&graph.roots).map(|(r, root)| (root.piece, r)),
        );
        let wells_at = ByPiece::new(
            n,
            (0u32..).zip(&graph.wells).map(|(w, well)| (well.piece, w)),
        );

        // The inlets and the outlets, each component depth-first from its first root.
        let (mut inlets, mut outlets) = (Vec::new(), Vec::new());
        let mut inlet_piece = Vec::new();
        let mut well_inlet = vec![u32::MAX; graph.wells.len()];
        let mut well_outlet = vec![u32::MAX; graph.wells.len()];
        let mut root_outlet = vec![u32::MAX; graph.roots.len()];
        let mut seen = vec![false; n];
        let mut stack = Vec::new();
        let starts = (graph.roots.iter().map(|r| r.piece as usize)).chain(0..n);
        for start in starts {
            stack.push(start);
            while let Some(p) = stack.pop() {
                if seen[p] {
                    continue;
                }
                seen[p] = true;
                let tree = graph.pieces[p].tree;
                for &r in roots_at.of(p) {
                    let root = &graph.roots[r as usize];
                    let end = End::Root {
                        boundary: root.boundary,
                    };
                    if root.flow > 0.0 {
                        inlet_piece.push(p as u32);
                        inlets.push(Inlet {
                            end,
                            tree,
                            tissue: false,
                            flow: root.flow,
                            routes: 0..0,
                        });
                    } else if root.flow < 0.0 {
                        root_outlet[r as usize] = index(outlets.len(), "outlets")?;
                        outlets.push(Outlet {
                            end,
                            tree,
                            tissue: false,
                            flow: -root.flow,
                        });
                    }
                }
                for &w in wells_at.of(p) {
                    let well = &graph.wells[w as usize];
                    let end = End::Well { well: w };
                    if well.into > 0.0 {
                        well_inlet[w as usize] = index(inlets.len(), "inlets")?;
                        inlet_piece.push(p as u32);
                        inlets.push(Inlet {
                            end,
                            tree,
                            tissue: true,
                            flow: well.into,
                            routes: 0..0,
                        });
                    }
                    if well.out > 0.0 {
                        well_outlet[w as usize] = index(outlets.len(), "outlets")?;
                        outlets.push(Outlet {
                            end,
                            tree,
                            tissue: true,
                            flow: well.out,
                        });
                    }
                }
                for &e in touching.of(p).iter().rev() {
                    let edge = &graph.edges[e as usize];
                    let other = if edge.a as usize == p { edge.b } else { edge.a } as usize;
                    if !seen[other] {
                        stack.push(other);
                    }
                }
            }
        }
        index(inlets.len(), "inlets")?;

        // The walks: the routes and the pieces of each one's path.
        let mut routes: Vec<Route> = Vec::new();
        // The pieces of route r's path: `paths[path_offsets[r]..path_offsets[r + 1]]`.
        let (mut paths, mut path_offsets) = (Vec::new(), vec![0usize]);
        let mut stamp = vec![u32::MAX; n];
        let mut path = Vec::new();
        let mut steps = Vec::new();
        for (i, inlet) in inlets.iter_mut().enumerate() {
            let i = i as u32;
            let first = index(routes.len(), "routes")?;
            steps.push(Step::Enter {
                piece: inlet_piece[i as usize],
                share: 1.0,
                before: 0.0,
            });
            while let Some(step) = steps.pop() {
                let Step::Enter {
                    piece,
                    share,
                    before,
                } = step
                else {
                    path.pop();
                    continue;
                };
                let p = piece as usize;
                let tree = graph.pieces[p].tree.letter();
                if stamp[p] == i {
                    return Err(invalid(format!(
                        "the walk from inlet {i} ({:?}) reaches piece {p} of the tree {tree} \
                         twice: the flows make no tree",
                        inlet.end
                    )));
                }
                stamp[p] = i;
                if q_out[p] <= 0.0 || q_out[p].is_nan() {
                    return Err(invalid(format!(
                        "the walk from inlet {i} ({:?}) reaches piece {p} of the tree {tree}, \
                         which has an in-flow of {:e} um^3/s and no out-flow",
                        inlet.end, q_in[p]
                    )));
                }
                path.push(piece);
                let tau = before + own[p];
                steps.push(Step::Leave);
                for &e in out_edges.of(p).iter().rev() {
                    let edge = &graph.edges[e as usize];
                    steps.push(Step::Enter {
                        piece: edge.b,
                        share: share * (edge.flow / q_out[p]),
                        before: tau,
                    });
                }
                let own_outlets = (roots_at.of(p).iter())
                    .map(|&r| root_outlet[r as usize])
                    .chain(wells_at.of(p).iter().map(|&w| well_outlet[w as usize]))
                    .filter(|&o| o != u32::MAX);
                for o in own_outlets {
                    let outlet = &outlets[o as usize];
                    routes.push(Route {
                        inlet: i,
                        outlet: o,
                        share: share * (outlet.flow / q_out[p]),
                        prefix: 0,
                        tau,
                        tissue_to_tissue: inlet.tissue && outlet.tissue,
                    });
                    paths.extend_from_slice(&path);
                    path_offsets.push(paths.len());
                }
            }
            let last = index(routes.len(), "routes")?;
            let mine = &mut routes[first as usize..last as usize];
            let mut cumulative = 0.0;
            for route in mine.iter_mut() {
                cumulative += route.share;
                route.prefix = prefix(cumulative);
            }
            if let Some(route) = mine.last_mut() {
                route.prefix = PREFIX_ONE;
            }
            inlet.routes = first..last;
        }

        // The outlets' routes.
        let by_outlet = ByPiece::new(
            outlets.len(),
            (0u32..).zip(&routes).map(|(r, route)| (route.outlet, r)),
        );

        // The blocks: each piece's routes in as few contiguous ranges as share an inlet or an
        // outlet.
        index(paths.len(), "pieces on the routes")?;
        let path_of = |r: u32| &paths[path_offsets[r as usize]..path_offsets[r as usize + 1]];
        let through = ByPiece::new(
            n,
            (0..index(routes.len(), "routes")?)
                .flat_map(|r| path_of(r).iter().map(move |&p| (p, r))),
        );
        let mut blocks = Vec::new();
        let mut block_offsets = Vec::with_capacity(n + 1);
        block_offsets.push(0);
        for p in 0..n {
            let mine = through.of(p);
            let runs = |key: &dyn Fn(&Route) -> u32| -> Vec<Range<u32>> {
                let mut runs: Vec<Range<u32>> = Vec::new();
                for &r in mine {
                    match runs.last_mut() {
                        Some(run)
                            if run.end == r
                                && key(&routes[r as usize]) == key(&routes[run.start as usize]) =>
                        {
                            run.end = r + 1
                        }
                        _ => runs.push(r..r + 1),
                    }
                }
                runs
            };
            let by_inlet = runs(&|r| r.inlet);
            let by_outlet_runs = runs(&|r| r.outlet);
            let to_outlet = by_outlet_runs.len() < by_inlet.len();
            for run in if to_outlet { by_outlet_runs } else { by_inlet } {
                let path = path_of(run.start);
                let k = (path.iter().position(|&q| q as usize == p))
                    .expect("a piece lies on the paths of its routes");
                let window = if to_outlet {
                    let mut after = 0.0;
                    for &q in path[k..].iter().rev() {
                        after += own[q as usize];
                    }
                    Window::ToOutlet(after)
                } else {
                    let mut before = 0.0;
                    for &q in &path[..k] {
                        before += own[q as usize];
                    }
                    Window::FromInlet(before)
                };
                blocks.push(PieceBlock {
                    routes: run,
                    window,
                });
            }
            block_offsets.push(index(blocks.len(), "blocks")?);
        }
        let pieces = (0..n)
            .map(|p| RoutePiece {
                storage_um3: graph.pieces[p].storage_um3,
                own: if through.of(p).is_empty() {
                    f64::INFINITY
                } else {
                    own[p]
                },
            })
            .collect();
        Ok(Routes {
            inlets,
            routes,
            outlets,
            outlet_routes: by_outlet.items,
            outlet_offsets: by_outlet.offsets,
            pieces,
            blocks,
            block_offsets,
            well_outlet,
            well_inlet,
        })
    }

    /// The routes of each tree at the step `dt` s, the trees in the order of [`TreeId::ALL`],
    /// those with an inlet or an outlet.
    pub fn stats(&self, dt: f64) -> Vec<TreeStats> {
        let mut path_pieces = vec![0u32; self.routes.len()];
        for block in &self.blocks {
            for r in block.routes.clone() {
                path_pieces[r as usize] += 1;
            }
        }
        let delay = |route: &Route| {
            if route.tissue_to_tissue {
                route.tau.max(dt)
            } else {
                route.tau
            }
        };
        let mut stats = Vec::new();
        for tree in TreeId::ALL {
            let inlets: Vec<&Inlet> = self.inlets.iter().filter(|i| i.tree == tree).collect();
            let outlets = self.outlets.iter().filter(|o| o.tree == tree).count();
            if inlets.is_empty() && outlets == 0 {
                continue;
            }
            let mine = || {
                (inlets.iter())
                    .flat_map(|i| i.routes.clone().map(|r| (r, &self.routes[r as usize])))
            };
            let mut taus: Vec<f64> = mine().map(|(_, route)| route.tau).collect();
            taus.sort_by(f64::total_cmp);
            let mut paths: Vec<u32> = mine().map(|(r, _)| path_pieces[r as usize]).collect();
            paths.sort_unstable();
            let ring_slots = (inlets.iter())
                .filter(|i| !i.routes.is_empty())
                .map(|i| {
                    let routes = &self.routes[i.routes.start as usize..i.routes.end as usize];
                    let longest = routes.iter().map(delay).fold(0.0, f64::max);
                    (longest / dt).floor() as u64 + 2
                })
                .sum();
            stats.push(TreeStats {
                tree,
                inlets: inlets.len() as u32,
                outlets: outlets as u32,
                routes: taus.len() as u32,
                lagged: mine()
                    .filter(|(_, route)| route.tissue_to_tissue && route.tau < dt)
                    .count() as u32,
                tau_s: [
                    taus.first().copied().unwrap_or(0.0),
                    median(&taus),
                    taus.last().copied().unwrap_or(0.0),
                ],
                ring_slots,
                path_pieces: [median(&paths), paths.last().copied().unwrap_or(0)],
                path_sum: paths.iter().map(|&k| u64::from(k)).sum(),
            });
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trees::{GraphEdge, GraphPiece, GraphRoot, GraphWell, TreeGraph};
    use vessels::TreeId;

    /// A graph of the arterial tree by hand: the pieces' storages in um^3, the edges `(a, b,
    /// flow)`, the roots `(piece, flow)` (each its own boundary) and the wells `(piece, out,
    /// into)`.
    fn graph(
        storages: &[f64],
        edges: &[(u32, u32, f64)],
        roots: &[(u32, f64)],
        wells: &[(u32, f64, f64)],
    ) -> TreeGraph {
        TreeGraph {
            pieces: (storages.iter())
                .map(|&storage_um3| GraphPiece {
                    tree: TreeId::A,
                    storage_um3,
                })
                .collect(),
            edges: (edges.iter())
                .map(|&(a, b, flow)| GraphEdge { a, b, flow })
                .collect(),
            roots: (roots.iter().enumerate())
                .map(|(r, &(piece, flow))| GraphRoot {
                    piece,
                    boundary: r as u32,
                    flow,
                })
                .collect(),
            wells: (wells.iter())
                .map(|&(piece, out, into)| GraphWell { piece, out, into })
                .collect(),
        }
    }

    /// The blocks of the piece `p`.
    fn blocks(routes: &Routes, p: usize) -> &[PieceBlock] {
        let range = routes.block_offsets[p] as usize..routes.block_offsets[p + 1] as usize;
        &routes.blocks[range]
    }

    #[test]
    fn one_pipe_delays_by_its_volume_over_its_flow() {
        let g = graph(
            &[1.0, 2.0, 1.0],
            &[(0, 1, 4.0), (1, 2, 4.0)],
            &[(0, 4.0)],
            &[(2, 4.0, 0.0)],
        );
        let routes = Routes::build(&g).unwrap();
        assert_eq!(routes.inlets.len(), 1);
        assert_eq!(routes.inlets[0].end, End::Root { boundary: 0 });
        assert!(!routes.inlets[0].tissue);
        assert_eq!(routes.inlets[0].routes, 0..1);
        assert_eq!(routes.outlets.len(), 1);
        assert_eq!(routes.outlets[0].end, End::Well { well: 0 });
        assert!(routes.outlets[0].tissue);
        assert_eq!(routes.routes.len(), 1);
        let route = routes.routes[0];
        assert_eq!((route.inlet, route.outlet), (0, 0));
        assert_eq!(route.share, 1.0);
        assert_eq!(route.prefix, PREFIX_ONE);
        assert_eq!(route.tau, 1.0);
        assert!(!route.tissue_to_tissue);
        assert_eq!(routes.well_outlet, [0]);
        assert_eq!(routes.well_inlet, [u32::MAX]);
        let own: Vec<f64> = routes.pieces.iter().map(|p| p.own).collect();
        assert_eq!(own, [0.25, 0.5, 0.25]);
    }

    #[test]
    fn a_split_shares_by_flow_in_depth_first_order() {
        let g = graph(
            &[1.0, 0.5, 1.5],
            &[(0, 1, 1.0), (0, 2, 3.0)],
            &[(0, 4.0)],
            &[(1, 1.0, 0.0), (2, 3.0, 0.0)],
        );
        let routes = Routes::build(&g).unwrap();
        let shares: Vec<f64> = routes.routes.iter().map(|r| r.share).collect();
        let prefixes: Vec<u64> = routes.routes.iter().map(|r| r.prefix).collect();
        let outlets: Vec<u32> = routes.routes.iter().map(|r| r.outlet).collect();
        let taus: Vec<f64> = routes.routes.iter().map(|r| r.tau).collect();
        assert_eq!(shares, [0.25, 0.75]);
        assert_eq!(prefixes, [PREFIX_ONE / 4, PREFIX_ONE]);
        assert_eq!(outlets, [0, 1]);
        assert_eq!(taus, [0.75, 0.75]);
        assert_eq!(routes.well_outlet, [0, 1]);
        assert_eq!(
            blocks(&routes, 0),
            [PieceBlock {
                routes: 0..2,
                window: Window::FromInlet(0.0),
            }]
        );
        assert_eq!(
            blocks(&routes, 1),
            [PieceBlock {
                routes: 0..1,
                window: Window::FromInlet(0.25),
            }]
        );
        assert_eq!(
            blocks(&routes, 2),
            [PieceBlock {
                routes: 1..2,
                window: Window::FromInlet(0.25),
            }]
        );
    }

    #[test]
    fn a_converging_tree_routes_each_terminal_to_the_root() {
        let g = graph(
            &[1.0, 1.0, 3.0],
            &[(1, 0, 1.0), (2, 0, 3.0)],
            &[(0, -4.0)],
            &[(1, 0.0, 1.0), (2, 0.0, 3.0)],
        );
        let routes = Routes::build(&g).unwrap();
        let ends: Vec<End> = routes.inlets.iter().map(|i| i.end).collect();
        assert_eq!(ends, [End::Well { well: 0 }, End::Well { well: 1 }]);
        assert!(routes.inlets.iter().all(|i| i.tissue));
        assert_eq!(routes.outlets.len(), 1);
        assert_eq!(routes.outlets[0].end, End::Root { boundary: 0 });
        assert_eq!(routes.outlets[0].flow, 4.0);
        assert_eq!(routes.outlet_routes, [0, 1]);
        assert_eq!(routes.outlet_offsets, [0, 2]);
        assert_eq!(routes.well_inlet, [0, 1]);
        assert_eq!(routes.well_outlet, [u32::MAX, u32::MAX]);
        for route in &routes.routes {
            assert_eq!(route.share, 1.0);
            assert_eq!(route.prefix, PREFIX_ONE);
            // 1 / 1 + 1 / 4 and 3 / 3 + 1 / 4.
            assert_eq!(route.tau, 1.25);
            assert!(!route.tissue_to_tissue);
        }
        let own_0 = routes.pieces[0].own;
        assert_eq!(own_0, 0.25);
        assert_eq!(
            blocks(&routes, 0),
            [PieceBlock {
                routes: 0..2,
                window: Window::ToOutlet(own_0),
            }]
        );
    }

    #[test]
    fn a_terminal_draining_its_ball_takes_lagged_routes() {
        // The root feeds the junction 1 through piece 0; the terminal of piece 2 drains its ball
        // (well 1) up to the junction, which feeds the terminals of pieces 3 and 4 (wells 0 and
        // 2).
        let g = graph(
            &[1.0, 2.5, 1.0, 0.625, 1.875],
            &[(0, 1, 4.0), (2, 1, 1.0), (1, 3, 1.25), (1, 4, 3.75)],
            &[(0, 4.0)],
            &[(3, 1.25, 0.0), (2, 0.0, 1.0), (4, 3.75, 0.0)],
        );
        let routes = Routes::build(&g).unwrap();
        assert_eq!(routes.inlets.len(), 2);
        assert_eq!(routes.well_inlet, [u32::MAX, 1, u32::MAX]);
        assert_eq!(routes.well_outlet, [0, u32::MAX, 1]);
        let drain = &routes.inlets[1];
        assert_eq!(drain.end, End::Well { well: 1 });
        assert!(drain.tissue);
        assert_eq!(drain.flow, 1.0);
        let lagged: Vec<&Route> = routes.routes[drain.routes.start as usize..]
            [..drain.routes.len()]
            .iter()
            .collect();
        let outlets: Vec<u32> = lagged.iter().map(|r| r.outlet).collect();
        assert_eq!(outlets, [0, 1]);
        for route in &lagged {
            assert!(route.tissue_to_tissue);
            // 1 / 1 + 2.5 / 5 + 0.5.
            assert_eq!(route.tau, 2.0);
        }
        let shares: Vec<f64> = lagged.iter().map(|r| r.share).collect();
        assert_eq!(shares, [0.25, 0.75]);
        let from_root = &routes.routes[routes.inlets[0].routes.start as usize..][..2];
        assert!(from_root.iter().all(|r| !r.tissue_to_tissue));
        assert_eq!(
            blocks(&routes, 1),
            [
                PieceBlock {
                    routes: 0..2,
                    window: Window::FromInlet(0.25),
                },
                PieceBlock {
                    routes: 2..4,
                    window: Window::FromInlet(1.0),
                },
            ]
        );
        let stats = routes.stats(4.0);
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].tree, TreeId::A);
        assert_eq!(stats[0].lagged, 2);
        assert_eq!(routes.stats(1.0)[0].lagged, 0);
    }

    #[test]
    fn a_piece_without_flow_is_on_no_route() {
        // Piece 3 hangs off piece 1 by an edge without flow, which the graph leaves out.
        let g = graph(
            &[1.0, 2.0, 1.0, 1.0],
            &[(0, 1, 4.0), (1, 2, 4.0)],
            &[(0, 4.0)],
            &[(2, 4.0, 0.0)],
        );
        let routes = Routes::build(&g).unwrap();
        assert_eq!(routes.pieces[3].own, f64::INFINITY);
        assert_eq!(routes.pieces[3].storage_um3, 1.0);
        assert!(blocks(&routes, 3).is_empty());
        assert_eq!(routes.block_offsets.len(), 5);
        for p in 0..3 {
            assert_eq!(blocks(&routes, p).len(), 1, "piece {p}");
        }
    }

    #[test]
    fn two_roots_of_one_tree_split_their_own_packets() {
        let g = graph(
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            &[(0, 2, 1.0), (1, 2, 3.0), (2, 3, 2.0), (2, 4, 2.0)],
            &[(0, 1.0), (1, 3.0)],
            &[(3, 2.0, 0.0), (4, 2.0, 0.0)],
        );
        let routes = Routes::build(&g).unwrap();
        assert_eq!(routes.inlets.len(), 2);
        assert_eq!(routes.routes.len(), 4);
        for inlet in &routes.inlets {
            assert_eq!(inlet.tree, TreeId::A);
            let mine = &routes.routes[inlet.routes.start as usize..inlet.routes.end as usize];
            let prefixes: Vec<u64> = mine.iter().map(|r| r.prefix).collect();
            assert_eq!(prefixes, [PREFIX_ONE / 2, PREFIX_ONE]);
        }
    }

    #[test]
    fn the_route_build_refuses_a_piece_reached_twice_on_one_walk() {
        let g = graph(
            &[1.0, 1.0, 1.0],
            &[(0, 1, 1.0), (1, 2, 2.0), (2, 1, 1.0)],
            &[(0, 1.0)],
            &[(2, 1.0, 0.0)],
        );
        let error = Routes::build(&g).unwrap_err();
        assert!(matches!(error, VoxelError::Contract(_)), "{error}");
        assert!(error.to_string().contains("piece 1"), "{error}");
    }
}
