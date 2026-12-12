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
    /// ([`RoutePiece::own`]), the inlet's and the outlet's pieces included: exact, on the
    /// routes' grid of delays. A route from the tissue to the tissue whose delay is below a step
    /// is taken at one step (lagged).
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
/// lies in `[start_r, start_r + own)`, [`RoutePiece::own`] the piece's own transit. On the routes'
/// grid of delays the windows of a route's pieces tile `[0, tau_r)` to the bit, by inlet and by
/// outlet alike: `start_r + own` is the next piece's `start_r` exactly.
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

impl Window {
    /// The age at which the window of a route of delay `tau` s ([`Route::tau`]) starts: `d` by
    /// inlet, `tau - d` by outlet, exact on the routes' grid of delays.
    pub fn start(self, tau: f64) -> f64 {
        match self {
            Window::FromInlet(d) => d,
            Window::ToOutlet(d) => tau - d,
        }
    }
}

/// A contiguous range of the routes through a piece that share an inlet or an outlet
/// ([`Routes::block_routes`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PieceBlock {
    /// The block's routes as a range of one of two lists, by its window: by inlet
    /// ([`Window::FromInlet`]) a range of [`Routes::routes`], routes of one inlet; by outlet
    /// ([`Window::ToOutlet`]) a range of [`Routes::outlet_routes`], routes of one outlet.
    pub span: Range<u32>,
    /// Where each route's window in the piece starts.
    pub window: Window,
}

/// A piece of the routes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutePiece {
    /// The piece's lumen volume in um^3 ([`crate::trees::GraphPiece::storage_um3`]): the
    /// geometric storage. Not what a piece's value divides by:
    /// [`crate::trees::Delays::piece_values`] divides by the effective storage the routes fill,
    /// the sum over its routes of each one's flow times its window, which a lagged route
    /// stretches on its last piece by its wait `max(tau, dt) - tau`. Where no lagged route ends
    /// in the piece the two agree to the rounding of its own transit onto the routes' grid and
    /// of the shares.
    pub storage_um3: f64,
    /// Its own transit in s, its storage over its in-flow `S / q_in` rounded to the nearest
    /// multiple of the routes' grid of delays ([`Routes::build`]); [`f64::INFINITY`] where no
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
    /// The blocks of each piece, piece after piece ([`Routes::block_offsets`],
    /// [`Routes::piece_blocks`]): the routes through it in as few contiguous ranges as either
    /// grouping gives, by inlet where both give as many; none for a piece on no route. By inlet
    /// ([`Window::FromInlet`]) a block is a range of [`Routes::routes`] sharing an inlet, the
    /// blocks ascending; by outlet ([`Window::ToOutlet`]) a range of
    /// [`Routes::outlet_routes`] sharing an outlet, the blocks ascending in that list. A
    /// converging tree's piece takes one block by outlet per outlet its routes reach (its
    /// upstream inlets contiguous in each outlet's routes), whatever routes its inlets also
    /// take back to their own balls.
    ///
    /// The order of a piece's routes, in which every reader cuts and sums their packets (the
    /// pieces' amounts, values and storages): its blocks in their order, each block's routes in
    /// the order of its range ([`Routes::block_routes`]).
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
    /// The least, the median and the largest of its routes' raw delays in s ([`Route::tau`],
    /// a lagged route's below the step, not the step it is taken at; the median the delay at
    /// half the count of the sorted delays, rounded down), 0 for a tree without routes.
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

/// The grid of the delays of routes whose longest delay is `longest` s: the power of 2
/// `2^(e - 51)` for `2^e <= longest < 2^(e + 1)`, so that a delay of up to `2^(e + 2)`, more
/// than `longest` with its own transits rounded to the grid, is an integer number of steps of
/// the grid below 2^53 and every sum and difference of such delays is exact in double. `None`
/// where `longest` is not a normal number above 0 (no route, or no delay to speak of) or the
/// grid would fall below the normal numbers.
fn grid(longest: f64) -> Option<f64> {
    if !(longest.is_normal() && longest > 0.0) {
        return None;
    }
    let e = ((longest.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let k = e - 51;
    (k >= -1022).then(|| f64::from_bits(((k + 1023) as u64) << 52))
}

/// The flows of a graph's pieces and its items by piece: the first phase of [`Routes::build`].
struct Flows {
    /// The flow into each piece in um^3/s: its edges', its roots' and its wells' in-flows.
    q_in: Vec<f64>,
    /// The flow out of each piece in um^3/s: its edges', its roots' and its wells' out-flows.
    q_out: Vec<f64>,
    /// The own transit of each piece in s, `S / q_in` ([`f64::INFINITY`] without in-flow).
    own: Vec<f64>,
    /// The edges out of each piece, in their order.
    out_edges: ByPiece,
    /// The edges at each piece, out of it or into it, in their order.
    touching: ByPiece,
    /// The roots of each piece, in their order.
    roots_at: ByPiece,
    /// The wells of each piece, in their order.
    wells_at: ByPiece,
}

impl Flows {
    /// The flows of the pieces of `graph`, each a sum of its edges', then its roots', then its
    /// wells' flows in their orders.
    ///
    /// Errors: a [`VoxelError::Contract`] where an item names a piece the graph does not hold or
    /// where the pieces or the edges' ends exceed 32-bit indices.
    fn of(graph: &TreeGraph) -> Result<Flows, VoxelError> {
        let n = graph.pieces.len();
        index(n, "pieces")?;
        index(2 * graph.edges.len(), "edges' ends")?;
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
        let own = (graph.pieces.iter().zip(&q_in))
            .map(|(piece, &q)| {
                if q > 0.0 {
                    piece.storage_um3 / q
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        let numbered = (0u32..).zip(&graph.edges);
        Ok(Flows {
            q_in,
            q_out,
            own,
            out_edges: ByPiece::new(n, numbered.clone().map(|(e, edge)| (edge.a, e))),
            touching: ByPiece::new(n, numbered.flat_map(|(e, edge)| [(edge.a, e), (edge.b, e)])),
            roots_at: ByPiece::new(
                n,
                (0u32..).zip(&graph.roots).map(|(r, root)| (root.piece, r)),
            ),
            wells_at: ByPiece::new(
                n,
                (0u32..).zip(&graph.wells).map(|(w, well)| (well.piece, w)),
            ),
        })
    }
}

/// The inlets and the outlets of a graph in their order: the second phase of [`Routes::build`].
struct Ends {
    /// The inlets, their routes still empty.
    inlets: Vec<Inlet>,
    /// The piece of each inlet.
    inlet_piece: Vec<u32>,
    /// The outlets.
    outlets: Vec<Outlet>,
    /// The inlet of each well, `u32::MAX` for none.
    well_inlet: Vec<u32>,
    /// The outlet of each well, `u32::MAX` for none.
    well_outlet: Vec<u32>,
    /// The outlet of each root, `u32::MAX` for none.
    root_outlet: Vec<u32>,
}

impl Ends {
    /// The inlets and the outlets of `graph` with its `flows`: each component of the graph
    /// depth-first from its first root (the roots in their order, then the pieces in theirs), the
    /// edges at a piece in their order, at each piece its roots, then its wells.
    ///
    /// Errors: a [`VoxelError::Contract`] where the inlets or the outlets exceed 32-bit indices.
    fn of(graph: &TreeGraph, flows: &Flows) -> Result<Ends, VoxelError> {
        let n = graph.pieces.len();
        let mut ends = Ends {
            inlets: Vec::new(),
            inlet_piece: Vec::new(),
            outlets: Vec::new(),
            well_inlet: vec![u32::MAX; graph.wells.len()],
            well_outlet: vec![u32::MAX; graph.wells.len()],
            root_outlet: vec![u32::MAX; graph.roots.len()],
        };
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
                ends.at(graph, flows, p)?;
                for &e in flows.touching.of(p).iter().rev() {
                    let edge = &graph.edges[e as usize];
                    let other = if edge.a as usize == p { edge.b } else { edge.a } as usize;
                    if !seen[other] {
                        stack.push(other);
                    }
                }
            }
        }
        index(ends.inlets.len(), "inlets")?;
        Ok(ends)
    }

    /// Adds the inlets and the outlets of the piece `p`: its roots, then its wells.
    fn at(&mut self, graph: &TreeGraph, flows: &Flows, p: usize) -> Result<(), VoxelError> {
        let tree = graph.pieces[p].tree;
        for &r in flows.roots_at.of(p) {
            let root = &graph.roots[r as usize];
            let end = End::Root {
                boundary: root.boundary,
            };
            if root.flow > 0.0 {
                self.inlet(p, end, tree, root.flow)?;
            } else if root.flow < 0.0 {
                self.root_outlet[r as usize] = self.outlet(end, tree, -root.flow)?;
            }
        }
        for &w in flows.wells_at.of(p) {
            let well = &graph.wells[w as usize];
            let end = End::Well { well: w };
            if well.into > 0.0 {
                self.well_inlet[w as usize] = self.inlet(p, end, tree, well.into)?;
            }
            if well.out > 0.0 {
                self.well_outlet[w as usize] = self.outlet(end, tree, well.out)?;
            }
        }
        Ok(())
    }

    /// Adds the inlet `end` of the piece `p` with the flow `flow`; returns its index.
    fn inlet(&mut self, p: usize, end: End, tree: TreeId, flow: f64) -> Result<u32, VoxelError> {
        let i = index(self.inlets.len(), "inlets")?;
        self.inlet_piece.push(p as u32);
        self.inlets.push(Inlet {
            end,
            tree,
            tissue: matches!(end, End::Well { .. }),
            flow,
            routes: 0..0,
        });
        Ok(i)
    }

    /// Adds the outlet `end` with the flow `flow`; returns its index.
    fn outlet(&mut self, end: End, tree: TreeId, flow: f64) -> Result<u32, VoxelError> {
        let o = index(self.outlets.len(), "outlets")?;
        self.outlets.push(Outlet {
            end,
            tree,
            tissue: matches!(end, End::Well { .. }),
            flow,
        });
        Ok(o)
    }
}

/// The routes of a graph and the pieces of their paths: the third phase of [`Routes::build`].
struct Walks {
    /// The routes, inlet after inlet.
    routes: Vec<Route>,
    /// The pieces of route `r`'s path, from its inlet's piece to its outlet's:
    /// `paths[path_offsets[r]..path_offsets[r + 1]]`.
    paths: Vec<u32>,
    /// Where each route's path starts in `paths`, and its end: one more than the routes.
    path_offsets: Vec<usize>,
}

impl Walks {
    /// The walks from each inlet of `ends` along the flows of `graph`: depth-first, at each piece
    /// its own outlets (its roots, then its wells), then the edges out of it in their order, each
    /// with its flow over the piece's out-flow of the share that reached the piece; the delay
    /// accumulating each piece's own transit from the inlet's piece on; the prefixes of each
    /// inlet's routes from the double cumulative sum of their shares rounded once, the last
    /// [`PREFIX_ONE`]. Sets each inlet's routes.
    ///
    /// Errors: a [`VoxelError::Contract`] where a walk reaches a piece twice (the flows make no
    /// tree) or a piece without an out-flow, or where the routes or their pieces exceed 32-bit
    /// indices.
    fn of(graph: &TreeGraph, flows: &Flows, ends: &mut Ends) -> Result<Walks, VoxelError> {
        let mut walks = Walks {
            routes: Vec::new(),
            paths: Vec::new(),
            path_offsets: vec![0],
        };
        let mut stamp = vec![u32::MAX; graph.pieces.len()];
        let mut path = Vec::new();
        let mut steps = Vec::new();
        for (i, inlet) in ends.inlets.iter_mut().enumerate() {
            let i = i as u32;
            let first = index(walks.routes.len(), "routes")?;
            steps.push(Step::Enter {
                piece: ends.inlet_piece[i as usize],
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
                let q_out = flows.q_out[p];
                if q_out <= 0.0 || q_out.is_nan() {
                    return Err(invalid(format!(
                        "the walk from inlet {i} ({:?}) reaches piece {p} of the tree {tree}, \
                         which has an in-flow of {:e} um^3/s and no out-flow",
                        inlet.end, flows.q_in[p]
                    )));
                }
                path.push(piece);
                let tau = before + flows.own[p];
                steps.push(Step::Leave);
                for &e in flows.out_edges.of(p).iter().rev() {
                    let edge = &graph.edges[e as usize];
                    steps.push(Step::Enter {
                        piece: edge.b,
                        share: share * (edge.flow / q_out),
                        before: tau,
                    });
                }
                let own_outlets = (flows.roots_at.of(p).iter())
                    .map(|&r| ends.root_outlet[r as usize])
                    .chain((flows.wells_at.of(p).iter()).map(|&w| ends.well_outlet[w as usize]))
                    .filter(|&o| o != u32::MAX);
                for o in own_outlets {
                    let outlet = &ends.outlets[o as usize];
                    walks.routes.push(Route {
                        inlet: i,
                        outlet: o,
                        share: share * (outlet.flow / q_out),
                        prefix: 0,
                        tau,
                        tissue_to_tissue: inlet.tissue && outlet.tissue,
                    });
                    walks.paths.extend_from_slice(&path);
                    walks.path_offsets.push(walks.paths.len());
                }
            }
            let last = index(walks.routes.len(), "routes")?;
            let mine = &mut walks.routes[first as usize..last as usize];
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
        index(walks.paths.len(), "pieces on the routes")?;
        Ok(walks)
    }

    /// The pieces of the path of the route `r`.
    fn path(&self, r: u32) -> &[u32] {
        &self.paths[self.path_offsets[r as usize]..self.path_offsets[r as usize + 1]]
    }

    /// The own transits `own` rounded to the nearest multiple of the grid of the routes' longest
    /// delay ([`grid`]), each route's delay their sum over its path: every delay, every
    /// window's start and every sum and difference of them along a route exact, in any order.
    /// Without a grid (no route, or no delay above 0) `own` stays as it is.
    fn on_grid(&mut self, own: &[f64]) -> Vec<f64> {
        let longest = (self.routes.iter()).fold(0.0f64, |longest, route| longest.max(route.tau));
        let Some(grid) = grid(longest) else {
            return own.to_vec();
        };
        let own: Vec<f64> = (own.iter())
            .map(|&x| {
                if x.is_finite() {
                    (x / grid).round() * grid
                } else {
                    x
                }
            })
            .collect();
        for r in 0..self.routes.len() {
            let tau = (self.path(r as u32).iter()).fold(0.0, |tau, &p| tau + own[p as usize]);
            self.routes[r].tau = tau;
        }
        own
    }

    /// The blocks of each piece of the `n` pieces with the own transits `own`, and where each
    /// piece's start ([`Routes::blocks`], [`Routes::block_offsets`]), the routes of each outlet
    /// `by_outlet` ([`Routes::outlet_routes`]): the routes through a piece in as few contiguous
    /// ranges as either gives, by inlet on a tie. By inlet the runs of its routes, ascending,
    /// that are consecutive in the routes and share an inlet; by outlet the runs of its routes'
    /// positions in the outlets' routes, ascending, that are consecutive there and share an
    /// outlet. A block's window start is the delay over its first route's path before the piece
    /// (by inlet) or from the piece on (by outlet), summed in the walk's order or from the outlet
    /// back.
    ///
    /// Errors: a [`VoxelError::Contract`] where the blocks exceed 32-bit indices.
    fn blocks(
        &self,
        n: usize,
        own: &[f64],
        by_outlet: &ByPiece,
    ) -> Result<(Vec<PieceBlock>, Vec<u32>), VoxelError> {
        let routes = &self.routes;
        let through = ByPiece::new(
            n,
            (0..routes.len() as u32).flat_map(|r| self.path(r).iter().map(move |&p| (p, r))),
        );
        // Each route's position in the outlets' routes.
        let mut position = vec![0u32; routes.len()];
        for (at, &r) in by_outlet.items.iter().enumerate() {
            position[r as usize] = at as u32;
        }
        // The runs of the ascending `items`, consecutive and of one `key`.
        let runs = |items: &mut dyn Iterator<Item = u32>, key: &dyn Fn(u32) -> u32| {
            let mut runs: Vec<Range<u32>> = Vec::new();
            for x in items {
                match runs.last_mut() {
                    Some(run) if run.end == x && key(x) == key(run.start) => run.end = x + 1,
                    _ => runs.push(x..x + 1),
                }
            }
            runs
        };
        let mut blocks = Vec::new();
        let mut block_offsets = Vec::with_capacity(n + 1);
        block_offsets.push(0);
        let mut positions = Vec::new();
        for p in 0..n {
            let mine = through.of(p);
            let by_inlet = runs(&mut mine.iter().copied(), &|r| routes[r as usize].inlet);
            positions.clear();
            positions.extend(mine.iter().map(|&r| position[r as usize]));
            positions.sort_unstable();
            let outlet_of = |at: u32| routes[by_outlet.items[at as usize] as usize].outlet;
            let to_outlet = runs(&mut positions.iter().copied(), &outlet_of);
            let by_outlet_wins = to_outlet.len() < by_inlet.len();
            for span in if by_outlet_wins { to_outlet } else { by_inlet } {
                let first = if by_outlet_wins {
                    by_outlet.items[span.start as usize]
                } else {
                    span.start
                };
                let path = self.path(first);
                let k = (path.iter().position(|&q| q as usize == p))
                    .expect("a piece lies on the paths of its routes");
                let window = if by_outlet_wins {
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
                blocks.push(PieceBlock { span, window });
            }
            block_offsets.push(index(blocks.len(), "blocks")?);
        }
        Ok((blocks, block_offsets))
    }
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
    /// through it. In five phases: the pieces' flows, the inlets' and the outlets' order, the
    /// walks, the grid of the delays, the blocks.
    ///
    /// The grid: each own transit is rounded to the nearest multiple of a power of 2 about
    /// 2^-51 of the longest route's delay, and each route's delay is the sum of its pieces' own
    /// transits on it. Every delay, every window's start and every sum and difference of them
    /// along a route is then exact, so a route's pieces' windows meet to the bit whether a
    /// block's routes share the inlet or the outlet ([`Window`]), and the pieces' cuts of a
    /// packet are the delivery's ([`crate::trees::Delays::piece_amounts`]). The rounding moves a
    /// delay by at most its pieces' count times 2^-52 of the longest.
    ///
    /// Errors: a [`VoxelError::Contract`] where a walk reaches a piece twice (the flows make no
    /// tree), where it reaches a piece without an out-flow, where an item names a piece the
    /// graph does not hold, where a route from the tissue to the tissue has no delay (its
    /// pieces of no storage), or where the routes exceed 32-bit indices.
    pub fn build(graph: &TreeGraph) -> Result<Routes, VoxelError> {
        let n = graph.pieces.len();
        let flows = Flows::of(graph)?;
        let mut ends = Ends::of(graph, &flows)?;
        let mut walks = Walks::of(graph, &flows, &mut ends)?;
        let own = walks.on_grid(&flows.own);
        // A route from the tissue to the tissue without a delay: its every age is its delay or
        // more, so no piece's window would hold its packets and the pieces would not tile the
        // content.
        let instant = (walks.routes.iter()).position(|r| r.tissue_to_tissue && r.tau == 0.0);
        if let Some(r) = instant {
            let route = &walks.routes[r];
            return Err(invalid(format!(
                "route {r} from inlet {} ({:?}) to outlet {} ({:?}) runs from the tissue to the \
                 tissue with no delay: its pieces hold no blood or bile",
                route.inlet,
                ends.inlets[route.inlet as usize].end,
                route.outlet,
                ends.outlets[route.outlet as usize].end
            )));
        }
        let by_outlet = ByPiece::new(
            ends.outlets.len(),
            (0u32..)
                .zip(&walks.routes)
                .map(|(r, route)| (route.outlet, r)),
        );
        let (blocks, block_offsets) = walks.blocks(n, &own, &by_outlet)?;
        let pieces = (0..n)
            .map(|p| RoutePiece {
                storage_um3: graph.pieces[p].storage_um3,
                own: if block_offsets[p] == block_offsets[p + 1] {
                    f64::INFINITY
                } else {
                    own[p]
                },
            })
            .collect();
        Ok(Routes {
            inlets: ends.inlets,
            routes: walks.routes,
            outlets: ends.outlets,
            outlet_routes: by_outlet.items,
            outlet_offsets: by_outlet.offsets,
            pieces,
            blocks,
            block_offsets,
            well_outlet: ends.well_outlet,
            well_inlet: ends.well_inlet,
        })
    }

    /// The blocks of the piece `p` ([`Routes::blocks`]), in their order.
    pub fn piece_blocks(&self, p: usize) -> &[PieceBlock] {
        &self.blocks[self.block_offsets[p] as usize..self.block_offsets[p + 1] as usize]
    }

    /// The routes of `block`, by their indices in [`Routes::routes`], in the order every reader
    /// cuts them ([`Routes::blocks`]): by inlet ([`Window::FromInlet`]) its range of the routes,
    /// ascending; by outlet ([`Window::ToOutlet`]) the routes at its range of
    /// [`Routes::outlet_routes`], in that order (ascending too, one outlet's).
    pub fn block_routes(&self, block: &PieceBlock) -> impl Iterator<Item = u32> + '_ {
        let span = block.span.start as usize..block.span.end as usize;
        let (direct, listed) = match block.window {
            Window::FromInlet(_) => (span, 0..0),
            Window::ToOutlet(_) => (0..0, span),
        };
        (direct.map(|r| r as u32)).chain(self.outlet_routes[listed].iter().copied())
    }

    /// The routes of each tree at the step `dt` s, the trees in the order of [`TreeId::ALL`],
    /// those with an inlet or an outlet.
    pub fn stats(&self, dt: f64) -> Vec<TreeStats> {
        let mut path_pieces = vec![0u32; self.routes.len()];
        for block in &self.blocks {
            for r in self.block_routes(block) {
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
pub(super) mod tests {
    use super::*;
    use crate::trees::delay::tests::SplitMix64;
    use crate::trees::{GraphEdge, GraphPiece, GraphRoot, GraphWell, TreeGraph};
    use vessels::TreeId;

    /// A graph of the arterial tree by hand: the pieces' storages in um^3, the edges `(a, b,
    /// flow)`, the roots `(piece, flow)` (each its own boundary) and the wells `(piece, out,
    /// into)`.
    pub(in crate::trees) fn graph(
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

    /// A random tree of `n` pieces from `seed`: piece 0 its root, each other piece's parent one
    /// of the pieces before it, storages in `[0.05, 1.05)` um^3, a well at every leaf and at
    /// about a third of the other pieces with a flow in `[0.1, 1.1)` um^3/s; `draining`, the
    /// wells drain the tissue into the tree and the root takes the outflow (the routes from the
    /// tissue to the root), else the root feeds the tree and the wells feed the tissue.
    pub(in crate::trees) fn random_tree(seed: u64, n: usize, draining: bool) -> TreeGraph {
        let mut random = SplitMix64(seed);
        let parent: Vec<usize> = (0..n)
            .map(|p| (random.uniform() * p as f64) as usize)
            .collect();
        let storages: Vec<f64> = (0..n).map(|_| 0.05 + random.uniform()).collect();
        let mut leaf = vec![true; n];
        for p in 1..n {
            leaf[parent[p]] = false;
        }
        let mut wells = Vec::new();
        for (p, &leaf) in leaf.iter().enumerate() {
            if leaf || random.uniform() < 0.3 {
                wells.push((p as u32, 0.1 + random.uniform()));
            }
        }
        // Each piece's flow: its wells' and its subtree's, a parent before its children.
        let mut q = vec![0.0; n];
        for &(p, flow) in &wells {
            q[p as usize] += flow;
        }
        for p in (1..n).rev() {
            q[parent[p]] += q[p];
        }
        let p32 = |p: usize| p as u32;
        let edges: Vec<(u32, u32, f64)> = (1..n)
            .map(|p| {
                if draining {
                    (p32(p), p32(parent[p]), q[p])
                } else {
                    (p32(parent[p]), p32(p), q[p])
                }
            })
            .collect();
        let wells: Vec<(u32, f64, f64)> = (wells.iter())
            .map(|&(p, flow)| {
                if draining {
                    (p, 0.0, flow)
                } else {
                    (p, flow, 0.0)
                }
            })
            .collect();
        let root = if draining { -q[0] } else { q[0] };
        graph(&storages, &edges, &[(0, root)], &wells)
    }

    /// A random biliary tree of `n` pieces from `seed`, as [`random_tree`] draining but with its
    /// wells at its leaves alone: each leaf's terminal drains its ball into the tree, and about
    /// every third also feeds its ball with 0.4 of that (set 10000's biliary tree's feeding
    /// terminals), so its inlet has two routes, back to its ball and on to the root.
    pub(in crate::trees) fn biliary_tree(seed: u64, n: usize) -> TreeGraph {
        let mut random = SplitMix64(seed);
        let parent: Vec<usize> = (0..n)
            .map(|p| (random.uniform() * p as f64) as usize)
            .collect();
        let storages: Vec<f64> = (0..n).map(|_| 0.05 + random.uniform()).collect();
        let mut leaf = vec![true; n];
        for p in 1..n {
            leaf[parent[p]] = false;
        }
        let mut wells = Vec::new();
        let mut q = vec![0.0; n];
        for p in (0..n).filter(|&p| leaf[p]) {
            let into = 0.1 + random.uniform();
            let out = if random.uniform() < 0.35 {
                0.4 * into
            } else {
                0.0
            };
            wells.push((p as u32, out, into));
            q[p] += into - out;
        }
        for p in (1..n).rev() {
            q[parent[p]] += q[p];
        }
        let edges: Vec<(u32, u32, f64)> =
            (1..n).map(|p| (p as u32, parent[p] as u32, q[p])).collect();
        graph(&storages, &edges, &[(0, -q[0])], &wells)
    }

    /// The blocks of the piece `p`.
    fn blocks(routes: &Routes, p: usize) -> &[PieceBlock] {
        routes.piece_blocks(p)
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
                span: 0..2,
                window: Window::FromInlet(0.0),
            }]
        );
        assert_eq!(
            blocks(&routes, 1),
            [PieceBlock {
                span: 0..1,
                window: Window::FromInlet(0.25),
            }]
        );
        assert_eq!(
            blocks(&routes, 2),
            [PieceBlock {
                span: 1..2,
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
                span: 0..2,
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
                    span: 0..2,
                    window: Window::FromInlet(0.25),
                },
                PieceBlock {
                    span: 2..4,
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
    fn a_draining_tree_with_feeding_terminals_keeps_one_block_per_piece() {
        // A feeding terminal's inlet has two routes, back to its ball and on to the root, so
        // below it the routes to the root are no contiguous range of the routes; they are one of
        // the root outlet's routes, the inlets upstream of a piece contiguous in depth-first
        // order. Every piece on a route keeps a single block, the root's piece too.
        //
        // By hand: the terminals of pieces 2 and 3 drain their balls (1 um^3/s each) and feed
        // them back 0.4 and 0.5, through piece 1 to the root's piece 0; the terminal of piece 4
        // only drains. Routes: inlet 0 (well 0) to its ball (route 0) and to the root (1), inlet
        // 1 (well 1) likewise (2, 3), inlet 2 (well 2) to the root (4).
        let g = graph(
            &[1.0; 5],
            &[(1, 0, 1.1), (2, 1, 0.6), (3, 1, 0.5), (4, 0, 1.0)],
            &[(0, -2.1)],
            &[(2, 0.4, 1.0), (3, 0.5, 1.0), (4, 0.0, 1.0)],
        );
        let routes = Routes::build(&g).unwrap();
        let outlets: Vec<u32> = routes.routes.iter().map(|r| r.outlet).collect();
        assert_eq!(outlets, [1, 0, 2, 0, 0]);
        assert_eq!(routes.outlet_routes, [1, 3, 4, 0, 2]);
        let own: Vec<f64> = routes.pieces.iter().map(|p| p.own).collect();
        let block = |span: Range<u32>, window: Window| [PieceBlock { span, window }];
        assert_eq!(blocks(&routes, 0), block(0..3, Window::ToOutlet(own[0])));
        assert_eq!(
            blocks(&routes, 1),
            block(0..2, Window::ToOutlet(own[0] + own[1]))
        );
        assert_eq!(blocks(&routes, 2), block(0..2, Window::FromInlet(0.0)));
        assert_eq!(blocks(&routes, 3), block(2..4, Window::FromInlet(0.0)));
        assert_eq!(blocks(&routes, 4), block(4..5, Window::FromInlet(0.0)));
        let order: Vec<u32> = routes.block_routes(&blocks(&routes, 0)[0]).collect();
        assert_eq!(order, [1, 3, 4]);
        let order: Vec<u32> = routes.block_routes(&blocks(&routes, 3)[0]).collect();
        assert_eq!(order, [2, 3]);
        for seed in 0..20 {
            let g = biliary_tree(seed, 200);
            let feeding = g.wells.iter().filter(|w| w.out > 0.0).count();
            assert!(feeding > 10, "seed {seed}: {feeding} feeding terminals");
            let routes = Routes::build(&g).unwrap();
            for (p, piece) in routes.pieces.iter().enumerate() {
                if piece.own.is_finite() {
                    assert_eq!(
                        blocks(&routes, p).len(),
                        1,
                        "seed {seed}, piece {p}: {:?}",
                        blocks(&routes, p)
                    );
                }
            }
        }
    }

    #[test]
    fn a_piece_without_flow_is_on_no_route() {
        // Piece 3 has no edge, no root and no well: no flow reaches it.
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

    #[test]
    fn the_windows_of_a_route_s_pieces_meet_exactly() {
        // Each piece of a route holds the ages [a, a + own) of its window: the windows tile
        // [0, tau) to the bit, by inlet and by outlet alike, so the pieces' cuts of a packet
        // are the same doubles on both sides of every boundary.
        let mut to_outlet = 0;
        for seed in 0..20 {
            for kind in ["feeding", "draining", "biliary"] {
                let g = match kind {
                    "biliary" => biliary_tree(seed, 60),
                    _ => random_tree(seed, 60, kind == "draining"),
                };
                let routes = Routes::build(&g).unwrap();
                let n = routes.routes.len();
                let (mut young, mut old) = (vec![Vec::new(); n], vec![Vec::new(); n]);
                for (p, piece) in routes.pieces.iter().enumerate() {
                    for block in blocks(&routes, p) {
                        for r in routes.block_routes(block) {
                            let a = match block.window {
                                Window::FromInlet(d) => d,
                                Window::ToOutlet(d) => {
                                    to_outlet += 1;
                                    routes.routes[r as usize].tau - d
                                }
                            };
                            young[r as usize].push(a);
                            old[r as usize].push(a + piece.own);
                        }
                    }
                }
                for r in 0..n {
                    young[r].sort_by(f64::total_cmp);
                    old[r].sort_by(f64::total_cmp);
                    let what = format!("seed {seed}, {kind}, route {r}");
                    let bits = |x: &[f64]| x.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
                    assert_eq!(young[r][0], 0.0, "{what}");
                    assert_eq!(old[r].last(), Some(&routes.routes[r].tau), "{what}");
                    assert_eq!(
                        bits(&young[r][1..]),
                        bits(&old[r][..old[r].len() - 1]),
                        "{what}: {:?} against {:?}",
                        young[r],
                        old[r]
                    );
                }
            }
        }
        assert!(to_outlet > 100, "{to_outlet} routes in blocks by outlet");
    }

    #[test]
    fn the_route_build_refuses_a_route_from_the_tissue_to_the_tissue_without_a_delay() {
        // A terminal of no storage whose ball both feeds it and drains into it: its route from
        // the tissue back to the tissue has no delay.
        let g = graph(&[0.0], &[], &[], &[(0, 1.0, 1.0)]);
        let error = Routes::build(&g).unwrap_err();
        assert!(matches!(error, VoxelError::Contract(_)), "{error}");
        let message = error.to_string();
        assert!(
            message.contains("route 0") && message.contains("no delay"),
            "{message}"
        );
    }
}
