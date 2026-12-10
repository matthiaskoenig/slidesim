//! The step of a sweep cut into the parts of a partition on one rank ([`step_on_rank`]): the
//! rule every device repeats, its parts behind [`PartSweep`].
//!
//! A rank (a card with its host thread) holds the blocks of its slab, parts `rank * K ..
//! (rank + 1) * K` of the partition. Every value crossing a cut, a block's or a card's, goes
//! between the parts as bytes: to a block of the same rank by a copy, to a block of another
//! rank through the [`Exchange`]. A step on a rank:
//!
//! ```text
//! begin: each block's halo gets its neighbours' u^n (in-card by copy, across cards by swap),
//!        the first guess of the cut inflows (the diffusion follows the sweep, on the whole
//!        grid); the received ball segment sums start at the previous step's final ones (0 at
//!        the first step)
//! loop pass = 1, 2, ..:
//!     sweep every block whose received values changed (all in pass 1), reading local upwind
//!         cells' new values, remote ones from what it received, nodes from all segment sums
//!     exchange the cut values and the in-flow balls' segment sums (in-card copy; swap and
//!         all_gather)
//!     changed = some received value differs in its bits from the one used; all_gather(changed)
//!     stop when no rank changed; a Passes error after MAX_PASSES
//! finish: all_gather the segment sums of the balls of the nodes upwind of no tissue (the venous
//!         tree), finish those nodes, book the boundary faces, the bricks' amounts and the
//!         compensation, and commit
//! ```
//!
//! The upwind graph is acyclic, so once no received value changes, every part has used the
//! values the others computed from what they used, which by induction along the order are those
//! of the sweep of the whole grid, bit for bit. A pass never writes what a later pass of the same
//! step reads as the step's start (`u^n`, a register).

use crate::VoxelError;
use crate::partition::{Exchange, Gathered, Incoming, Outgoing};

/// The most passes a step may take: more is a [`VoxelError::Passes`]. The most measured on the
/// data of a run was 17, in double on 5 cards of 4 blocks ([`crate::partition::DEFAULT_AXIS`]).
pub(crate) const MAX_PASSES: u32 = 64;

/// A part of a partitioned sweep as a rank drives it ([`step_on_rank`]): its values cross the
/// cuts as bytes, so one trait serves both precisions and the CPU and the devices.
pub(crate) trait PartSweep {
    /// The part, `rank * K + block`.
    fn part(&self) -> usize;
    /// The id of the field, which a [`VoxelError::Passes`] names.
    fn field(&self) -> &str;
    /// The parts it shares a cut with, ascending.
    fn neighbours(&self) -> &[usize];
    /// Starts the step of `h` s from `t`: its `u^n` cut layers out ([`PartSweep::outgoing`]).
    fn begin(&mut self, t: f64, h: f64) -> Result<(), VoxelError>;
    /// One pass of the sweep over its cells with the values it received: its cut values out and
    /// its in-flow balls' segment sums ([`PartSweep::segments`]).
    fn sweep(&mut self) -> Result<(), VoxelError>;
    /// Its cut values for the part `to`, one of its neighbours.
    fn outgoing(&self, to: usize) -> &[u8];
    /// The sums of the segments of its voxels of the balls whose nodes feed the tissue.
    fn segments(&self) -> &[u8];
    /// The buffer of the cut values of the part `from`, one of its neighbours.
    fn incoming(&mut self, from: usize) -> &mut [u8];
    /// Takes in the segment sums of every part ([`PartSweep::segments`] of each, by rank and in a
    /// rank by block).
    fn set_segments(&mut self, all: &Gathered);
    /// Whether a value it received differs in its bits from the one it used; then it uses the
    /// ones received. After [`PartSweep::begin`] it takes the halo's `u^n`.
    fn settle(&mut self) -> bool;
    /// The sums of the segments of its voxels of the balls whose nodes feed no tissue (the
    /// venous tree), from the settled values.
    ///
    /// Errors: those of the device computing or reading them.
    fn venous_segments(&mut self) -> Result<&[u8], VoxelError>;
    /// Takes in the venous segment sums of every part ([`PartSweep::venous_segments`]).
    ///
    /// Errors: those of the device taking them in.
    fn set_venous_segments(&mut self, all: &Gathered) -> Result<(), VoxelError>;
    /// Ends the step: the nodes that feed no tissue, the booking of the boundary faces, the
    /// bricks and the compensation, and the new values committed.
    fn finish(&mut self) -> Result<(), VoxelError>;
}

/// The routes of a rank's blocks' cut values: within the rank and to and from other ranks.
struct Routes {
    /// `(to, from)`: block `to` receives from block `from` of the same rank.
    local: Vec<(usize, usize)>,
    /// `(block, part)`: the block's neighbour `part` lies on another rank.
    remote: Vec<(usize, usize)>,
}

/// The buffers a rank's exchanges reuse from pass to pass and from step to step: the caller
/// keeps one per rank ([`step_on_rank`]).
#[derive(Default)]
pub(crate) struct Buffers {
    /// The routes of the rank's blocks, from its first step on.
    routes: Option<Routes>,
    /// Whether each block's received values changed in the last pass.
    changed: Vec<bool>,
    /// The bytes of each remote route sent, copied out of its block.
    sent: Vec<Vec<u8>>,
    /// The bytes of each remote route received, copied into its block.
    received: Vec<Vec<u8>>,
    /// The rank's buffer of an all_gather.
    mine: Vec<u8>,
    /// The buffers of all ranks of an all_gather.
    all: Gathered,
}

/// The step of `h` s from `t` of the blocks `blocks` of rank `rank` with the other ranks over
/// `exchange`: the parts from `rank * K` on, `K = blocks.len()`, in their order. The passes until
/// no value received across a cut changes, then the venous nodes and the booking, in `buffers`,
/// the rank's from step to step. Returns the passes.
///
/// Errors: [`VoxelError::Passes`] where the values still change after [`MAX_PASSES`] passes;
/// [`VoxelError::Exchange`] where the exchange fails; those of the blocks.
///
/// # Panics
///
/// Where the blocks are not the parts of the rank in their order.
pub(crate) fn step_on_rank(
    rank: usize,
    exchange: &dyn Exchange,
    blocks: &mut [impl PartSweep],
    buffers: &mut Buffers,
    t: f64,
    h: f64,
) -> Result<u32, VoxelError> {
    let k = blocks.len();
    for (b, block) in blocks.iter().enumerate() {
        assert_eq!(block.part(), rank * k + b, "the blocks of rank {rank}");
    }
    let routes = buffers.routes.take().unwrap_or_else(|| routes(blocks));
    let stepped = pass_loop(rank, exchange, blocks, &routes, buffers, t, h);
    buffers.routes = Some(routes);
    stepped
}

/// The passes of [`step_on_rank`] on the routes `routes` of the rank's blocks.
fn pass_loop(
    rank: usize,
    exchange: &dyn Exchange,
    blocks: &mut [impl PartSweep],
    routes: &Routes,
    buffers: &mut Buffers,
    t: f64,
    h: f64,
) -> Result<u32, VoxelError> {
    for block in blocks.iter_mut() {
        block.begin(t, h)?;
    }
    trade(rank, exchange, blocks, routes, buffers)?;
    for block in blocks.iter_mut() {
        block.settle();
    }
    buffers.changed.clear();
    buffers.changed.resize(blocks.len(), true);
    let mut pass = 0;
    loop {
        pass += 1;
        for (block, &changed) in blocks.iter_mut().zip(&buffers.changed) {
            if changed {
                block.sweep()?;
            }
        }
        trade(rank, exchange, blocks, routes, buffers)?;
        gather(rank, exchange, blocks, PartSweep::segments, buffers)?;
        for block in blocks.iter_mut() {
            block.set_segments(&buffers.all);
        }
        for (block, changed) in blocks.iter_mut().zip(&mut buffers.changed) {
            *changed = block.settle();
        }
        let mine = u8::from(buffers.changed.iter().any(|&c| c));
        exchange.all_gather(rank, &[mine], &mut buffers.all)?;
        if buffers.all.bytes.iter().all(|&c| c == 0) {
            break;
        }
        if pass == MAX_PASSES {
            return Err(VoxelError::Passes {
                field: blocks[0].field().to_owned(),
                passes: pass,
            });
        }
    }
    buffers.mine.clear();
    for block in blocks.iter_mut() {
        buffers.mine.extend_from_slice(block.venous_segments()?);
    }
    exchange.all_gather(rank, &buffers.mine, &mut buffers.all)?;
    for block in blocks.iter_mut() {
        block.set_venous_segments(&buffers.all)?;
        block.finish()?;
    }
    Ok(pass)
}

/// The routes of the cut values of `blocks`, the parts `rank * K ..` of a rank.
fn routes(blocks: &[impl PartSweep]) -> Routes {
    let k = blocks.len();
    let first = blocks.first().map_or(0, PartSweep::part);
    let mut routes = Routes {
        local: Vec::new(),
        remote: Vec::new(),
    };
    for (b, block) in blocks.iter().enumerate() {
        for &n in block.neighbours() {
            if (first..first + k).contains(&n) {
                routes.local.push((b, n - first));
            } else {
                routes.remote.push((b, n));
            }
        }
    }
    routes
}

/// Gives each block of `blocks` its neighbours' cut values: a block of the rank's by a copy, a
/// block of another rank's through one swap of the rank.
fn trade(
    rank: usize,
    exchange: &dyn Exchange,
    blocks: &mut [impl PartSweep],
    routes: &Routes,
    buffers: &mut Buffers,
) -> Result<(), VoxelError> {
    let k = blocks.len();
    for &(to, from) in &routes.local {
        let (receiver, sender) = pair(blocks, to, from);
        let (to_part, from_part) = (receiver.part(), sender.part());
        receiver
            .incoming(from_part)
            .copy_from_slice(sender.outgoing(to_part));
    }
    let n = routes.remote.len();
    buffers.sent.resize_with(n, Vec::new);
    buffers.received.resize_with(n, Vec::new);
    for (i, &(b, part)) in routes.remote.iter().enumerate() {
        buffers.sent[i].clear();
        buffers.sent[i].extend_from_slice(blocks[b].outgoing(part));
        let len = blocks[b].incoming(part).len();
        buffers.received[i].resize(len, 0);
    }
    let sends: Vec<Outgoing<'_>> = (routes.remote.iter().zip(&buffers.sent))
        .map(|(&(_, part), bytes)| Outgoing {
            to: part / k,
            bytes,
        })
        .collect();
    let mut receives: Vec<Incoming<'_>> = (routes.remote.iter().zip(&mut buffers.received))
        .map(|(&(_, part), bytes)| Incoming {
            from: part / k,
            bytes,
        })
        .collect();
    exchange.swap(rank, &sends, &mut receives)?;
    drop(receives);
    for (&(b, part), bytes) in routes.remote.iter().zip(&buffers.received) {
        blocks[b].incoming(part).copy_from_slice(bytes);
    }
    Ok(())
}

/// Gives every rank the bytes `of` each block of every rank, by rank and in a rank by block, in
/// `buffers.all`.
fn gather<B: PartSweep>(
    rank: usize,
    exchange: &dyn Exchange,
    blocks: &[B],
    of: impl Fn(&B) -> &[u8],
    buffers: &mut Buffers,
) -> Result<(), VoxelError> {
    buffers.mine.clear();
    for block in blocks {
        buffers.mine.extend_from_slice(of(block));
    }
    exchange.all_gather(rank, &buffers.mine, &mut buffers.all)
}

/// The blocks `to` and `from` of `blocks`, two of them.
fn pair<B>(blocks: &mut [B], to: usize, from: usize) -> (&mut B, &B) {
    assert_ne!(to, from, "a block is no neighbour of its own");
    if to < from {
        let (low, high) = blocks.split_at_mut(from);
        (&mut low[to], &high[0])
    } else {
        let (low, high) = blocks.split_at_mut(to);
        (&mut high[0], &low[from])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::HostExchange;

    /// A part whose received values change in every pass.
    struct Restless {
        pass: u32,
    }

    impl PartSweep for Restless {
        fn part(&self) -> usize {
            0
        }
        fn field(&self) -> &str {
            "ged"
        }
        fn neighbours(&self) -> &[usize] {
            &[]
        }
        fn begin(&mut self, _: f64, _: f64) -> Result<(), VoxelError> {
            Ok(())
        }
        fn sweep(&mut self) -> Result<(), VoxelError> {
            self.pass += 1;
            Ok(())
        }
        fn outgoing(&self, _: usize) -> &[u8] {
            &[]
        }
        fn segments(&self) -> &[u8] {
            &[]
        }
        fn incoming(&mut self, _: usize) -> &mut [u8] {
            &mut []
        }
        fn set_segments(&mut self, _: &Gathered) {}
        fn settle(&mut self) -> bool {
            true
        }
        fn venous_segments(&mut self) -> Result<&[u8], VoxelError> {
            Ok(&[])
        }
        fn set_venous_segments(&mut self, _: &Gathered) -> Result<(), VoxelError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), VoxelError> {
            panic!("a step that never settles does not finish");
        }
    }

    #[test]
    fn a_pass_loop_that_never_settles_stops_with_an_error() {
        let exchange = HostExchange::new(1);
        let mut blocks = [Restless { pass: 0 }];
        let mut buffers = Buffers::default();
        let error = step_on_rank(0, &*exchange, &mut blocks, &mut buffers, 0.0, 0.25).unwrap_err();
        match error {
            VoxelError::Passes { field, passes } => {
                assert_eq!((field.as_str(), passes), ("ged", MAX_PASSES));
            }
            other => panic!("not a Passes error: {other}"),
        }
        assert_eq!(blocks[0].pass, MAX_PASSES, "every pass swept");
    }
}
