//! The exchange between the cards of a run ([`Exchange`]) and its implementation on host threads
//! ([`HostExchange`]).
//!
//! Every rank (a card with its host thread) calls the same exchanges in the same order: a
//! [`swap`](Exchange::swap) of the bytes between neighbours (the halo layers of a slab) or an
//! [`all_gather`](Exchange::all_gather) of one buffer per rank. A rank that fails calls
//! [`abort`](Exchange::abort), which ends every call blocked or to come with an error instead of a
//! hang ([`on_ranks`] does it for a rank that returns an error or panics).

use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use crate::VoxelError;

/// The bytes a rank sends to rank `to` in a [`swap`](Exchange::swap).
#[derive(Debug, Clone, Copy)]
pub struct Outgoing<'a> {
    /// The receiving rank.
    pub to: usize,
    /// The bytes; the receiver's buffer for them has the same length.
    pub bytes: &'a [u8],
}

/// The buffer a rank receives the bytes of rank `from` in, in a [`swap`](Exchange::swap).
#[derive(Debug)]
pub struct Incoming<'a> {
    /// The sending rank.
    pub from: usize,
    /// The buffer, as long as the bytes the sender sends.
    pub bytes: &'a mut [u8],
}

/// The buffers of all ranks an [`all_gather`](Exchange::all_gather) gives, reused between calls.
#[derive(Debug, Default, Clone)]
pub struct Gathered {
    /// The buffers of the ranks, one after the other in rank order.
    pub bytes: Vec<u8>,
    /// Rank `r`'s buffer is `bytes[offsets[r]..offsets[r + 1]]`.
    pub offsets: Vec<usize>,
}

impl Gathered {
    /// The buffer of rank `rank`.
    pub fn of(&self, rank: usize) -> &[u8] {
        &self.bytes[self.offsets[rank]..self.offsets[rank + 1]]
    }
}

/// The traffic between the ranks of a run. All ranks call the same methods in the same order;
/// the calls are collective, and a rank which cannot continue calls [`abort`](Exchange::abort).
pub trait Exchange: Send + Sync {
    /// The number of ranks.
    fn ranks(&self) -> usize;

    /// Sends `sends` to their ranks and fills `receives` from theirs. Every send of a rank is
    /// received by the rank it names, in a buffer of the same length; a rank receives from the
    /// ranks it lists, which are the ranks that list it in their sends. Returns when this rank's
    /// receives are filled and its sends are no longer read.
    ///
    /// # Errors
    /// [`VoxelError::Exchange`] if a rank aborted or the sends and receives do not match.
    fn swap(
        &self,
        rank: usize,
        sends: &[Outgoing<'_>],
        receives: &mut [Incoming<'_>],
    ) -> Result<(), VoxelError>;

    /// Gives every rank the buffers `mine` of all ranks, in rank order, in `all`.
    ///
    /// # Errors
    /// [`VoxelError::Exchange`] if a rank aborted.
    fn all_gather(&self, rank: usize, mine: &[u8], all: &mut Gathered) -> Result<(), VoxelError>;

    /// Ends every call of every rank, blocked or to come, with [`VoxelError::Exchange`] naming
    /// `rank` and `reason`. The first abort stays; later ones change nothing.
    fn abort(&self, rank: usize, reason: &str);

    /// Starts a run of the ranks ([`on_ranks`]): no rank has returned.
    fn open(&self);

    /// The rank `rank` has returned from its run: a call of another rank waiting for it, blocked
    /// or to come, ends with [`VoxelError::Exchange`] naming both ranks.
    fn returned(&self, rank: usize);
}

/// What the barrier holds: the ranks waiting, the number of rounds so far, the abort and the
/// first rank that returned from its run.
struct BarrierState {
    waiting: usize,
    generation: u64,
    aborted: Option<String>,
    returned: Option<usize>,
}

/// Why a wait at the barrier ended without all ranks.
enum Stop {
    /// The exchange was aborted, for this reason.
    Aborted(String),
    /// This rank returned from its run, and will not arrive.
    Returned(usize),
}

/// A barrier of `ranks` threads which can be poisoned: an abort wakes every thread waiting and
/// fails every later wait (`std::sync::Barrier` cannot be ended).
struct Barrier {
    ranks: usize,
    state: Mutex<BarrierState>,
    released: Condvar,
}

impl Barrier {
    fn new(ranks: usize) -> Barrier {
        Barrier {
            ranks,
            state: Mutex::new(BarrierState {
                waiting: 0,
                generation: 0,
                aborted: None,
                returned: None,
            }),
            released: Condvar::new(),
        }
    }

    /// The state; a poisoned lock (a rank panicked) still holds a consistent state.
    fn lock(&self) -> MutexGuard<'_, BarrierState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits for all ranks; stopped when the exchange is or gets aborted, or a rank returns from
    /// its run, before the last rank arrives.
    fn wait(&self) -> Result<(), Stop> {
        let mut state = self.lock();
        if let Some(reason) = &state.aborted {
            return Err(Stop::Aborted(reason.clone()));
        }
        if let Some(rank) = state.returned {
            return Err(Stop::Returned(rank));
        }
        state.waiting += 1;
        if state.waiting == self.ranks {
            state.waiting = 0;
            state.generation += 1;
            self.released.notify_all();
            return Ok(());
        }
        let generation = state.generation;
        loop {
            state = self.released.wait(state).unwrap_or_else(|e| e.into_inner());
            if state.generation != generation {
                return Ok(());
            }
            if let Some(reason) = &state.aborted {
                return Err(Stop::Aborted(reason.clone()));
            }
            if let Some(rank) = state.returned {
                return Err(Stop::Returned(rank));
            }
        }
    }

    /// No rank has returned: a new run of the ranks starts.
    fn open(&self) {
        self.lock().returned = None;
    }

    /// The rank `rank` returned from its run; the first one stays.
    fn returned(&self, rank: usize) {
        let mut state = self.lock();
        state.returned.get_or_insert(rank);
        self.released.notify_all();
    }

    fn abort(&self, reason: String) {
        let mut state = self.lock();
        if state.aborted.is_none() {
            state.aborted = Some(reason);
        }
        self.released.notify_all();
    }

    fn aborted(&self) -> Option<String> {
        self.lock().aborted.clone()
    }
}

/// The kind of a collective call.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Swap,
    AllGather,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Swap => "swap",
            Kind::AllGather => "all_gather",
        }
    }
}

/// The collective call a rank is in: its number (the calls of a rank count from 1) and its kind.
/// All ranks are in the same call between the two barriers of it.
#[derive(Clone, Copy)]
struct Call {
    round: u64,
    kind: Kind,
}

/// What a rank staged for another: the bytes, which stay (with their capacity) after they are
/// copied out, and the round that staged them (0: none yet). Only the bytes of the current round
/// are read, so the bytes of an earlier one are never taken for them.
struct Mail {
    round: u64,
    bytes: Vec<u8>,
}

/// The exchange of ranks which are threads of one process: a sender stages its bytes in the
/// mailbox of the receiver, a barrier later the receiver copies them out, and another barrier
/// lets the senders go on. The mailboxes and gather buffers keep their capacity: no allocation
/// after the first call of a size. Calls which do not match (a send nobody receives, a receive
/// nobody sends, other sizes, a swap against an all_gather) abort the exchange with an error.
pub struct HostExchange {
    ranks: usize,
    barrier: Barrier,
    /// `mail[from * ranks + to]`.
    mail: Vec<Mutex<Mail>>,
    /// The buffer of each rank in an `all_gather`.
    gather: Vec<Mutex<Vec<u8>>>,
    /// The call each rank is in.
    calls: Vec<Mutex<Call>>,
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl HostExchange {
    /// The exchange of `ranks` threads (at least one).
    pub fn new(ranks: usize) -> Arc<HostExchange> {
        let ranks = ranks.max(1);
        Arc::new(HostExchange {
            ranks,
            barrier: Barrier::new(ranks),
            mail: (0..ranks * ranks)
                .map(|_| {
                    Mutex::new(Mail {
                        round: 0,
                        bytes: Vec::new(),
                    })
                })
                .collect(),
            gather: (0..ranks).map(|_| Mutex::new(Vec::new())).collect(),
            calls: (0..ranks)
                .map(|_| {
                    Mutex::new(Call {
                        round: 0,
                        kind: Kind::Swap,
                    })
                })
                .collect(),
        })
    }

    /// Aborts the exchange for the error `message` of `rank` and returns it.
    fn fail(&self, rank: usize, message: String) -> VoxelError {
        self.abort(rank, &message);
        VoxelError::Exchange(self.barrier.aborted().unwrap_or(message))
    }

    fn check_rank(&self, rank: usize) -> Result<(), VoxelError> {
        if rank < self.ranks {
            return Ok(());
        }
        Err(self.fail(rank, format!("rank {rank} of {} ranks", self.ranks)))
    }

    /// Waits at the barrier in the call of `rank`; a rank that returned from its run aborts the
    /// exchange with an error naming it and the call `rank` is in.
    fn wait(&self, rank: usize) -> Result<(), VoxelError> {
        match self.barrier.wait() {
            Ok(()) => Ok(()),
            Err(Stop::Aborted(reason)) => Err(VoxelError::Exchange(reason)),
            Err(Stop::Returned(other)) => {
                let call = *locked(&self.calls[rank]);
                Err(self.fail(
                    rank,
                    format!(
                        "rank {other} has returned while rank {rank} is in {} number {}",
                        call.kind.name(),
                        call.round
                    ),
                ))
            }
        }
    }

    /// Enters the next call of `rank`, of `kind`; its round.
    fn begin(&self, rank: usize, kind: Kind) -> u64 {
        let mut call = locked(&self.calls[rank]);
        call.round += 1;
        call.kind = kind;
        call.round
    }

    /// Checks, between the barriers, that every rank is in the call `round` of `kind`.
    fn agree(&self, rank: usize, round: u64, kind: Kind) -> Result<(), VoxelError> {
        for (other, call) in self.calls.iter().enumerate() {
            let call = *locked(call);
            if call.round != round || call.kind != kind {
                return Err(self.fail(
                    rank,
                    format!(
                        "rank {rank} is in {} number {round} where rank {other} is in {} number {}",
                        kind.name(),
                        call.kind.name(),
                        call.round
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The arguments of a swap of `rank` as they must be: other ranks of the exchange, each once.
    fn check_swap(
        &self,
        rank: usize,
        sends: &[Outgoing<'_>],
        receives: &[Incoming<'_>],
    ) -> Result<(), VoxelError> {
        for (n, send) in sends.iter().enumerate() {
            let to = send.to;
            if to >= self.ranks || to == rank {
                return Err(self.fail(rank, format!("rank {rank} sends to rank {to}")));
            }
            if sends[..n].iter().any(|earlier| earlier.to == to) {
                return Err(self.fail(rank, format!("rank {rank} sends to rank {to} twice")));
            }
        }
        for (n, receive) in receives.iter().enumerate() {
            let from = receive.from;
            if from >= self.ranks || from == rank {
                return Err(self.fail(rank, format!("rank {rank} receives from rank {from}")));
            }
            if receives[..n].iter().any(|earlier| earlier.from == from) {
                return Err(self.fail(rank, format!("rank {rank} receives from rank {from} twice")));
            }
        }
        Ok(())
    }
}

impl Exchange for HostExchange {
    fn ranks(&self) -> usize {
        self.ranks
    }

    fn swap(
        &self,
        rank: usize,
        sends: &[Outgoing<'_>],
        receives: &mut [Incoming<'_>],
    ) -> Result<(), VoxelError> {
        self.check_rank(rank)?;
        self.check_swap(rank, sends, receives)?;
        let round = self.begin(rank, Kind::Swap);
        for send in sends {
            let mut mail = locked(&self.mail[rank * self.ranks + send.to]);
            mail.round = round;
            mail.bytes.clear();
            mail.bytes.extend_from_slice(send.bytes);
        }
        self.wait(rank)?;
        self.agree(rank, round, Kind::Swap)?;
        for receive in receives.iter_mut() {
            let from = receive.from;
            let mail = locked(&self.mail[from * self.ranks + rank]);
            let wanted = receive.bytes.len();
            if mail.round != round {
                return Err(self.fail(
                    rank,
                    format!(
                        "rank {from} sends nothing to rank {rank}, which expects {wanted} bytes"
                    ),
                ));
            }
            if mail.bytes.len() != wanted {
                let sent = mail.bytes.len();
                return Err(self.fail(
                    rank,
                    format!(
                        "rank {from} sends {sent} bytes to rank {rank}, which expects {wanted}"
                    ),
                ));
            }
            receive.bytes.copy_from_slice(&mail.bytes);
        }
        for from in (0..self.ranks).filter(|&from| from != rank) {
            let sent = locked(&self.mail[from * self.ranks + rank]).round == round;
            if sent && !receives.iter().any(|receive| receive.from == from) {
                return Err(self.fail(
                    rank,
                    format!("rank {from} sends to rank {rank}, which does not receive from it"),
                ));
            }
        }
        self.wait(rank)
    }

    fn all_gather(&self, rank: usize, mine: &[u8], all: &mut Gathered) -> Result<(), VoxelError> {
        self.check_rank(rank)?;
        let round = self.begin(rank, Kind::AllGather);
        {
            let mut slot = locked(&self.gather[rank]);
            slot.clear();
            slot.extend_from_slice(mine);
        }
        self.wait(rank)?;
        self.agree(rank, round, Kind::AllGather)?;
        all.bytes.clear();
        all.offsets.clear();
        all.offsets.push(0);
        for slot in &self.gather {
            all.bytes.extend_from_slice(&locked(slot));
            all.offsets.push(all.bytes.len());
        }
        self.wait(rank)
    }

    fn abort(&self, rank: usize, reason: &str) {
        self.barrier.abort(format!("rank {rank}: {reason}"));
    }

    fn open(&self) {
        self.barrier.open();
    }

    fn returned(&self, rank: usize) {
        self.barrier.returned(rank);
    }
}

/// Runs `f(rank)` on one scoped thread per rank of `exchange` and returns the results in rank
/// order. A rank which returns an error or panics aborts the exchange, and one which returns
/// while another still waits for it in a call ends that call with an error, so that the others
/// end with an error instead of waiting for it; the error returned is the first one by rank that is
/// not itself the effect of the abort ([`VoxelError::Exchange`]), else the first one. A panic
/// goes on in the caller.
///
/// # Errors
/// The error of a rank, as above.
pub fn on_ranks<T: Send>(
    exchange: Arc<dyn Exchange>,
    f: impl Fn(usize) -> Result<T, VoxelError> + Sync,
) -> Result<Vec<T>, VoxelError> {
    let ranks = exchange.ranks();
    exchange.open();
    let results: Vec<std::thread::Result<Result<T, VoxelError>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..ranks)
            .map(|rank| {
                let exchange = &exchange;
                let f = &f;
                scope.spawn(move || {
                    let outcome =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(rank)));
                    match &outcome {
                        Ok(Err(error)) => exchange.abort(rank, &error.to_string()),
                        Err(_) => exchange.abort(rank, "panicked"),
                        Ok(Ok(_)) => exchange.returned(rank),
                    }
                    outcome
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(Err))
            .collect()
    });
    let mut values = Vec::with_capacity(ranks);
    let mut first_error: Option<VoxelError> = None;
    let mut cause: Option<VoxelError> = None;
    for result in results {
        match result {
            Err(payload) => std::panic::resume_unwind(payload),
            Ok(Ok(value)) => values.push(value),
            Ok(Err(error)) => {
                if !matches!(error, VoxelError::Exchange(_)) && cause.is_none() {
                    cause = Some(error);
                } else if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
    }
    match cause.or(first_error) {
        Some(error) => Err(error),
        None => Ok(values),
    }
}
