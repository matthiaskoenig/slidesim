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
}

/// What the barrier holds: the ranks waiting, the number of rounds so far and the abort.
struct BarrierState {
    waiting: usize,
    generation: u64,
    aborted: Option<String>,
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
            }),
            released: Condvar::new(),
        }
    }

    /// The state; a poisoned lock (a rank panicked) still holds a consistent state.
    fn lock(&self) -> MutexGuard<'_, BarrierState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits for all ranks; an error when the exchange is or gets aborted before the last rank
    /// arrives.
    fn wait(&self) -> Result<(), VoxelError> {
        let mut state = self.lock();
        if let Some(reason) = &state.aborted {
            return Err(VoxelError::Exchange(reason.clone()));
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
                return Err(VoxelError::Exchange(reason.clone()));
            }
        }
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

/// What a rank sent to another in the current swap: `None` until sent and after received.
type Mail = Mutex<Option<Vec<u8>>>;

/// The exchange of ranks which are threads of one process: a sender stages its bytes in the
/// mailbox of the receiver, a barrier later the receiver copies them out, and another barrier
/// lets the senders go on. The mailboxes and gather buffers keep their capacity: no allocation
/// after the first call of a size.
pub struct HostExchange {
    ranks: usize,
    barrier: Barrier,
    /// `mail[from * ranks + to]`.
    mail: Vec<Mail>,
    /// The buffer of each rank in an `all_gather`.
    gather: Vec<Mutex<Vec<u8>>>,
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
            mail: (0..ranks * ranks).map(|_| Mutex::new(None)).collect(),
            gather: (0..ranks).map(|_| Mutex::new(Vec::new())).collect(),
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
        for send in sends {
            if send.to >= self.ranks || send.to == rank {
                let to = send.to;
                return Err(self.fail(rank, format!("rank {rank} sends to rank {to}")));
            }
            let mut mail = locked(&self.mail[rank * self.ranks + send.to]);
            let buffer = mail.get_or_insert_with(Vec::new);
            buffer.clear();
            buffer.extend_from_slice(send.bytes);
        }
        self.barrier.wait()?;
        let mut mismatch = None;
        for receive in receives.iter_mut() {
            if receive.from >= self.ranks || receive.from == rank {
                mismatch = Some(format!("rank {rank} receives from rank {}", receive.from));
                break;
            }
            let mut mail = locked(&self.mail[receive.from * self.ranks + rank]);
            match mail.as_ref() {
                Some(sent) if sent.len() == receive.bytes.len() => {
                    receive.bytes.copy_from_slice(sent);
                }
                Some(sent) => {
                    mismatch = Some(format!(
                        "rank {} sends {} bytes to rank {rank}, which expects {}",
                        receive.from,
                        sent.len(),
                        receive.bytes.len()
                    ));
                    break;
                }
                None => {
                    mismatch = Some(format!(
                        "rank {} sends nothing to rank {rank}, which expects {} bytes",
                        receive.from,
                        receive.bytes.len()
                    ));
                    break;
                }
            }
            // Received: a later swap which sends nothing here is seen as such. The buffer
            // stays in the mailbox for its capacity.
            *mail = None;
        }
        if let Some(message) = mismatch {
            return Err(self.fail(rank, message));
        }
        self.barrier.wait()
    }

    fn all_gather(&self, rank: usize, mine: &[u8], all: &mut Gathered) -> Result<(), VoxelError> {
        self.check_rank(rank)?;
        {
            let mut slot = locked(&self.gather[rank]);
            slot.clear();
            slot.extend_from_slice(mine);
        }
        self.barrier.wait()?;
        all.bytes.clear();
        all.offsets.clear();
        all.offsets.push(0);
        for slot in &self.gather {
            all.bytes.extend_from_slice(&locked(slot));
            all.offsets.push(all.bytes.len());
        }
        self.barrier.wait()
    }

    fn abort(&self, rank: usize, reason: &str) {
        self.barrier.abort(format!("rank {rank}: {reason}"));
    }
}

/// Runs `f(rank)` on one scoped thread per rank of `exchange` and returns the results in rank
/// order. A rank which returns an error or panics aborts the exchange, so that the others end
/// with an error instead of waiting for it; the error returned is the first one by rank that is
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
                        Ok(Ok(_)) => {}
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
