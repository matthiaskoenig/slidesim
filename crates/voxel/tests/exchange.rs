//! The exchange between ranks on host threads: swaps between neighbours, the gather of every
//! rank's bytes, a failing rank which ends the others, and one rank alone.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use voxel::VoxelError;
use voxel::partition::{Exchange, Gathered, HostExchange, Incoming, Outgoing, on_ranks};

// The allocations of this thread, counted by `Counting`.
thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

/// The system allocator which counts the allocations of each thread.
struct Counting;

// SAFETY: every call goes to the system allocator unchanged; the count is a thread local cell.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Runs `body` on a thread and fails the test if it has not ended within 10 s: a hang of the
/// exchange (on a thread of its own, which the test leaves behind) fails the test.
fn bounded(body: impl FnOnce() + Send + 'static) {
    let (done, ended) = mpsc::channel();
    std::thread::spawn(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
        let _ = done.send(outcome);
    });
    match ended.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(())) => {}
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        Err(_) => panic!("the exchange did not end within 10 s: it hangs"),
    }
}

/// The error of `on_ranks` over `ranks` ranks which run `f`: it must be an exchange error whose
/// message contains `needle`.
fn exchange_error(
    ranks: usize,
    needle: &str,
    f: impl Fn(&dyn Exchange, usize) -> Result<(), VoxelError> + Sync + Send + 'static,
) {
    let needle = needle.to_string();
    bounded(move || {
        let exchange = HostExchange::new(ranks);
        let shared: Arc<dyn Exchange> = exchange.clone();
        let result = on_ranks(shared, |rank| f(&*exchange, rank));
        match result {
            Err(VoxelError::Exchange(message)) => {
                assert!(message.contains(&needle), "{message:?} lacks {needle:?}")
            }
            other => panic!("expected an exchange error, got {other:?}"),
        }
    });
}

/// The next value of a xorshift sequence.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// The bytes rank `from` sends to rank `to` in `round`, `len` long.
fn bytes_of(from: usize, to: usize, round: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (from * 31 + to * 17 + round * 7 + i) as u8)
        .collect()
}

/// The length of what `from` sends `to` in `round`: the same on both sides, from the round alone.
fn length_of(from: usize, to: usize, round: usize) -> usize {
    let mut state = 0x9e37_79b9_7f4a_7c15 ^ ((from * 8 + to) as u64) << 32 ^ round as u64;
    (next(&mut state) % 5000) as usize
}

#[test]
fn a_swap_delivers_each_neighbours_bytes() {
    bounded(|| {
        const RANKS: usize = 5;
        let exchange: Arc<dyn Exchange> = HostExchange::new(RANKS);
        let checked = on_ranks(exchange.clone(), |rank| {
            let neighbours: Vec<usize> =
                [rank.checked_sub(1), Some(rank + 1).filter(|&r| r < RANKS)]
                    .into_iter()
                    .flatten()
                    .collect();
            let mut received = 0usize;
            for round in 0..100 {
                let sent: Vec<Vec<u8>> = neighbours
                    .iter()
                    .map(|&to| bytes_of(rank, to, round, length_of(rank, to, round)))
                    .collect();
                let mut buffers: Vec<Vec<u8>> = neighbours
                    .iter()
                    .map(|&from| vec![0; length_of(from, rank, round)])
                    .collect();
                let sends: Vec<Outgoing<'_>> = neighbours
                    .iter()
                    .zip(&sent)
                    .map(|(&to, bytes)| Outgoing { to, bytes })
                    .collect();
                let mut receives: Vec<Incoming<'_>> = neighbours
                    .iter()
                    .zip(buffers.iter_mut())
                    .map(|(&from, bytes)| Incoming { from, bytes })
                    .collect();
                exchange.swap(rank, &sends, &mut receives)?;
                for (&from, got) in neighbours.iter().zip(&buffers) {
                    let want = bytes_of(from, rank, round, length_of(from, rank, round));
                    assert_eq!(*got, want, "rank {rank} from {from} in round {round}");
                    received += got.len();
                }
            }
            Ok(received)
        })
        .unwrap();
        assert!(checked.iter().all(|&n| n > 0));
    });
}

#[test]
fn all_gather_gives_every_rank_the_same_bytes_in_rank_order() {
    bounded(|| {
        const RANKS: usize = 5;
        let exchange: Arc<dyn Exchange> = HostExchange::new(RANKS);
        let gathered = on_ranks(exchange.clone(), |rank| {
            let mine = vec![rank as u8 + 1; 3 * rank + 1];
            let mut all = Gathered::default();
            // Twice: the second call reuses the buffers.
            for _ in 0..2 {
                exchange.all_gather(rank, &mine, &mut all)?;
            }
            Ok(all)
        })
        .unwrap();
        let mut want = Vec::new();
        let mut offsets = vec![0];
        for r in 0..RANKS {
            want.extend(vec![r as u8 + 1; 3 * r + 1]);
            offsets.push(want.len());
        }
        for all in &gathered {
            assert_eq!(all.bytes, want);
            assert_eq!(all.offsets, offsets);
            assert_eq!(all.of(2), &[3u8; 7]);
        }
    });
}

#[test]
fn a_failing_rank_ends_the_others_with_an_error_not_a_hang() {
    bounded(|| {
        const RANKS: usize = 5;
        let exchange: Arc<dyn Exchange> = HostExchange::new(RANKS);
        let others: Mutex<Vec<(usize, VoxelError)>> = Mutex::new(Vec::new());
        let start = Instant::now();
        let result = on_ranks::<()>(exchange.clone(), |rank| {
            if rank == 2 {
                return Err(VoxelError::Grid("rank 2 failed first".into()));
            }
            // Blocked in a swap with the partner (0 and 1, 3 and 4), then in a gather,
            // whichever the abort finds.
            let mut all = Gathered::default();
            let error = loop {
                let sent = [rank as u8; 8];
                let mut got = [0u8; 8];
                let neighbour = if rank < 2 { 1 - rank } else { 7 - rank };
                let swapped = exchange.swap(
                    rank,
                    &[Outgoing {
                        to: neighbour,
                        bytes: &sent,
                    }],
                    &mut [Incoming {
                        from: neighbour,
                        bytes: &mut got,
                    }],
                );
                if let Err(e) = swapped.and_then(|()| exchange.all_gather(rank, &sent, &mut all)) {
                    break e;
                }
            };
            others.lock().unwrap().push((rank, error));
            Err(VoxelError::Exchange("the rank's own".into()))
        });
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "took {:?}",
            start.elapsed()
        );
        match result {
            Err(VoxelError::Grid(message)) => assert_eq!(message, "rank 2 failed first"),
            other => panic!("expected rank 2's error, got {other:?}"),
        }
        let others = others.into_inner().unwrap();
        assert_eq!(others.len(), RANKS - 1);
        for (rank, error) in &others {
            match error {
                VoxelError::Exchange(message) => {
                    assert!(message.contains("rank 2"), "rank {rank}: {message}")
                }
                other => panic!("rank {rank}: expected an exchange error, got {other:?}"),
            }
        }
        // The exchange stays aborted.
        assert!(matches!(
            exchange.all_gather(0, &[], &mut Gathered::default()),
            Err(VoxelError::Exchange(_))
        ));
    });
}

#[test]
fn one_rank_swaps_with_no_one() {
    let exchange = HostExchange::new(1);
    assert_eq!(exchange.ranks(), 1);
    exchange.swap(0, &[], &mut []).unwrap();
    let mut all = Gathered::default();
    exchange.all_gather(0, &[4, 5, 6], &mut all).unwrap();
    assert_eq!(all.bytes, [4, 5, 6]);
    assert_eq!(all.offsets, [0, 3]);
    exchange.all_gather(0, &[], &mut all).unwrap();
    assert_eq!(all.offsets, [0, 0]);
}

#[test]
fn a_send_its_receiver_does_not_list_is_an_error() {
    exchange_error(2, "sends", |exchange, rank| {
        let sends = [Outgoing {
            to: 1,
            bytes: &[1, 2, 3],
        }];
        exchange.swap(rank, if rank == 0 { &sends } else { &[] }, &mut [])
    });
}

#[test]
fn a_receive_the_sender_does_not_send_is_an_error_not_the_last_rounds_bytes() {
    exchange_error(2, "nothing", |exchange, rank| {
        // Round 1: a real swap; round 2: rank 1 expects bytes which rank 0 does not send.
        let mut got = [0u8; 3];
        let sends = [Outgoing {
            to: 1,
            bytes: &[1, 2, 3],
        }];
        if rank == 0 {
            exchange.swap(rank, &sends, &mut [])?;
            exchange.swap(rank, &[], &mut [])
        } else {
            exchange.swap(
                rank,
                &[],
                &mut [Incoming {
                    from: 0,
                    bytes: &mut got,
                }],
            )?;
            assert_eq!(got, [1, 2, 3]);
            exchange.swap(
                rank,
                &[],
                &mut [Incoming {
                    from: 0,
                    bytes: &mut got,
                }],
            )
        }
    });
}

#[test]
fn two_sends_to_one_rank_are_an_error() {
    exchange_error(2, "twice", |exchange, rank| {
        let sends = [
            Outgoing { to: 1, bytes: &[1] },
            Outgoing { to: 1, bytes: &[2] },
        ];
        let mut got = [0u8; 1];
        if rank == 0 {
            exchange.swap(rank, &sends, &mut [])
        } else {
            exchange.swap(
                rank,
                &[],
                &mut [Incoming {
                    from: 0,
                    bytes: &mut got,
                }],
            )
        }
    });
}

#[test]
fn two_receives_from_one_rank_are_an_error() {
    exchange_error(2, "twice", |exchange, rank| {
        let mut a = [0u8; 1];
        let mut b = [0u8; 1];
        if rank == 0 {
            exchange.swap(rank, &[Outgoing { to: 1, bytes: &[1] }], &mut [])
        } else {
            exchange.swap(
                rank,
                &[],
                &mut [
                    Incoming {
                        from: 0,
                        bytes: &mut a,
                    },
                    Incoming {
                        from: 0,
                        bytes: &mut b,
                    },
                ],
            )
        }
    });
}

#[test]
fn a_swap_against_an_all_gather_is_an_error() {
    exchange_error(2, "all_gather", |exchange, rank| {
        if rank == 0 {
            exchange.swap(rank, &[], &mut [])
        } else {
            exchange.all_gather(rank, &[1], &mut Gathered::default())
        }
    });
}

#[test]
fn a_rank_that_returns_early_ends_the_others_with_an_error_not_a_hang() {
    // Rank 0 gathers once and returns; ranks 1 and 2 gather twice: the second gather of each
    // fails, naming the rank which returned.
    exchange_error(3, "rank 0 has returned while rank", |exchange, rank| {
        let calls = if rank == 0 { 1 } else { 2 };
        for _ in 0..calls {
            exchange.all_gather(rank, &[1], &mut Gathered::default())?;
        }
        Ok(())
    });
}

#[test]
fn ranks_that_return_together_leave_the_exchange_open_for_the_next_run() {
    bounded(|| {
        let exchange: Arc<dyn Exchange> = HostExchange::new(3);
        for run in 0..3 {
            let gathered = on_ranks(Arc::clone(&exchange), |rank| {
                let mut all = Gathered::default();
                exchange.all_gather(rank, &[rank as u8], &mut all)?;
                Ok(all.of(2).to_vec())
            })
            .unwrap_or_else(|e| panic!("run {run}: {e}"));
            assert_eq!(gathered, vec![vec![2u8]; 3], "run {run}");
        }
    });
}

#[test]
fn a_swap_allocates_nothing_after_its_first_call_of_a_size() {
    bounded(|| {
        const RANKS: usize = 3;
        let exchange: Arc<dyn Exchange> = HostExchange::new(RANKS);
        let allocated = on_ranks(exchange.clone(), |rank| {
            let next = (rank + 1) % RANKS;
            let previous = (rank + RANKS - 1) % RANKS;
            let sent = vec![rank as u8; 4096];
            let mut got = vec![0u8; 4096];
            let mine = vec![rank as u8; 100];
            let mut all = Gathered::default();
            let mut round = |exchange: &dyn Exchange| -> Result<(), VoxelError> {
                exchange.swap(
                    rank,
                    &[Outgoing {
                        to: next,
                        bytes: &sent,
                    }],
                    &mut [Incoming {
                        from: previous,
                        bytes: &mut got,
                    }],
                )?;
                exchange.all_gather(rank, &mine, &mut all)
            };
            round(&*exchange)?;
            let before = ALLOCATIONS.with(Cell::get);
            for _ in 0..20 {
                round(&*exchange)?;
            }
            Ok(ALLOCATIONS.with(Cell::get) - before)
        })
        .unwrap();
        assert_eq!(allocated, [0; RANKS]);
    });
}
