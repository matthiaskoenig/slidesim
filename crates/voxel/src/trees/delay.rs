//! The delays of the trees ([`Delays`]): each inlet's packets in a ring of the last steps, each
//! outlet's delivery the parts of the packets its routes carry whose time `t - tau` has passed,
//! split in time by the cumulative fraction of each packet's step (two taps for equal steps), the
//! value an outlet carries the inlet's value at `t - tau`, linear between the packets' ends
//! (docs/superpowers/specs/2026-12-12-voxel-delay-trees-design.md, "The sub-step rule" and "The
//! step").
//!
//! A step runs [`Delays::begin`] (the roots' packets in, the wells' outlets out), the consumer's
//! [`Delays::outlet`], [`Delays::take`] and [`Delays::collect`], then [`Delays::finish`] (the
//! collected packets in, the roots' outlets out, the step's books). A ring grows where a step
//! shorter than `dt` would overwrite a packet a route still reads, and keeps the packets a
//! restored pass of up to `window` steps reads again.

use std::ops::{Add, Sub};
use std::sync::Arc;

use crate::reduce::{Accumulator, Neumaier};
use crate::trees::split::{elapsed, fraction, left_by, part};
use crate::trees::{End, PREFIX_ONE, Routes};

/// An amount the trees carry: a packet an inlet takes in during one step, a route's part of it,
/// an outlet's delivery. Its parts sum to it: in double to rounding, in fixed point exactly.
pub trait Packet:
    Copy + Default + Send + Sync + 'static + Add<Output = Self> + Sub<Output = Self>
{
    /// The concentration a packet carries.
    type Value: Copy + Default + Send + Sync;
    /// A sum of packets: the trees' content of a lane.
    type Total: Default + Clone + Send;

    /// The part of the packet on a route whose inlet's prefix weights before it and up to it are
    /// `before` and `upto` ([`crate::trees::Route::prefix`]), `before <= upto`: the parts of an
    /// inlet's routes, `before` of each the last one's `upto` from 0 to
    /// [`crate::trees::PREFIX_ONE`], sum to the packet, exactly in fixed point and to the
    /// rounding of the parts in double, whatever the routes' shares sum to.
    fn route_part(self, before: u64, upto: u64) -> Self;

    /// The part of a route's part of the packet of the step from `start` for `h` s that leaves
    /// while the inlet's time seen at the outlet, `t - tau`, runs from `from` to `to`: the
    /// difference of the packet's cumulative fractions `clamp((x - start) / h, 0, 1)` at the two,
    /// exactly 1 from `start + h` on.
    fn time_part(self, start: f64, h: f64, from: f64, to: f64) -> Self;

    /// `total` with the packet added.
    fn add_to(self, total: &mut Self::Total);

    /// `total` with the packet taken away.
    fn subtract_from(self, total: &mut Self::Total);

    /// `a + f (b - a)`, in this increment form so that equal values stay to the bit, without a
    /// fused multiply-add.
    fn interpolate(a: Self::Value, b: Self::Value, f: f64) -> Self::Value;

    /// The packet in double: its amount, or its units.
    fn to_f64(self) -> f64;
}

impl Packet for f64 {
    type Value = f64;
    type Total = Neumaier;

    /// `x c_upto - x c_before`, `c = prefix / 2^63` in double (the prefix rounded to double
    /// once, the division by a power of 2 exact): the first route's `c_before` is exactly 0 and
    /// the last one's `c_upto` exactly 1, so the parts of a packet telescope to it and the
    /// content keeps no remainder `x (1 - sum share)` that no piece shows.
    fn route_part(self, before: u64, upto: u64) -> f64 {
        let c = |prefix: u64| prefix as f64 / PREFIX_ONE as f64;
        self * c(upto) - self * c(before)
    }

    fn time_part(self, start: f64, h: f64, from: f64, to: f64) -> f64 {
        self * elapsed(to, start, h) - self * elapsed(from, start, h)
    }

    fn add_to(self, total: &mut Neumaier) {
        total.add(self);
    }

    fn subtract_from(self, total: &mut Neumaier) {
        total.add(-self);
    }

    fn interpolate(a: f64, b: f64, f: f64) -> f64 {
        a + f * (b - a)
    }

    fn to_f64(self) -> f64 {
        self
    }
}

/// The fixed point: a packet of units of the lane's `2^-e` mM um^3, split exactly by the route's
/// prefix weights ([`part`]) and by the packet's cumulative time fractions ([`fraction`],
/// [`left_by`]), the content an exact `i128`, the values in single. The values are set by the
/// consumer as in double ([`Delays::set_value`]); [`crate::trees::value_of`] is the mixing-cup
/// value of a slot from its integer sum, the same in any order of the atomics that collect it.
impl Packet for i64 {
    type Value = f32;
    type Total = i128;

    fn route_part(self, before: u64, upto: u64) -> i64 {
        // `part` needs `before <= upto` (checked in debug only): an inlet's prefixes never
        // decrease, its shares above 0 summed in order and rounded once each, the last one
        // [`PREFIX_ONE`] ([`crate::trees::Route::prefix`]), and `before` is the route before's.
        part(self, before, upto)
    }

    fn time_part(self, start: f64, h: f64, from: f64, to: f64) -> i64 {
        left_by(self, fraction(to, 0.0, start, h)) - left_by(self, fraction(from, 0.0, start, h))
    }

    fn add_to(self, total: &mut i128) {
        *total += i128::from(self);
    }

    fn subtract_from(self, total: &mut i128) {
        *total -= i128::from(self);
    }

    fn interpolate(a: f32, b: f32, f: f64) -> f32 {
        a + f as f32 * (b - a)
    }

    fn to_f64(self) -> f64 {
        self as f64
    }
}

/// A step in the time ring: its start and its length in s.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Slot {
    /// The step's start.
    start: f64,
    /// Its length.
    h: f64,
}

impl Slot {
    /// The step's end, `start + h`: its packet's time, the next step's delivery's start.
    pub(super) fn end(self) -> f64 {
        self.start + self.h
    }
}

/// A route as the delays read it.
#[derive(Debug, Clone, Copy)]
struct Read {
    /// The inlet.
    inlet: usize,
    /// The delay in s, `max(tau, dt)` for a lagged route.
    tau: f64,
    /// The inlet's prefix weight before the route.
    before: u64,
    /// The prefix weight up to it.
    upto: u64,
    /// Its weight in its outlet's value: its share of the inlet's flow in um^3/s.
    weight: f64,
}

/// An inlet's ring in the delays' arrays.
#[derive(Debug, Clone, Copy)]
struct Ring {
    /// Its slots, each the packets of one step `[K]`: step `j` in slot `j mod len`.
    len: usize,
    /// Where its slots start in the packets.
    at: usize,
    /// Where its slots start in the values, for an inlet with a route to the tissue.
    values_at: Option<usize>,
    /// The longest delay of its routes in s, a lagged route's at least `dt`.
    longest: f64,
}

/// The index of step `j` (below 0 a step before time 0) in a ring of `len` slots.
fn slot(j: i64, len: usize) -> usize {
    j.rem_euclid(len as i64) as usize
}

/// The rings of inlets of `lens` slots over `lanes` lanes, laid one after the other: the rings
/// and the packets' and the values' lengths.
fn layout(
    lens: &[usize],
    longest: &[f64],
    valued: &[bool],
    lanes: usize,
) -> (Vec<Ring>, usize, usize) {
    let (mut at, mut values_at) = (0, 0);
    let mut rings = Vec::with_capacity(lens.len());
    for (i, &len) in lens.iter().enumerate() {
        rings.push(Ring {
            len,
            at,
            values_at: valued[i].then_some(values_at),
            longest: longest[i],
        });
        at += len * lanes;
        if valued[i] {
            values_at += len * lanes;
        }
    }
    (rings, at, values_at)
}

/// The ages `[from, to)` a piece's window `[start, start + own)` holds of a route's packets, the
/// route's delay `tau` and the delay it is read at `read_tau` (`max(tau, dt)` on a lagged route):
/// every age of `tau` or more taken as `read_tau`, so that the route's last piece holds its
/// packets older than `tau` and a piece past it none. Exact on the routes' grid of delays.
pub(super) fn window_ages(start: f64, own: f64, tau: f64, read_tau: f64) -> (f64, f64) {
    let age = |a: f64| if a >= tau { read_tau } else { a };
    (age(start), age(start + own))
}

/// The storage of each piece the routes fill in um^3, the fluid its windows hold: over its
/// blocks' routes in their order, each route's flow (`share` times its inlet's flow) times the
/// ages of its window, `[a, a + own)` with every age of the route's delay `tau` or more taken
/// as the delay the route is read at (`max(tau, dt)` on a lagged route). A piece holds its own
/// transit's share of each route's flow; a lagged route's last piece also its wait,
/// `max(tau, dt) - tau`, as [`Delays::piece_amounts`] puts the route's packets older than
/// `tau` there; 0 on a piece of no route. Its value under a constant inflow `c0` reads `c0`:
/// its amount is `c0` times this storage to the cuts' rounding.
fn storages(routes: &Routes, reads: &[Read]) -> Vec<f64> {
    (0..routes.pieces.len())
        .map(|p| {
            let own = routes.pieces[p].own;
            let mut storage = 0.0;
            for block in routes.piece_blocks(p) {
                for r in routes.block_routes(block) {
                    let (tau, read) = (routes.routes[r as usize].tau, reads[r as usize]);
                    let (from, to) = window_ages(block.window.start(tau), own, tau, read.tau);
                    storage += read.weight * (to - from);
                }
            }
            storage
        })
        .collect()
}

/// The delays of a phase's trees over `K` lanes (fields), the packets of type `P`: rings per
/// inlet `[slot][K]`, a time ring of the steps' starts and lengths, the outlets' values, units
/// and taken amounts `[outlet][K]` and the trees' content per lane.
pub struct Delays<P: Packet> {
    /// The routes.
    pub(super) routes: Arc<Routes>,
    /// The lanes, K.
    pub(super) lanes: usize,
    /// The run's step in s: no step is longer.
    dt: f64,
    /// The steps a restored pass may go back: the rings keep the packets they read.
    window: usize,
    /// The routes as the delays read them.
    reads: Vec<Read>,
    /// The storage of each piece the routes fill in um^3 ([`storages`]).
    pub(super) storage: Vec<f64>,
    /// The inlets' rings.
    rings: Vec<Ring>,
    /// The inlets' packets.
    packets: Vec<P>,
    /// The values of the inlets with a route to the tissue.
    values: Vec<P::Value>,
    /// The steps' starts and lengths, step `j` in slot `j mod len`, at least as long as every
    /// ring.
    times: Vec<Slot>,
    /// The step to run next or running.
    pub(super) head: i64,
    /// The latest step run, -1 before the first: a step up to it runs again after a rewind.
    high: i64,
    /// The running step, between [`Delays::begin`] and [`Delays::finish`].
    pub(super) step: Option<Slot>,
    /// The inlets fed by a root, in their order.
    root_inlets: Vec<usize>,
    /// The inlets fed by the tissue, in their order.
    tissue_inlets: Vec<usize>,
    /// The outlets that feed the tissue, in their order.
    well_outlets: Vec<usize>,
    /// The outlets that leave by a root, in their order.
    root_outlets: Vec<usize>,
    /// The outlet of each root boundary, `u32::MAX` where none.
    boundary_outlet: Vec<u32>,
    /// The outlets' values `[outlet][K]` (those of a well).
    outlet_values: Vec<P::Value>,
    /// The outlets' units of the step `[outlet][K]`.
    units: Vec<P>,
    /// What the consumer took of each well outlet's units `[outlet][K]`.
    taken: Vec<P>,
    /// The trees' content of each lane: the packets in transit.
    content: Vec<P::Total>,
    /// Whether the consumer set the value of each inlet's slot of the running step
    /// `[inlet][K]` (those of the tissue inlets, [`Delays::set_value`]).
    value_set: Vec<bool>,
}

/// The books of a step of the delays ([`Delays::finish`]).
pub struct StepBooks<'a, P: Packet> {
    /// The delays.
    delays: &'a Delays<P>,
}

impl<P: Packet> StepBooks<'_, P> {
    /// The units leaving by the root of boundary `b` in lane `k`: its outlet's routes'
    /// deliveries summed in their order, 0 for a boundary without an outlet.
    pub fn root_outflow(&self, b: usize, k: usize) -> P {
        let d = self.delays;
        match d.boundary_outlet.get(b) {
            Some(&o) if o != u32::MAX => d.units[o as usize * d.lanes + k],
            _ => P::default(),
        }
    }

    /// The trees' continuity amount of lane `k`: per well outlet the units it handed over less
    /// what the consumer took, summed over the outlets in their order.
    pub fn continuity(&self, k: usize) -> P {
        let d = self.delays;
        (d.well_outlets.iter()).fold(P::default(), |sum, &o| {
            let at = o * d.lanes + k;
            sum + (d.units[at] - d.taken[at])
        })
    }
}

impl<P: Packet> Delays<P> {
    /// The delays of `routes` over `lanes` lanes at the step `dt` s, each inlet's ring
    /// `floor(tau_max / dt) + 2 + window` slots (`tau_max` its longest route's delay, a lagged
    /// route's `max(tau, dt)`), filled with the steps of `dt` before time 0, `prefill(inlet,
    /// lane)` the packet and the value of each; the content the part of them still in transit
    /// at time 0.
    pub fn new(
        routes: Arc<Routes>,
        lanes: usize,
        dt: f64,
        window: usize,
        prefill: impl Fn(usize, usize) -> (P, P::Value),
    ) -> Delays<P> {
        assert!(dt > 0.0, "the delays' step {dt} s is not above 0");
        let reads: Vec<Read> = (0..routes.routes.len())
            .map(|r| {
                let route = &routes.routes[r];
                let inlet = route.inlet as usize;
                let first = routes.inlets[inlet].routes.start as usize == r;
                Read {
                    inlet,
                    tau: if route.tissue_to_tissue {
                        route.tau.max(dt)
                    } else {
                        route.tau
                    },
                    before: if first {
                        0
                    } else {
                        routes.routes[r - 1].prefix
                    },
                    upto: route.prefix,
                    weight: route.share * routes.inlets[inlet].flow,
                }
            })
            .collect();
        let storage = storages(&routes, &reads);
        let n = routes.inlets.len();
        let mut longest = vec![0.0f64; n];
        let mut valued = vec![false; n];
        for (r, read) in reads.iter().enumerate() {
            longest[read.inlet] = longest[read.inlet].max(read.tau);
            valued[read.inlet] |= routes.outlets[routes.routes[r].outlet as usize].tissue;
        }
        let lens: Vec<usize> = (longest.iter())
            .map(|&tau| (tau / dt).floor() as usize + 2 + window)
            .collect();
        let (rings, packets, values) = layout(&lens, &longest, &valued, lanes);
        let time_len = lens.iter().copied().max().unwrap_or(0).max(2 + window);
        let mut times = vec![Slot::default(); time_len];
        for j in -(time_len as i64)..0 {
            times[slot(j, time_len)] = Slot {
                start: j as f64 * dt,
                h: dt,
            };
        }
        let (mut root_inlets, mut tissue_inlets) = (Vec::new(), Vec::new());
        for (i, inlet) in routes.inlets.iter().enumerate() {
            if inlet.tissue {
                tissue_inlets.push(i);
            } else {
                root_inlets.push(i);
            }
        }
        let (mut well_outlets, mut root_outlets, mut boundary_outlet) =
            (Vec::new(), Vec::new(), Vec::new());
        for (o, outlet) in routes.outlets.iter().enumerate() {
            match outlet.end {
                End::Well { .. } => well_outlets.push(o),
                End::Root { boundary } => {
                    root_outlets.push(o);
                    let b = boundary as usize;
                    if boundary_outlet.len() <= b {
                        boundary_outlet.resize(b + 1, u32::MAX);
                    }
                    boundary_outlet[b] = o as u32;
                }
            }
        }
        let outlets = routes.outlets.len() * lanes;
        let mut delays = Delays {
            routes,
            lanes,
            dt,
            window,
            reads,
            storage,
            rings,
            packets: vec![P::default(); packets],
            values: vec![P::Value::default(); values],
            times,
            head: 0,
            high: -1,
            step: None,
            root_inlets,
            tissue_inlets,
            well_outlets,
            root_outlets,
            boundary_outlet,
            outlet_values: vec![P::Value::default(); outlets],
            units: vec![P::default(); outlets],
            taken: vec![P::default(); outlets],
            content: vec![P::Total::default(); lanes],
            value_set: vec![false; n * lanes],
        };
        delays.prefill(prefill);
        delays
    }

    /// Every slot of every ring filled with `prefill`'s packets and values, the content the
    /// parts of them every route still carries at time 0.
    fn prefill(&mut self, prefill: impl Fn(usize, usize) -> (P, P::Value)) {
        let lanes = self.lanes;
        for (i, ring) in self.rings.iter().enumerate() {
            for k in 0..lanes {
                let (packet, value) = prefill(i, k);
                for s in 0..ring.len {
                    self.packets[ring.at + s * lanes + k] = packet;
                    if let Some(at) = ring.values_at {
                        self.values[at + s * lanes + k] = value;
                    }
                }
            }
        }
        let zero = self.time(-1).end();
        for read in &self.reads {
            let ring = self.rings[read.inlet];
            let from = zero - read.tau;
            for j in -(ring.len as i64)..0 {
                let time = self.time(j);
                let at = ring.at + slot(j, ring.len) * lanes;
                for k in 0..lanes {
                    let part = self.packets[at + k].route_part(read.before, read.upto);
                    let left = part.time_part(time.start, time.h, f64::NEG_INFINITY, from);
                    (part - left).add_to(&mut self.content[k]);
                }
            }
        }
    }

    /// Step `j` in the time ring.
    pub(super) fn time(&self, j: i64) -> Slot {
        self.times[slot(j, self.times.len())]
    }

    /// Begins the next step, of `h` s (`0 < h <= dt`): the root inlets' packets and values
    /// `roots[n * K + k]`, `n` an inlet's place in [`Delays::root_inlets`] (the inlets fed by a
    /// root in the order of [`crate::trees::Routes::inlets`]), into their slots, the tissue
    /// inlets' slots cleared for [`Delays::collect`], every well outlet's delivery and value;
    /// the content gains the packets and loses the delivery.
    /// Where the step would overwrite a packet a route still reads, in this step or in a pass
    /// restored up to `window` steps back, the ring grows first.
    ///
    /// The root outlets' deliveries wait for [`Delays::finish`]: a route from a tissue inlet to
    /// a root may be shorter than the step and read the step's own slot, which the consumer's
    /// collects fill after this. A well outlet's routes from a tissue inlet are lagged (at least
    /// `dt`, no step longer) and read the steps before this one only, their times clamped to
    /// that step's end.
    ///
    /// The step starts where the last one ended, in the time ring (at 0 for the first, the
    /// prefill's steps of `dt` ending there): the delays keep their own clock, the sum of the
    /// steps' lengths, so each step's deliveries begin exactly where the last one's ended. A step
    /// run again after [`Delays::rewind_for_tests`] has the length it had (checked in debug).
    ///
    /// Panics: on a step already begun, a length out of `(0, dt]`, or a count of packets other
    /// than the root inlets' times the lanes.
    pub fn begin(&mut self, h: f64, roots: &[(P, P::Value)]) {
        assert!(
            self.step.is_none(),
            "a step of the delays begins before the last finished"
        );
        assert!(
            h > 0.0 && h <= self.dt,
            "the delays' step {h} s is not in (0, {} s]",
            self.dt
        );
        assert_eq!(
            roots.len(),
            self.root_inlets.len() * self.lanes,
            "the root inlets' packets"
        );
        let s = self.head;
        let t = self.time(s - 1).end();
        if s > self.high {
            self.grow(s, t + h);
            self.high = s;
        } else {
            let first = self.time(s);
            debug_assert!(
                first.start.to_bits() == t.to_bits() && first.h.to_bits() == h.to_bits(),
                "step {s} runs again from {t} for {h} s, first from {} for {} s",
                first.start,
                first.h
            );
        }
        let len = self.times.len();
        self.times[slot(s, len)] = Slot { start: t, h };
        let lanes = self.lanes;
        for (n, &i) in self.root_inlets.iter().enumerate() {
            let ring = self.rings[i];
            let at = slot(s, ring.len) * lanes;
            for k in 0..lanes {
                let (packet, value) = roots[n * lanes + k];
                self.packets[ring.at + at + k] = packet;
                if let Some(values_at) = ring.values_at {
                    self.values[values_at + at + k] = value;
                }
                packet.add_to(&mut self.content[k]);
            }
        }
        for &i in &self.tissue_inlets {
            let ring = self.rings[i];
            let at = ring.at + slot(s, ring.len) * lanes;
            self.packets[at..at + lanes].fill(P::default());
            if let Some(values_at) = ring.values_at {
                let at = values_at + slot(s, ring.len) * lanes;
                self.values[at..at + lanes].fill(P::Value::default());
            }
            self.value_set[i * lanes..(i + 1) * lanes].fill(false);
        }
        let (from, to) = (self.time(s - 1).end(), t + h);
        for n in 0..self.well_outlets.len() {
            let o = self.well_outlets[n];
            self.deliver(o, s, from, to, true, true);
            self.taken[o * lanes..(o + 1) * lanes].fill(P::default());
        }
        self.step = Some(Slot { start: t, h });
    }

    /// The value and the units well outlet `o` hands over in lane `k` in the running step (a
    /// root outlet's after [`Delays::finish`], its value 0).
    pub fn outlet(&self, o: usize, k: usize) -> (P::Value, P) {
        let at = o * self.lanes + k;
        (self.outlet_values[at], self.units[at])
    }

    /// Books `taken` as taken by the consumer from well outlet `o` in lane `k`, added to what it
    /// took before in the step.
    pub fn take(&mut self, o: usize, k: usize, taken: P) {
        let at = o * self.lanes + k;
        self.taken[at] = self.taken[at] + taken;
    }

    /// Adds `packet` into tissue inlet `i`'s slot of the running step in lane `k`: the amounts
    /// only, any number of times. In double the slot is their sum in the order of the calls (a
    /// consumer collects in a fixed order, the same bits every run); in fixed point an integer
    /// sum, the same in any order, so per-link atomics may collect.
    pub fn collect(&mut self, i: usize, k: usize, packet: P) {
        debug_assert!(self.step.is_some(), "a packet collected outside a step");
        debug_assert!(
            self.routes.inlets[i].tissue,
            "inlet {i} is not fed by the tissue"
        );
        let ring = self.rings[i];
        let at = ring.at + slot(self.head, ring.len) * self.lanes + k;
        self.packets[at] = self.packets[at] + packet;
    }

    /// Sets the value of tissue inlet `i`'s slot of the running step in lane `k`: the
    /// concentration of the fluid its collects carry, mixed by the consumer over its flows
    /// (`sum q c / sum q`, in increment form so a constant stays to the bit). Once per slot,
    /// lane and step: a second call is an error (a debug assertion); a slot without a value
    /// carries `Default`. Only the values of inlets with a route to the tissue are kept.
    ///
    /// The fixed point takes the value from the consumer too. A consumer that collects with
    /// integer atomics computes it with [`crate::trees::value_of`] from the slot's integer sum
    /// of units over the lane's scale `2^e` units per mM um^3 times the inlet's `q h`: the same
    /// in any order of the atomics.
    pub fn set_value(&mut self, i: usize, k: usize, value: P::Value) {
        debug_assert!(self.step.is_some(), "a value set outside a step");
        debug_assert!(
            self.routes.inlets[i].tissue,
            "inlet {i} is not fed by the tissue"
        );
        let set = &mut self.value_set[i * self.lanes + k];
        debug_assert!(!*set, "inlet {i}'s value of lane {k} set twice in a step");
        *set = true;
        let ring = self.rings[i];
        if let Some(values_at) = ring.values_at {
            self.values[values_at + slot(self.head, ring.len) * self.lanes + k] = value;
        }
    }

    /// Finishes the running step: the tissue inlets' collected packets into the content, every
    /// root outlet's delivery out of it (here, after the collects: [`Delays::begin`]), and the
    /// step's books.
    ///
    /// Panics: without a step begun.
    pub fn finish(&mut self) -> StepBooks<'_, P> {
        let step = (self.step.take()).expect("the delays finish a step not begun");
        let (s, lanes) = (self.head, self.lanes);
        for &i in &self.tissue_inlets {
            let ring = self.rings[i];
            let at = ring.at + slot(s, ring.len) * lanes;
            for k in 0..lanes {
                self.packets[at + k].add_to(&mut self.content[k]);
            }
        }
        let from = self.time(s - 1).end();
        for n in 0..self.root_outlets.len() {
            self.deliver(self.root_outlets[n], s, from, step.end(), false, false);
        }
        self.head += 1;
        StepBooks { delays: self }
    }

    /// The trees' content of lane `k`: the packets in transit.
    pub fn content(&self, k: usize) -> P::Total {
        self.content[k].clone()
    }

    /// The inlets fed by a root (not [`crate::trees::Inlet::tissue`]), by their indices in
    /// [`crate::trees::Routes::inlets`], ascending: the order of the packets
    /// [`Delays::begin`] takes, `roots[n * K + k]` for the `n`-th of them in lane `k`.
    pub fn root_inlets(&self) -> &[usize] {
        &self.root_inlets
    }

    /// The inlets fed by the tissue ([`crate::trees::Inlet::tissue`]), by their indices in
    /// [`crate::trees::Routes::inlets`], ascending: those a consumer collects into
    /// ([`Delays::collect`]).
    pub fn tissue_inlets(&self) -> &[usize] {
        &self.tissue_inlets
    }

    /// The slots of inlet `i`'s ring.
    pub fn ring_len(&self, i: usize) -> usize {
        self.rings[i].len
    }

    /// Moves the head `steps` steps back, as DRIVEN's restore will (the content and the books
    /// stay): the steps up to the last one run again with the same packets and lengths.
    ///
    /// Panics: on a head moved back more than the window from the latest step run, or before
    /// time 0, or within a step.
    #[doc(hidden)]
    pub fn rewind_for_tests(&mut self, steps: usize) {
        assert!(self.step.is_none(), "a rewind within a step");
        assert!(steps as i64 <= self.head, "a rewind past time 0");
        assert!(
            self.head - steps as i64 >= self.high + 1 - self.window as i64,
            "a rewind past the window"
        );
        self.head -= steps as i64;
    }

    /// The first step in `[oldest, newest]` whose end is not before `x`, `newest` where none.
    fn step_at(&self, oldest: i64, newest: i64, x: f64) -> i64 {
        let (mut lo, mut hi) = (oldest, newest);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.time(mid).end() >= x {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    /// Outlet `o`'s units of step `s` (the outlet's time from `from`, the last step's end, to
    /// `to`), summed over its routes in their order and over each route's packets from the
    /// newest, and with `valued` its value, the routes' values `c_a + f (c_{a-1} - c_a)` at
    /// `to - tau` blended by their flows. With `before_collects` a tissue inlet's packets are
    /// read up to step `s - 1`, its times clamped to the steps' ends, `min(to - tau, end_{s-1})`
    /// and `min(from - tau, end_{s-2})`: a lagged route's `tau = dt = h` rounds about the last
    /// step's end, and the clamp, the same in every step, leaves no sliver of a packet behind.
    /// The content loses the units.
    fn deliver(
        &mut self,
        o: usize,
        s: i64,
        from: f64,
        to: f64,
        before_collects: bool,
        valued: bool,
    ) {
        let lanes = self.lanes;
        let base = o * lanes;
        self.units[base..base + lanes].fill(P::default());
        let range =
            self.routes.outlet_offsets[o] as usize..self.routes.outlet_offsets[o + 1] as usize;
        let mut weights = 0.0;
        for n in range {
            let read = self.reads[self.routes.outlet_routes[n] as usize];
            let ring = self.rings[read.inlet];
            let (mut lo, mut hi) = (from - read.tau, to - read.tau);
            let newest = if before_collects && self.routes.inlets[read.inlet].tissue {
                lo = lo.min(self.time(s - 2).end());
                hi = hi.min(from);
                s - 1
            } else {
                s
            };
            // The ring holds the steps up to the latest run, later than `s` after a rewind.
            let oldest = self.high - ring.len as i64 + 1;
            let a = self.step_at(oldest, newest, hi);
            debug_assert!(
                a > oldest,
                "outlet {o}: its ring lost the packet before {a}"
            );
            let mut j = a;
            while j >= oldest {
                let time = self.time(j);
                if time.end() <= lo {
                    break;
                }
                let at = ring.at + slot(j, ring.len) * lanes;
                for k in 0..lanes {
                    let part = self.packets[at + k].route_part(read.before, read.upto);
                    let delivered = part.time_part(time.start, time.h, lo, hi);
                    self.units[base + k] = self.units[base + k] + delivered;
                }
                j -= 1;
            }
            if valued {
                let time = self.time(a);
                let f = ((time.end() - hi) / time.h).clamp(0.0, 1.0);
                let values_at = (ring.values_at).expect("an inlet with a route to the tissue");
                let (va, vb) = (
                    values_at + slot(a, ring.len) * lanes,
                    values_at + slot(a - 1, ring.len) * lanes,
                );
                let first = weights == 0.0;
                weights += read.weight;
                let w = read.weight / weights;
                for k in 0..lanes {
                    let c = P::interpolate(self.values[va + k], self.values[vb + k], f);
                    self.outlet_values[base + k] = if first {
                        c
                    } else {
                        P::interpolate(self.outlet_values[base + k], c, w)
                    };
                }
            }
        }
        for k in 0..lanes {
            self.units[base + k].subtract_from(&mut self.content[k]);
        }
    }

    /// The time `t - tau` at route `r`'s outlet up to which the route has delivered its inlet's
    /// packets after the last step run (`t` its end, at time 0 the prefill's cut): the `to - tau`
    /// of its last delivery, clamped as [`Delays::deliver`] clamps a route from a tissue inlet to
    /// a well outlet, `min(t - tau, end_{s-1})`. The route still carries the parts of its packets
    /// after it.
    pub(super) fn delivered_to(&self, r: usize) -> f64 {
        let to = self.time(self.head - 1).end() - self.reads[r].tau;
        if self.routes.routes[r].tissue_to_tissue {
            to.min(self.time(self.head - 2).end())
        } else {
            to
        }
    }

    /// The parts of route `r`'s packets of lane `k` up to step `newest` whose inlet times lie in
    /// `(lo, hi]`: each packet's route part cut by its cumulative fractions at `lo` and `hi` (the
    /// delivery's floors, [`Packet::time_part`]), summed from the newest packet back. The ring
    /// holds every packet after `lo` where `lo` is not before the route's delivered cut
    /// ([`Delays::delivered_to`]): those a delivery still reads.
    pub(super) fn between(&self, r: usize, k: usize, newest: i64, lo: f64, hi: f64) -> P {
        let read = self.reads[r];
        let ring = self.rings[read.inlet];
        let oldest = self.high - ring.len as i64 + 1;
        let mut sum = P::default();
        if hi <= lo {
            return sum;
        }
        let mut j = self.step_at(oldest, newest, hi);
        while j >= oldest {
            let time = self.time(j);
            if time.end() <= lo {
                break;
            }
            let at = ring.at + slot(j, ring.len) * self.lanes + k;
            let part = self.packets[at].route_part(read.before, read.upto);
            sum = sum + part.time_part(time.start, time.h, lo, hi);
            j -= 1;
        }
        sum
    }

    /// The delay route `r` is read at in s: `max(tau, dt)` on a lagged route, else `tau`.
    pub(super) fn read_tau(&self, r: usize) -> f64 {
        self.reads[r].tau
    }

    /// The parts of route `r`'s packets of lane `k` up to step `newest` whose ages at `t` lie in
    /// `[from, to)`, in double, for display: each packet's route part times the length of the
    /// ages it spans in the window, `min(to, t - start) - max(from, t - end)`, over its step's
    /// length, summed from the newest packet back. The lengths are taken in ages, not as
    /// differences of times `t - age`: on the routes' grid a window inside one packet spans its
    /// own transit to the bit, and where a packet's end cuts a window the two parts' lengths sum
    /// to the window's exactly (each a difference of nearby doubles, exact). The boundary's
    /// position itself, the age `t - end`, carries the rounding of that subtraction, about 1e-16
    /// of the age: it moves the cut between the two packets, never the sum. So a sliver of a
    /// window reads its share of a packet to double rounding whatever `t` is.
    pub(super) fn in_ages(
        &self,
        r: usize,
        k: usize,
        newest: i64,
        t: f64,
        from: f64,
        to: f64,
    ) -> f64 {
        let mut sum = 0.0;
        if to <= from {
            return sum;
        }
        let read = self.reads[r];
        let ring = self.rings[read.inlet];
        let oldest = self.high - ring.len as i64 + 1;
        // The newest packet older than `from` at its start, one newer for the rounding of
        // `t - from`: the newer ones lie younger than the window.
        let mut j = (self.step_at(oldest, newest, t - from) + 1).min(newest);
        while j >= oldest {
            let time = self.time(j);
            let (young, old) = (t - time.end(), t - time.start);
            if young >= to {
                break;
            }
            let span = old.min(to) - young.max(from);
            if span > 0.0 {
                let at = ring.at + slot(j, ring.len) * self.lanes + k;
                let part = self.packets[at].route_part(read.before, read.upto);
                sum += part.to_f64() * (span / time.h);
            }
            j -= 1;
        }
        sum
    }

    /// Grows by a slot each ring whose slot for step `s` (ending at `end`) holds a packet a
    /// route still reads: in step `s`, or in a pass restored from step `s - window` on.
    fn grow(&mut self, s: i64, end: f64) {
        let first = (s - self.window as i64).max(0);
        let (from, to) = if first == s {
            (self.time(s - 1).end(), end)
        } else {
            (self.time(first - 1).end(), self.time(first).end())
        };
        let lens: Vec<usize> = (self.rings.iter())
            .map(|ring| {
                let victim = s - ring.len as i64;
                // Read by the amounts (not all left at `from`) or by the values (the packet
                // before the one holding `to - tau`).
                let read = self.time(victim).end() > from - ring.longest
                    || self.time(victim + 1).end() >= to - ring.longest;
                ring.len + usize::from(read)
            })
            .collect();
        if lens.iter().zip(&self.rings).all(|(&n, ring)| n == ring.len) {
            return;
        }
        let lanes = self.lanes;
        let longest: Vec<f64> = self.rings.iter().map(|r| r.longest).collect();
        let valued: Vec<bool> = self.rings.iter().map(|r| r.values_at.is_some()).collect();
        let (rings, packets, values) = layout(&lens, &longest, &valued, lanes);
        let mut new_packets = vec![P::default(); packets];
        let mut new_values = vec![P::Value::default(); values];
        for (old, new) in self.rings.iter().zip(&rings) {
            for j in s - old.len as i64..s {
                let (a, b) = (slot(j, old.len) * lanes, slot(j, new.len) * lanes);
                new_packets[new.at + b..new.at + b + lanes]
                    .copy_from_slice(&self.packets[old.at + a..old.at + a + lanes]);
                if let (Some(va), Some(vb)) = (old.values_at, new.values_at) {
                    new_values[vb + b..vb + b + lanes]
                        .copy_from_slice(&self.values[va + a..va + a + lanes]);
                }
            }
        }
        let len = self.times.len();
        let new_len = len.max(lens.iter().copied().max().unwrap_or(0));
        if new_len > len {
            let mut times = vec![Slot::default(); new_len];
            for j in s - len as i64..s {
                times[slot(j, new_len)] = self.time(j);
            }
            self.times = times;
        }
        self.rings = rings;
        self.packets = new_packets;
        self.values = new_values;
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::reduce::{Accumulator, Neumaier};
    use crate::trees::routes::tests::graph;
    use crate::trees::{End, Routes};

    /// SplitMix64: uniform numbers in `[0, 1)`.
    pub(in crate::trees) struct SplitMix64(pub(in crate::trees) u64);

    impl SplitMix64 {
        pub(in crate::trees) fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// The pipe of three pieces of the routes' tests, its middle piece's storage `middle` um^3:
    /// one root of 4 um^3/s, one well, `tau = 0.5 + middle / 4` s.
    pub(in crate::trees) fn pipe(middle: f64) -> Arc<Routes> {
        let g = graph(
            &[1.0, middle, 1.0],
            &[(0, 1, 4.0), (1, 2, 4.0)],
            &[(0, 4.0)],
            &[(2, 4.0, 0.0)],
        );
        Arc::new(Routes::build(&g).unwrap())
    }

    /// A root splitting into two wells, one of which splits again into two: four routes of
    /// unequal delays from one inlet.
    fn branches() -> Arc<Routes> {
        let g = graph(
            &[1.0, 0.5, 1.5, 0.7, 0.3],
            &[(0, 1, 1.0), (0, 2, 3.0), (2, 3, 2.0), (2, 4, 1.0)],
            &[(0, 4.0)],
            &[(1, 1.0, 0.0), (3, 2.0, 0.0), (4, 1.0, 0.0)],
        );
        Arc::new(Routes::build(&g).unwrap())
    }

    /// The routes' test of a terminal draining its ball: a root and a drain, routes from the
    /// tissue to the tissue of 2 s.
    pub(in crate::trees) fn draining() -> Arc<Routes> {
        let g = graph(
            &[1.0, 2.5, 1.0, 0.625, 1.875],
            &[(0, 1, 4.0), (2, 1, 1.0), (1, 3, 1.25), (1, 4, 3.75)],
            &[(0, 4.0)],
            &[(3, 1.25, 0.0), (2, 0.0, 1.0), (4, 3.75, 0.0)],
        );
        Arc::new(Routes::build(&g).unwrap())
    }

    /// A terminal draining its ball (well 0) into a piece that feeds the terminal of well 1: one
    /// route from the tissue to the tissue of 0.05 + 0.05 s, lagged below a step of 0.1 s.
    pub(in crate::trees) fn lagged() -> Arc<Routes> {
        let g = graph(
            &[0.05, 0.05],
            &[(0, 1, 1.0)],
            &[],
            &[(0, 0.0, 1.0), (1, 1.0, 0.0)],
        );
        Arc::new(Routes::build(&g).unwrap())
    }

    /// Two terminals draining their balls into a root with an outflow: routes from the tissue
    /// to a root of 1.25 s.
    fn converging() -> Arc<Routes> {
        let g = graph(
            &[1.0, 1.0, 3.0],
            &[(1, 0, 1.0), (2, 0, 3.0)],
            &[(0, -4.0)],
            &[(1, 0.0, 1.0), (2, 0.0, 3.0)],
        );
        Arc::new(Routes::build(&g).unwrap())
    }

    /// The routes' cases with every kind of inlet and outlet.
    pub(in crate::trees) fn cases() -> Vec<(&'static str, Arc<Routes>)> {
        vec![
            ("pipe", pipe(2.5)),
            ("branches", branches()),
            ("draining", draining()),
            ("converging", converging()),
        ]
    }

    /// What a step hands the delays: its length, the root inlets' packets and values
    /// `[root inlet][K]` and the packets the consumer collects into the tissue inlets with their
    /// values `[tissue inlet][K]`.
    #[derive(Clone)]
    pub(in crate::trees) struct Step<P: Packet = f64> {
        pub(in crate::trees) h: f64,
        pub(in crate::trees) roots: Vec<(P, P::Value)>,
        pub(in crate::trees) collects: Vec<(P, P::Value)>,
    }

    impl Step {
        /// The step in fixed point: each packet `floor(x 2^bits)` units, each value in single.
        pub(in crate::trees) fn fixed(&self, bits: i32) -> Step<i64> {
            let units =
                |&(x, c): &(f64, f64)| ((x * f64::from(bits).exp2()).floor() as i64, c as f32);
            Step {
                h: self.h,
                roots: self.roots.iter().map(units).collect(),
                collects: self.collects.iter().map(units).collect(),
            }
        }
    }

    impl Step<i64> {
        /// The step in double with the same packets and values.
        fn double(&self) -> Step {
            let widen = |&(x, c): &(i64, f32)| (x as f64, f64::from(c));
            Step {
                h: self.h,
                roots: self.roots.iter().map(widen).collect(),
                collects: self.collects.iter().map(widen).collect(),
            }
        }
    }

    /// What a step delivers: each outlet's value and units `[outlet][K]` (a root outlet's value
    /// 0, its units its root's outflow) and the continuity of each lane.
    pub(in crate::trees) struct Delivered<P: Packet = f64> {
        pub(in crate::trees) outlets: Vec<(P::Value, P)>,
        pub(in crate::trees) continuity: Vec<P>,
    }

    impl<P: Packet> Delivered<P> {
        /// The units delivered in lane `k`, summed over the outlets.
        fn units(&self, lanes: usize, k: usize) -> P {
            (self.outlets.iter().skip(k).step_by(lanes)).fold(P::default(), |sum, o| sum + o.1)
        }
    }

    impl Delivered {
        /// The bits of every value and units.
        fn bits(&self) -> Vec<u64> {
            (self.outlets.iter())
                .flat_map(|&(v, u)| [v.to_bits(), u.to_bits()])
                .chain(self.continuity.iter().map(|c| c.to_bits()))
                .collect()
        }
    }

    /// The root inlets and the tissue inlets of `routes`, in their order.
    pub(in crate::trees) fn inlets(routes: &Routes) -> (Vec<usize>, Vec<usize>) {
        let all = 0..routes.inlets.len();
        let roots = all.clone().filter(|&i| !routes.inlets[i].tissue).collect();
        let tissue = all.filter(|&i| routes.inlets[i].tissue).collect();
        (roots, tissue)
    }

    /// One step of a fake consumer: it takes every well outlet's whole delivery and collects
    /// the step's packets into the tissue inlets; a root outlet's units are its root's outflow.
    pub(in crate::trees) fn drive<P: Packet>(
        delays: &mut Delays<P>,
        routes: &Routes,
        lanes: usize,
        step: &Step<P>,
    ) -> Delivered<P> {
        delays.begin(step.h, &step.roots);
        let mut outlets = vec![(P::Value::default(), P::default()); routes.outlets.len() * lanes];
        for (o, outlet) in routes.outlets.iter().enumerate() {
            if outlet.tissue {
                for k in 0..lanes {
                    let (value, units) = delays.outlet(o, k);
                    delays.take(o, k, units);
                    outlets[o * lanes + k] = (value, units);
                }
            }
        }
        let (roots, tissue) = inlets(routes);
        // The orders `begin` and the collects take, as the delays expose them.
        assert_eq!(delays.root_inlets(), roots);
        assert_eq!(delays.tissue_inlets(), tissue);
        for (n, &i) in tissue.iter().enumerate() {
            for k in 0..lanes {
                let (packet, value) = step.collects[n * lanes + k];
                delays.collect(i, k, packet);
                delays.set_value(i, k, value);
            }
        }
        let books = delays.finish();
        for (o, outlet) in routes.outlets.iter().enumerate() {
            if let End::Root { boundary } = outlet.end {
                for k in 0..lanes {
                    outlets[o * lanes + k] = (
                        P::Value::default(),
                        books.root_outflow(boundary as usize, k),
                    );
                }
            }
        }
        let continuity = (0..lanes).map(|k| books.continuity(k)).collect();
        Delivered {
            outlets,
            continuity,
        }
    }

    /// Steps of the lengths `hs` from time 0: random root packets and values and random
    /// collected packets from `random` while `busy(s)`, nothing after.
    pub(in crate::trees) fn steps(
        routes: &Routes,
        lanes: usize,
        hs: &[f64],
        random: &mut SplitMix64,
        busy: impl Fn(usize) -> bool,
    ) -> Vec<Step> {
        let (roots, tissue) = inlets(routes);
        let mut out = Vec::new();
        for (s, &h) in hs.iter().enumerate() {
            let on = busy(s);
            let mut draw = |n: usize| -> Vec<f64> {
                (0..n * lanes)
                    .map(|_| if on { random.uniform() } else { 0.0 })
                    .collect()
            };
            let amounts = draw(roots.len());
            let values = draw(roots.len());
            let collected = draw(tissue.len());
            let collected_values = draw(tissue.len());
            out.push(Step {
                h,
                roots: amounts.into_iter().zip(values).collect(),
                collects: collected.into_iter().zip(collected_values).collect(),
            });
        }
        out
    }

    #[test]
    fn a_pipe_delivers_its_packets_after_its_delay() {
        let dt = 0.25;
        // (middle storage, the units of steps 0 to 7, the value of step 4).
        let cases = [
            (2.0, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 3.0),
            (2.5, [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0], 1.5),
        ];
        for (middle, units, value) in cases {
            let routes = pipe(middle);
            assert_eq!(routes.routes[0].tau, 0.5 + middle / 4.0);
            let mut delays = Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (0.0, 0.0));
            let mut got = Vec::new();
            for s in 0..8 {
                let root = if s == 0 { (1.0, 3.0) } else { (0.0, 0.0) };
                let step = Step {
                    h: dt,
                    roots: vec![root],
                    collects: vec![],
                };
                got.push(drive(&mut delays, &routes, 1, &step).outlets[0]);
            }
            let got_units: Vec<f64> = got.iter().map(|o| o.1).collect();
            assert_eq!(got_units, units, "middle {middle}");
            assert_eq!(got[4].0, value, "middle {middle}");
            assert_eq!(delays.content(0).value(), 0.0);
        }
    }

    #[test]
    fn a_tree_at_its_initial_value_stays_there_to_the_bit() {
        let (c0, dt, lanes) = (0.1f64, 0.3, 2);
        // With the lagged case an outlet fed by a lagged route alone, with the draining case one
        // fed by a root and a lagged route.
        let mut all = cases();
        all.push(("lagged", lagged()));
        for (what, routes) in all {
            let flow = |i: usize| routes.inlets[i].flow;
            let mut delays = Delays::<f64>::new(Arc::clone(&routes), lanes, dt, 0, |i, _| {
                (c0 * flow(i) * dt, c0)
            });
            let (roots, tissue) = inlets(&routes);
            let full = |&i: &usize| [(c0 * flow(i) * dt, c0); 2];
            for s in 0..100 {
                let step = Step {
                    h: dt,
                    roots: roots.iter().flat_map(full).collect(),
                    collects: tissue.iter().flat_map(full).collect(),
                };
                let delivered = drive(&mut delays, &routes, lanes, &step);
                for (o, outlet) in routes.outlets.iter().enumerate() {
                    if !outlet.tissue {
                        continue;
                    }
                    for k in 0..lanes {
                        let value = delivered.outlets[o * lanes + k].0;
                        assert_eq!(
                            value.to_bits(),
                            c0.to_bits(),
                            "{what}: outlet {o}, step {s}"
                        );
                    }
                }
            }
        }
    }

    /// 400 steps of random lengths in `[dt / 64, dt]` with random packets, then 40 empty steps
    /// of `dt`, long enough for every packet to leave.
    pub(in crate::trees) fn unequal_run(routes: &Routes, lanes: usize, dt: f64) -> Vec<Step> {
        let mut random = SplitMix64(7);
        let mut hs: Vec<f64> = (0..400)
            .map(|_| dt / 64.0 + random.uniform() * (dt - dt / 64.0))
            .collect();
        hs.extend([dt; 40]);
        steps(routes, lanes, &hs, &mut random, |s| s < 400)
    }

    #[test]
    fn unequal_steps_deliver_every_packet_exactly_once() {
        let (dt, lanes) = (0.25, 3);
        for (what, routes) in cases() {
            let run = unequal_run(&routes, lanes, dt);
            let mut delays =
                Delays::<f64>::new(Arc::clone(&routes), lanes, dt, 0, |_, _| (0.0, 0.0));
            let (mut entered, mut delivered) = (vec![0.0; lanes], vec![0.0; lanes]);
            for (s, step) in run.iter().enumerate() {
                let got = drive(&mut delays, &routes, lanes, step);
                for k in 0..lanes {
                    entered[k] += (step.roots.iter().skip(k).step_by(lanes))
                        .map(|r| r.0)
                        .sum::<f64>()
                        + (step.collects.iter().skip(k).step_by(lanes))
                            .map(|c| c.0)
                            .sum::<f64>();
                    delivered[k] += got.units(lanes, k);
                    assert_eq!(got.continuity[k], 0.0);
                    let content = delays.content(k).value();
                    let pending = entered[k] - delivered[k];
                    assert!(
                        (content - pending).abs() <= 1e-12 * entered[k],
                        "{what}: step {s}, lane {k}: content {content}, pending {pending}"
                    );
                }
            }
            for k in 0..lanes {
                assert!(entered[k] > 100.0, "{what}");
                assert!(
                    (delivered[k] - entered[k]).abs() <= 1e-12 * entered[k],
                    "{what}: lane {k}: delivered {}, entered {}",
                    delivered[k],
                    entered[k]
                );
            }
        }
    }

    #[test]
    fn fixed_delays_keep_their_content_never_negative() {
        let (dt, lanes) = (0.25, 3);
        let mut all = cases();
        all.push(("lagged", lagged()));
        for (what, routes) in all {
            // Packets of up to 2^52 units: the content's sums need the 128 bits.
            let run: Vec<Step<i64>> = (unequal_run(&routes, lanes, dt).iter())
                .map(|step| step.fixed(52))
                .collect();
            let mut delays = Delays::<i64>::new(Arc::clone(&routes), lanes, dt, 0, |_, _| (0, 0.0));
            let (mut entered, mut delivered) = (vec![0i128; lanes], vec![0i128; lanes]);
            for (s, step) in run.iter().enumerate() {
                let got = drive(&mut delays, &routes, lanes, step);
                for k in 0..lanes {
                    let packets = (step.roots.iter().skip(k).step_by(lanes))
                        .chain(step.collects.iter().skip(k).step_by(lanes));
                    entered[k] += packets.map(|p| i128::from(p.0)).sum::<i128>();
                    delivered[k] += i128::from(got.units(lanes, k));
                    assert_eq!(got.continuity[k], 0, "{what}: step {s}, lane {k}");
                    let content = delays.content(k);
                    assert_eq!(
                        content,
                        entered[k] - delivered[k],
                        "{what}: step {s}, lane {k}"
                    );
                    assert!(
                        content >= 0,
                        "{what}: step {s}, lane {k}: content {content}"
                    );
                }
            }
            for k in 0..lanes {
                assert!(entered[k] > 100 << 52, "{what}");
                assert_eq!(delivered[k], entered[k], "{what}: lane {k}");
                assert_eq!(delays.content(k), 0, "{what}: lane {k}");
            }
        }
    }

    /// Runs `run` over `lanes` lanes at the step `dt` in fixed point and in double (the same
    /// integers and values) and checks every delivery within `per_route` units times the routes
    /// of its outlet, every value within 1e-6; the largest gap per route.
    fn fixed_against_double(
        what: &str,
        routes: &Arc<Routes>,
        (lanes, dt): (usize, f64),
        run: &[Step<i64>],
        per_route: f64,
    ) -> f64 {
        let mut a = Delays::<i64>::new(Arc::clone(routes), lanes, dt, 0, |_, _| (0, 0.0));
        let mut b = Delays::<f64>::new(Arc::clone(routes), lanes, dt, 0, |_, _| (0.0, 0.0));
        let mut worst = 0.0f64;
        for (s, step) in run.iter().enumerate() {
            let x = drive(&mut a, routes, lanes, step);
            let y = drive(&mut b, routes, lanes, &step.double());
            for o in 0..routes.outlets.len() {
                let paths = f64::from(routes.outlet_offsets[o + 1] - routes.outlet_offsets[o]);
                for k in 0..lanes {
                    let ((vx, ux), (vy, uy)) = (x.outlets[o * lanes + k], y.outlets[o * lanes + k]);
                    let off = (ux as f64 - uy).abs();
                    worst = worst.max(off / paths);
                    assert!(
                        off <= per_route * paths,
                        "{what}: step {s}, outlet {o}, lane {k}: {ux} units, {uy} in double"
                    );
                    assert!(
                        (f64::from(vx) - vy).abs() <= 1e-6,
                        "{what}: step {s}, outlet {o}, lane {k}: value {vx}, {vy} in double"
                    );
                }
            }
        }
        worst
    }

    #[test]
    fn fixed_and_double_delays_deliver_alike() {
        let (dt, lanes) = (0.25, 3);
        let mut all = cases();
        all.push(("lagged", lagged()));
        for (what, routes) in all {
            // Packets of up to 2^20 units times 2^z, `z` the bits of the routes' prefixes above
            // their lowest set one: each route part is then the packet times its prefixes'
            // difference over 2^63 without a floor (the double's part to a rounding), and the
            // fixed point differs from the double by the time split alone. Per route a step
            // delivers the newest packet's part up to one cut and the oldest's from another: two
            // floors, each below `1 + x 2^-32` units and of opposite signs.
            let z = (routes.routes.iter())
                .map(|r| 63 - r.prefix.trailing_zeros().min(63))
                .max()
                .unwrap();
            assert!(z <= 8, "{what}: prefixes of {z} bits");
            let largest = f64::from(1u32 << 20) * f64::from(1u32 << z);
            let exact: Vec<Step<i64>> = (unequal_run(&routes, lanes, dt).iter())
                .map(|step| {
                    let mut step = step.fixed(20);
                    for p in step.roots.iter_mut().chain(&mut step.collects) {
                        p.0 <<= z;
                    }
                    step
                })
                .collect();
            let worst = fixed_against_double(
                what,
                &routes,
                (lanes, dt),
                &exact,
                1.0 + largest / 2f64.powi(32),
            );
            // Any packets at equal steps: a route part is below one unit off the double's, the
            // packet times its prefixes' difference over 2^63, and a step delivers at most one
            // packet's worth of parts: below two units.
            let mut hs = vec![dt; 200];
            hs.extend([dt; 40]);
            let any: Vec<Step<i64>> =
                (steps(&routes, lanes, &hs, &mut SplitMix64(17), |s| s < 200).iter())
                    .map(|step| step.fixed(20))
                    .collect();
            let any_worst = fixed_against_double(
                what,
                &routes,
                (lanes, dt),
                &any,
                2.0 + 2.0 * f64::from(1u32 << 20) / 2f64.powi(32),
            );
            eprintln!(
                "{what}: at most {worst} units per route apart with exact route parts, {any_worst} with any"
            );
        }
    }

    #[test]
    fn a_tiny_rest_step_grows_the_ring_and_keeps_the_bits() {
        let (dt, lanes) = (0.25, 2);
        for (what, routes) in cases() {
            let mut hs = vec![dt; 40];
            hs.push(1e-6);
            hs.extend([dt; 30]);
            let run = steps(&routes, lanes, &hs, &mut SplitMix64(11), |_| true);
            let mut short =
                Delays::<f64>::new(Arc::clone(&routes), lanes, dt, 0, |_, _| (0.5, 0.25));
            let before: Vec<usize> = (0..routes.inlets.len())
                .map(|i| short.ring_len(i))
                .collect();
            // The window only lengthens the rings: four times the short ones.
            let window = 3 * before.iter().max().unwrap();
            let mut long =
                Delays::<f64>::new(Arc::clone(&routes), lanes, dt, window, |_, _| (0.5, 0.25));
            for (i, &n) in before.iter().enumerate() {
                assert!(long.ring_len(i) >= 4 * n, "{what}: inlet {i}");
            }
            for (s, step) in run.iter().enumerate() {
                let a = drive(&mut short, &routes, lanes, step);
                let b = drive(&mut long, &routes, lanes, step);
                assert_eq!(a.bits(), b.bits(), "{what}: step {s}");
            }
            let grew = (0..routes.inlets.len()).any(|i| short.ring_len(i) > before[i]);
            // The delays of these cases are whole steps, whose rings keep a slot to spare.
            let whole = ["draining", "converging"].contains(&what);
            assert!(grew || whole, "{what}: no ring grew");
        }
    }

    #[test]
    fn a_lagged_route_delivers_from_the_next_step() {
        let routes = lagged();
        assert_eq!(routes.routes.len(), 1);
        assert!(routes.routes[0].tissue_to_tissue);
        // 0.05 + 0.05 s on the routes' grid of delays, within a few 2^-52 of it.
        assert!(
            (routes.routes[0].tau - 0.1).abs() <= 1e-16,
            "{}",
            routes.routes[0].tau
        );
        let dt = 0.25;
        let mut delays = Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (0.0, 0.0));
        let mut got = Vec::new();
        for s in 0..8 {
            let step = Step {
                h: dt,
                roots: vec![],
                collects: vec![if s == 3 { (1.0, 4.0) } else { (0.0, 0.0) }],
            };
            got.push(drive(&mut delays, &routes, 1, &step).outlets[0]);
        }
        let units: Vec<f64> = got.iter().map(|o| o.1).collect();
        assert_eq!(units, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        // The collected value, carried from the next step on.
        assert_eq!(got[4].0, 4.0);
        assert_eq!(got[3].0, 0.0);
    }

    #[test]
    fn a_lagged_route_at_the_step_strands_no_sliver_over_a_long_run() {
        // tau = max(0.1, dt) = dt = h: each step's times `t + h - tau` round about the last
        // step's end, `t` growing to 3e4 s.
        let (dt, steps) = (0.3, 100_000);
        let routes = lagged();
        let mut delays = Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (0.0, 0.0));
        let mut random = SplitMix64(31);
        let (mut entered, mut delivered) = (Neumaier::default(), Neumaier::default());
        for s in 0..steps + 4 {
            let packet = if s < steps { random.uniform() } else { 0.0 };
            let step = Step {
                h: dt,
                roots: vec![],
                collects: vec![(packet, 1.0)],
            };
            delivered.add(drive(&mut delays, &routes, 1, &step).outlets[0].1);
            entered.add(packet);
        }
        let (entered, delivered) = (entered.value(), delivered.value());
        let content = delays.content(0).value();
        let books = (delivered + content - entered).abs() / entered;
        eprintln!(
            "{steps} steps: entered {entered}, delivered {delivered}, content {content:e}, \
             books {books:e} relative"
        );
        // Exact in double: every packet leaves whole, in one piece or in two whose sum is
        // exact, and the compensated sums keep the books.
        assert_eq!(
            delivered + content,
            entered,
            "the books close to {books:e} relative"
        );
        assert_eq!(content, 0.0, "{content:e} stranded");
    }

    #[test]
    fn a_slot_takes_the_value_set_and_the_amounts_collected_in_any_order() {
        let routes = lagged();
        let dt = 0.25;
        // Amounts whose sums are exact in double: any order gives the same bits.
        let amounts = [0.5, 0.25, 1.0];
        let mut runs = Vec::new();
        for reverse in [false, true] {
            let mut delays = Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (0.0, 0.0));
            let mut got = Vec::new();
            for s in 0..3 {
                delays.begin(dt, &[]);
                got.push(delays.outlet(0, 0));
                if s == 0 {
                    if reverse {
                        delays.set_value(0, 0, 2.0);
                        amounts.iter().rev().for_each(|&x| delays.collect(0, 0, x));
                    } else {
                        amounts.iter().for_each(|&x| delays.collect(0, 0, x));
                        delays.set_value(0, 0, 2.0);
                    }
                }
                delays.finish();
            }
            runs.push(got);
        }
        // The slot of step 0 from step 1 on; step 1's slot without a value carries 0.
        assert_eq!(runs[0], [(0.0, 0.0), (2.0, 1.75), (0.0, 0.0)]);
        let bits = |run: &[(f64, f64)]| -> Vec<[u64; 2]> {
            run.iter().map(|o| [o.0.to_bits(), o.1.to_bits()]).collect()
        };
        assert_eq!(bits(&runs[0]), bits(&runs[1]));
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "set twice in a step")]
    fn a_second_value_for_one_slot_in_a_step_is_an_error() {
        let mut delays = Delays::<f64>::new(lagged(), 1, 0.25, 0, |_, _| (0.0, 0.0));
        delays.begin(0.25, &[]);
        delays.set_value(0, 0, 1.0);
        delays.set_value(0, 0, 2.0);
    }

    #[test]
    fn a_drivens_window_keeps_the_slots_a_restored_pass_reads() {
        let (dt, lanes, window) = (0.25, 2, 20);
        for (what, routes) in cases() {
            let mut random = SplitMix64(23);
            let hs: Vec<f64> = (0..60)
                .map(|_| dt / 64.0 + random.uniform() * (dt - dt / 64.0))
                .collect();
            let run = steps(&routes, lanes, &hs, &mut random, |_| true);
            let mut delays =
                Delays::<f64>::new(Arc::clone(&routes), lanes, dt, window, |_, _| (0.5, 0.25));
            let first: Vec<Delivered> = (run.iter())
                .map(|step| drive(&mut delays, &routes, lanes, step))
                .collect();
            delays.rewind_for_tests(window);
            for s in 60 - window..60 {
                let again = drive(&mut delays, &routes, lanes, &run[s]);
                assert_eq!(again.bits(), first[s].bits(), "{what}: step {s}");
            }
        }
    }
}
