//! The vessel pieces' amounts and values ([`Delays::piece_amounts`], [`Delays::piece_values`]):
//! a piece holds the parts of its routes' pending packets whose age lies in its window, its value
//! their mean concentration, its content over its storage
//! (docs/superpowers/specs/2026-12-12-voxel-delay-trees-design.md, "The pieces' values: the
//! store and the observation").
//!
//! Two cuts of the packets, one for the balance and one for display:
//!
//! - **Amounts** ([`Delays::piece_amounts`]) cut a packet with the delivery's floors at the same
//!   doubles, `t - age`, the last piece at the route's delivered cut. The windows of a route's
//!   pieces tile `[0, tau)` to the bit on the routes' grid of delays
//!   ([`crate::trees::Routes::build`]), so the amounts sum to the trees' content exactly in
//!   fixed point and to rounding in double: what the books and `amount.lumen` read.
//! - **Values** ([`Delays::piece_values`]) cut a packet in double by its ages, the length of
//!   its ages in the window over its step, in both precisions: no 32-bit fraction floors a
//!   sliver of a window, so a value's error is double rounding whatever the piece's own transit.
//!   What the store and the observation read.

use crate::trees::delay::window_ages;
use crate::trees::{Delays, Packet};

impl<P: Packet> Delays<P> {
    /// The amount of each piece in lane `k` after the last step run (at time 0 before the
    /// first), in the order of [`crate::trees::Routes::pieces`]: the parts of its blocks'
    /// routes' pending packets whose age lies in `[a, a + own)`, `a` the window's start
    /// ([`crate::trees::Window::start`]: `d` by inlet, `tau_r - d` by outlet), `own` the
    /// piece's own transit. Each part is the route's part of a packet cut by the packet's
    /// cumulative fractions at `t - a - own` and `t - a` (`t` the last step's end), a floor of
    /// the cumulative fraction in fixed point and the fraction's product in double, as the
    /// delivery cuts it ([`Packet::time_part`]); an age of `tau_r` or more cuts at the route's
    /// delivered cut, so the last piece of a lagged route holds its packets' parts older than
    /// its raw delay. The pieces' amounts sum to [`Delays::content`]: exactly in fixed point, to
    /// rounding in double. A piece on no route holds 0.
    ///
    /// Each piece sums its blocks in their order, each block its routes ascending, each route
    /// its packets from the newest back: the same bits on every run. The work is the routes
    /// through each piece times the packets in its window, summed over the pieces; meant for
    /// curve and output times.
    ///
    /// The headroom of the fixed point: a piece holds about `(own + wait) / h` steps of its
    /// routes' inflow (`wait = max(tau, dt) - tau` on a lagged route's last piece, else 0), in
    /// one `i64`. The transport's scale (Task 6 on) must keep `log2(max(own + wait) / h)` bits
    /// free above a step's packets for the largest piece.
    ///
    /// Panics: within a step, or on a lane out of range.
    pub fn piece_amounts(&self, k: usize) -> Vec<P> {
        assert!(
            self.step.is_none(),
            "the pieces' amounts are taken within a step"
        );
        assert!(k < self.lanes, "lane {k} of {}", self.lanes);
        let routes = &*self.routes;
        let (newest, t) = (self.head - 1, self.time(self.head - 1).end());
        (0..routes.pieces.len())
            .map(|p| {
                let own = routes.pieces[p].own;
                let mut amount = P::default();
                for block in routes.piece_blocks(p) {
                    for r in routes.block_routes(block) {
                        let r = r as usize;
                        let tau = routes.routes[r].tau;
                        let young = block.window.start(tau);
                        let delivered = self.delivered_to(r);
                        let cut = |age: f64| if age >= tau { delivered } else { t - age };
                        let part = self.between(r, k, newest, cut(young + own), cut(young));
                        amount = amount + part;
                    }
                }
                amount
            })
            .collect()
    }

    /// The value of each piece in lane `k` after the last step run, in the order of
    /// [`crate::trees::Routes::pieces`]: its mean concentration, the parts of its routes'
    /// pending packets in its window over `scale` times the storage its routes fill, `scale`
    /// the units per mM um^3 (the fixed point's `2^e`, 1 in double); `initial`, the field's
    /// initial value, on a piece of no route (a dead end, a piece no flow reaches) and on a
    /// piece without storage. For display: not the amounts of the balance.
    ///
    /// The parts are cut in double by the packets' ages ([`Delays::piece_amounts`] cuts them by
    /// the delivery's floors), in both precisions: the route's part of each packet (exact in
    /// fixed point) times the length of its ages in the window over its step. The storage its
    /// routes fill (the effective storage, not the geometric
    /// [`crate::trees::RoutePiece::storage_um3`]) is the sum over them of each one's flow times
    /// its window, the last piece of a lagged route's longer by the route's wait
    /// (`max(tau, dt) - tau`), whose packets it holds.
    /// So a constant inflow at `c0` reads `c0` in every piece to double rounding and the
    /// packets' own rounding to units, whatever the piece's own transit: a sliver of 1e-9 of a
    /// step within 1e-9 relative, a lagged route's last piece too.
    ///
    /// Panics: within a step, or on a lane out of range.
    pub fn piece_values(&self, k: usize, scale: f64, initial: f64) -> Vec<f64> {
        assert!(
            self.step.is_none(),
            "the pieces' values are taken within a step"
        );
        assert!(k < self.lanes, "lane {k} of {}", self.lanes);
        let routes = &*self.routes;
        let (newest, t) = (self.head - 1, self.time(self.head - 1).end());
        (0..routes.pieces.len())
            .map(|p| {
                let storage = self.storage[p];
                let blocks = routes.piece_blocks(p);
                let fills = storage > 0.0;
                if blocks.is_empty() || !fills {
                    return initial;
                }
                let own = routes.pieces[p].own;
                let mut amount = 0.0;
                for block in blocks {
                    for r in routes.block_routes(block) {
                        let r = r as usize;
                        let tau = routes.routes[r].tau;
                        let start = block.window.start(tau);
                        let (from, to) = window_ages(start, own, tau, self.read_tau(r));
                        amount += self.in_ages(r, k, newest, t, from, to);
                    }
                }
                amount / (scale * storage)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::reduce::Accumulator;
    use crate::trees::delay::tests::{
        SplitMix64, Step, cases, draining, drive, inlets, lagged, pipe, unequal_run,
    };
    use crate::trees::routes::tests::{graph, random_tree};
    use crate::trees::{Delays, Routes};

    /// The delays' cases with every kind of inlet and outlet, a lagged route, and two random
    /// trees of 60 pieces, one draining and one feeding: blocks by outlet and by inlet, delays
    /// of no round values.
    fn all_cases() -> Vec<(String, Arc<Routes>)> {
        let mut all: Vec<(String, Arc<Routes>)> = (cases().into_iter())
            .map(|(what, routes)| (what.to_string(), routes))
            .collect();
        all.push(("lagged".to_string(), lagged()));
        for (seed, draining) in [(1, true), (2, false)] {
            let routes = Routes::build(&random_tree(seed, 60, draining)).unwrap();
            all.push((
                format!("random {seed}, draining {draining}"),
                Arc::new(routes),
            ));
        }
        all
    }

    #[test]
    fn the_pieces_tile_the_content_exactly() {
        let (dt, lanes) = (0.25, 3);
        for (what, routes) in all_cases() {
            // Packets of up to 2^44 units: a piece's sum stays far within i64.
            let run: Vec<Step<i64>> = (unequal_run(&routes, lanes, dt).iter())
                .map(|step| step.fixed(44))
                .collect();
            // Other units in each inlet and lane before time 0: the content at 0 tiles too.
            let mut delays = Delays::<i64>::new(Arc::clone(&routes), lanes, dt, 0, |i, k| {
                ((1 << 44) + 977 * i as i64 + 13 * k as i64, 0.0)
            });
            let tiles = |delays: &Delays<i64>, when: &str| {
                for k in 0..lanes {
                    let amounts = delays.piece_amounts(k);
                    assert_eq!(amounts.len(), routes.pieces.len(), "{what}");
                    assert!(
                        amounts.iter().all(|&x| x >= 0),
                        "{what}: {when}, lane {k}: {amounts:?}"
                    );
                    let sum: i128 = amounts.iter().map(|&x| i128::from(x)).sum();
                    assert_eq!(sum, delays.content(k), "{what}: {when}, lane {k}");
                }
            };
            tiles(&delays, "time 0");
            for (s, step) in run.iter().enumerate() {
                drive(&mut delays, &routes, lanes, step);
                tiles(&delays, &format!("step {s}"));
            }
        }
    }

    #[test]
    fn the_pieces_tile_the_content_to_rounding() {
        let (dt, lanes) = (0.25, 3);
        for (what, routes) in all_cases() {
            let run = unequal_run(&routes, lanes, dt);
            let mut delays = Delays::<f64>::new(Arc::clone(&routes), lanes, dt, 0, |i, k| {
                (0.5 + 0.01 * i as f64 + 0.001 * k as f64, 0.0)
            });
            let tiles = |delays: &Delays<f64>, when: &str| {
                for k in 0..lanes {
                    let amounts = delays.piece_amounts(k);
                    assert_eq!(amounts.len(), routes.pieces.len(), "{what}");
                    let sum: f64 = amounts.iter().sum();
                    let content = delays.content(k).value();
                    assert!(
                        (sum - content).abs() <= 1e-12 * content.max(1.0),
                        "{what}: {when}, lane {k}: pieces {sum}, content {content}"
                    );
                }
            };
            tiles(&delays, "time 0");
            for (s, step) in run.iter().enumerate() {
                drive(&mut delays, &routes, lanes, step);
                tiles(&delays, &format!("step {s}"));
            }
        }
    }

    #[test]
    fn the_pieces_keep_the_content_over_an_hour_where_the_shares_miss_one() {
        // A root splitting three ways three times over (27 terminals, shares of 1/3 per split):
        // the 27 shares in double sum to 1 less a few 1e-17, the same every step. Fed for an
        // hour of steps of 0.25 s with random packets, the route parts of each packet still sum
        // to it (their cumulative prefix weights telescope from 0 to 1), so the content keeps
        // no part that no piece shows: the pieces' amounts against the content, relative to the
        // content (a few packets, not the hour's 14 400), within 1e-13.
        let (mut storages, mut edges, mut wells) = (vec![2.7], Vec::new(), Vec::new());
        let mut level = vec![0u32];
        for depth in 1..=3 {
            let q = 27.0 / 3f64.powi(depth);
            let mut next = Vec::new();
            for &parent in &level {
                for _ in 0..3 {
                    let p = storages.len() as u32;
                    storages.push(0.1 * q);
                    edges.push((parent, p, q));
                    next.push(p);
                }
            }
            level = next;
        }
        for &p in &level {
            wells.push((p, 1.0, 0.0));
        }
        let routes =
            Arc::new(Routes::build(&graph(&storages, &edges, &[(0, 27.0)], &wells)).unwrap());
        assert_eq!(routes.routes.len(), 27);
        let shares: f64 = routes.routes.iter().map(|r| r.share).sum();
        assert_ne!(shares, 1.0, "the shares sum to 1 to the bit");
        let dt = 0.25;
        let mut delays = Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (0.0, 0.0));
        let mut random = SplitMix64(29);
        let mut worst: f64 = 0.0;
        for s in 0..14_400 {
            let c = 0.5 + 0.5 * random.uniform();
            let step = Step {
                h: dt,
                roots: vec![(c * 27.0 * dt, c)],
                collects: vec![],
            };
            drive(&mut delays, &routes, 1, &step);
            if (s + 1) % 1200 == 0 {
                let content = delays.content(0).value();
                let pieces: f64 = delays.piece_amounts(0).iter().sum();
                let off = (pieces - content).abs() / content;
                worst = worst.max(off);
                assert!(
                    off <= 1e-13,
                    "step {s}: pieces {pieces}, content {content}, off {off:e}"
                );
            }
        }
        eprintln!("the pieces are off the content by {worst:e} relative at worst");
    }

    #[test]
    fn a_pipe_piece_holds_its_share_of_a_front() {
        // The pipe of own transits 0.25, 0.5 and 0.25 s (1, 2 and 1 um^3 at 4 um^3/s), empty,
        // fed at 1 mM from time 0: at 0.5 s the front fills the first piece and half of the
        // second's window.
        let dt = 0.25;
        let routes = pipe(2.0);
        let own: Vec<f64> = routes.pieces.iter().map(|p| p.own).collect();
        assert_eq!(own, [0.25, 0.5, 0.25]);
        let mut double = Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (0.0, 0.0));
        let mut fixed = Delays::<i64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (0, 0.0));
        // At 2^20 units per mM um^3, a step's packet of 4 um^3/s for 0.25 s at 1 mM.
        let scale = 1048576.0;
        for _ in 0..2 {
            let step = Step {
                h: dt,
                roots: vec![(4.0 * dt, 1.0)],
                collects: vec![],
            };
            drive(&mut double, &routes, 1, &step);
            drive(&mut fixed, &routes, 1, &step.fixed(20));
        }
        assert_eq!(double.piece_values(0, 1.0, 0.0), [1.0, 0.5, 0.0]);
        assert_eq!(fixed.piece_values(0, scale, 0.0), [1.0, 0.5, 0.0]);
        assert_eq!(fixed.piece_amounts(0), [1 << 20, 1 << 20, 0]);
    }

    #[test]
    fn a_piece_of_no_route_keeps_the_initial_value() {
        // Piece 3 has no edge, no root and no well: on no route, it holds no packet and keeps
        // the field's initial value.
        let g = graph(
            &[1.0, 2.0, 1.0, 1.0],
            &[(0, 1, 4.0), (1, 2, 4.0)],
            &[(0, 4.0)],
            &[(2, 4.0, 0.0)],
        );
        let routes = Arc::new(Routes::build(&g).unwrap());
        let (dt, initial) = (0.25, 0.1);
        // The trees start full at the initial value: a packet of 4 um^3/s for 0.25 s at 0.1 mM.
        let mut delays = Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| {
            (4.0 * dt * initial, initial)
        });
        assert_eq!(delays.piece_values(0, 1.0, initial), [initial; 4]);
        for s in 0..6 {
            let step = Step {
                h: dt,
                roots: vec![(4.0 * dt * 3.0, 3.0)],
                collects: vec![],
            };
            drive(&mut delays, &routes, 1, &step);
            assert_eq!(delays.piece_amounts(0)[3], 0.0, "step {s}");
            let values = delays.piece_values(0, 1.0, initial);
            assert_eq!(values[3], initial, "step {s}");
            assert!(values[0] > initial, "step {s}: {values:?}");
        }
        // After the delay of 1 s the pieces on the route hold the inflow's 3 mM.
        assert_eq!(
            delays.piece_values(0, 1.0, initial),
            [3.0, 3.0, 3.0, initial]
        );
    }

    /// Steps of the lengths `hs` at the constant concentration `c0`: each inlet's packet its
    /// flow times the step at `c0`, its value `c0`.
    fn constant(routes: &Routes, hs: &[f64], c0: f64) -> Vec<Step> {
        let (roots, tissue) = inlets(routes);
        let at = |i: &usize, h: f64| (c0 * routes.inlets[*i].flow * h, c0);
        (hs.iter())
            .map(|&h| Step {
                h,
                roots: roots.iter().map(|i| at(i, h)).collect(),
                collects: tissue.iter().map(|i| at(i, h)).collect(),
            })
            .collect()
    }

    #[test]
    fn every_piece_reads_a_constant_inflow_on_lagged_routes_too() {
        // The lagged pipe (0.05 + 0.05 s, taken at dt) and the draining graph at dt = 2.5 s,
        // whose routes from the tissue to the tissue (2 s) are lagged and share their last
        // pieces with the root's routes, which are not: the trees full at c0 and fed at c0,
        // every piece reads c0, its amount over its routes' storage with a lagged route's wait.
        let c0 = 0.3;
        for (what, routes, dt) in [("lagged", lagged(), 0.25), ("draining", draining(), 2.5)] {
            let lagged = (routes.routes.iter()).filter(|r| r.tissue_to_tissue && r.tau < dt);
            assert!(lagged.count() > 0, "{what}");
            let flow = |i: usize| routes.inlets[i].flow;
            let mut delays = Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |i, _| {
                (c0 * flow(i) * dt, c0)
            });
            let hs: Vec<f64> = (0..40)
                .map(|s| dt * (0.25 + 0.75 * f64::from(s % 3 == 0)))
                .collect();
            let check = |delays: &Delays<f64>, when: &str| {
                for (p, value) in delays.piece_values(0, 1.0, c0).into_iter().enumerate() {
                    assert!(
                        (value - c0).abs() <= 1e-12 * c0,
                        "{what}: {when}, piece {p}: {value}"
                    );
                }
            };
            check(&delays, "time 0");
            for (s, step) in constant(&routes, &hs, c0).iter().enumerate() {
                drive(&mut delays, &routes, 1, step);
                check(&delays, &format!("step {s}"));
            }
        }
    }

    #[test]
    fn a_sliver_piece_reads_a_constant_inflow_in_fixed_point_and_in_double() {
        // The pipe's middle piece of 1e-9 um^3 at 4 um^3/s: an own transit of 2.5e-10 s, 1e-9
        // of the step. Full at c0 and fed at c0 over steps of random lengths, every piece reads
        // c0 within 1e-9 in both paths: the values cut the packets in double, by their ages.
        let (dt, c0, scale) = (0.25, 0.3, (40.0f64).exp2());
        let routes = pipe(1e-9);
        assert!(
            (routes.pieces[1].own / dt - 1e-9).abs() <= 1e-15,
            "{:?}",
            routes.pieces
        );
        let units = |h: f64| (c0 * 4.0 * h * scale).round() as i64;
        let mut double =
            Delays::<f64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (c0 * dt * 4.0, c0));
        let mut fixed =
            Delays::<i64>::new(Arc::clone(&routes), 1, dt, 0, |_, _| (units(dt), c0 as f32));
        let mut random = SplitMix64(17);
        for s in 0..400 {
            let h = dt / 64.0 + random.uniform() * (dt - dt / 64.0);
            let step = Step {
                h,
                roots: vec![(c0 * 4.0 * h, c0)],
                collects: vec![],
            };
            drive(&mut double, &routes, 1, &step);
            let step = Step {
                h,
                roots: vec![(units(h), c0 as f32)],
                collects: vec![],
            };
            drive(&mut fixed, &routes, 1, &step);
            let values = [
                double.piece_values(0, 1.0, c0),
                fixed.piece_values(0, scale, c0),
            ];
            for (path, values) in ["double", "fixed"].iter().zip(values) {
                for (p, value) in values.into_iter().enumerate() {
                    assert!(
                        (value - c0).abs() <= 1e-9 * c0,
                        "{path}: step {s}, piece {p}: {value}"
                    );
                }
            }
            // The amounts still tile the content to the unit.
            let sum: i128 = fixed.piece_amounts(0).iter().map(|&x| i128::from(x)).sum();
            assert_eq!(sum, fixed.content(0), "step {s}");
        }
    }
}
