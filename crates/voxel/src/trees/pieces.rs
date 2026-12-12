//! The vessel pieces' amounts and values ([`Delays::piece_amounts`], [`Delays::piece_values`]):
//! a piece holds the parts of its routes' pending packets whose age lies in its window, its value
//! their mean concentration, its content over its storage
//! (docs/superpowers/specs/2026-12-12-voxel-delay-trees-design.md, "The pieces' values: the
//! store and the observation").
//!
//! The windows of a route's pieces tile `[0, tau)` to the bit on the routes' grid of delays
//! ([`crate::trees::Routes::build`]), and each piece cuts a packet with the delivery's floors at
//! the same doubles, `t - age`, the last piece at the route's delivered cut: the pieces' amounts
//! sum to the trees' content exactly in fixed point and to rounding in double.

use crate::trees::{Delays, Packet, Window};

impl<P: Packet> Delays<P> {
    /// The amount of each piece in lane `k` after the last step run (at time 0 before the
    /// first), in the order of [`crate::trees::Routes::pieces`]: the parts of its blocks'
    /// routes' pending packets whose age lies in `[a, a + own)`, `a = d` for
    /// [`Window::FromInlet`]`(d)` and `tau_r - d` for [`Window::ToOutlet`]`(d)`, `own` the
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
                let blocks = routes.block_offsets[p] as usize..routes.block_offsets[p + 1] as usize;
                let mut amount = P::default();
                for block in &routes.blocks[blocks] {
                    for r in block.routes.clone() {
                        let r = r as usize;
                        let tau = routes.routes[r].tau;
                        let young = match block.window {
                            Window::FromInlet(d) => d,
                            Window::ToOutlet(d) => tau - d,
                        };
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
    /// [`crate::trees::Routes::pieces`]: its mean concentration, its amount
    /// ([`Delays::piece_amounts`]) over `scale` times its storage, `scale` the units per mM um^3
    /// (the fixed point's `2^e`, 1 in double); `initial`, the field's initial value, on a piece
    /// of no route (a dead end, a piece no flow reaches) and on a piece without storage.
    ///
    /// Panics: within a step, or on a lane out of range.
    pub fn piece_values(&self, k: usize, scale: f64, initial: f64) -> Vec<f64> {
        let routes = &*self.routes;
        (self.piece_amounts(k).into_iter().enumerate())
            .map(|(p, amount)| {
                let storage = routes.pieces[p].storage_um3;
                let on_a_route = routes.block_offsets[p] < routes.block_offsets[p + 1];
                if on_a_route && storage > 0.0 {
                    amount.to_f64() / (scale * storage)
                } else {
                    initial
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::reduce::Accumulator;
    use crate::trees::delay::tests::{Step, cases, drive, lagged, pipe, unequal_run};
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
        // Piece 3 hangs off piece 1 by an edge without flow, which the graph leaves out: on no
        // route, it holds no packet and keeps the field's initial value.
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
}
