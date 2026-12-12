//! The fixed-point split of the trees' packets
//! (docs/superpowers/specs/2026-12-12-voxel-delay-trees-design.md, "Shares in fixed point", "The
//! sub-step rule" and "Fixed point and exact balance"): a packet of `i64` units splits into its
//! routes' parts by the inlet's prefix weights ([`PREFIX_ONE`]) and each part into its steps'
//! parts by cumulative time fractions ([`FRACTION_ONE`]), each part a difference of two floors of
//! 128-bit products on the packet's magnitude with its sign: the parts sum to the packet exactly,
//! no unit made or lost, and each part is computed without the others.

use crate::trees::PREFIX_ONE;

/// A time fraction of 1 in 32-bit fixed point: the whole of a packet's step.
pub const FRACTION_ONE: u64 = 1 << 32;

/// The cumulative fraction of the step from `start` for `h` s at the time `x`:
/// `clamp((x - start) / h, 0, 1)`, exactly 0 up to `start` and exactly 1 from `start + h` on.
pub(super) fn elapsed(x: f64, start: f64, h: f64) -> f64 {
    // A NaN would compare false both ways and read as a whole packet.
    debug_assert!(!x.is_nan(), "the time {x} in a step from {start} for {h} s");
    if x <= start {
        0.0
    } else if x >= start + h {
        1.0
    } else {
        ((x - start) / h).min(1.0)
    }
}

/// The part of the packet `x` on a route whose inlet's prefix weights before it and up to it are
/// `before` and `upto` (`before <= upto <= PREFIX_ONE`):
/// `sign(x) * (floor(|x| upto / 2^63) - floor(|x| before / 2^63))`, the products in 128 bits.
/// The parts of an inlet's routes, `before` of each the last one's `upto` from 0 to
/// [`PREFIX_ONE`], sum to `x` exactly; each has `x`'s sign or is 0.
pub fn part(x: i64, before: u64, upto: u64) -> i64 {
    debug_assert!(
        before <= upto && upto <= PREFIX_ONE,
        "the prefix weights {before} to {upto}"
    );
    let m = u128::from(x.unsigned_abs());
    let d = (m * u128::from(upto)) >> 63;
    let d = d - ((m * u128::from(before)) >> 63);
    // At most |x|, so in range with x's sign (2^63 only for i64::MIN).
    with_sign(x, d)
}

/// `d` (at most `|x|`) with the sign of `x`.
fn with_sign(x: i64, d: u128) -> i64 {
    let d = d as i128;
    (if x < 0 { -d } else { d }) as i64
}

/// The cumulative fraction of the packet of the step from `start` for `h` s whose route's delay
/// is `tau` s, at the time `t` at the outlet: `floor(clamp((t - tau - start) / h, 0, 1) * 2^32)`,
/// 0 up to `t - tau = start` and exactly [`FRACTION_ONE`] once `t - tau >= start + h`. It never
/// decreases with `t`, so the parts it cuts are never of the other sign than their packet.
pub fn fraction(t: f64, tau: f64, start: f64, h: f64) -> u64 {
    // Exact: a fraction below 1 times 2^32 stays below 2^32, and its floor is an integer.
    (elapsed(t - tau, start, h) * FRACTION_ONE as f64).floor() as u64
}

/// What has left of the packet `x` by the cumulative fraction `phi` (at most [`FRACTION_ONE`]):
/// `sign(x) * floor(|x| phi / 2^32)`, the product in 128 bits; all of `x` at [`FRACTION_ONE`].
pub fn left_by(x: i64, phi: u64) -> i64 {
    debug_assert!(phi <= FRACTION_ONE, "the fraction {phi}");
    with_sign(x, (u128::from(x.unsigned_abs()) * u128::from(phi)) >> 32)
}

/// The mixing-cup value of an inlet's slot from its integer packet sum `sum` at `scale` units
/// per mM um^3 (the lane's `2^e`, as [`crate::trees::Delays::piece_values`] takes it) over the
/// fluid of the step that carried it, `q_h_um3 = q h` um^3 (above 0): `sum / (scale q h)` in
/// mM. The device's consumer sums the links' units into the slot with integer atomics; the sum,
/// an integer, is the same in any order of the atomics, so the value is too.
///
/// The exact order, which the device's consumer repeats operation for operation (the contract
/// of the slot's value): `sum as f64` (exact up to 2^53, rounded to nearest above), the
/// product `scale * q_h_um3` in double (exact for a power of 2 `scale`), the quotient of the
/// two in double, then the quotient `as f32` (rounded to nearest). Two roundings where `sum`
/// exceeds 2^53, one where it does not.
pub fn value_of(sum: i64, q_h_um3: f64, scale: f64) -> f32 {
    debug_assert!(q_h_um3 > 0.0, "a slot of {q_h_um3} um^3");
    (sum as f64 / (scale * q_h_um3)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64: uniform 64-bit numbers.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in `[lo, hi]`.
        fn between(&mut self, lo: i64, hi: i64) -> i64 {
            let span = (hi as i128 - lo as i128 + 1) as u128;
            (lo as i128 + (self.next() as u128 % span) as i128) as i64
        }

        /// `n` ascending cut points in `[0, one]`, the last `one`.
        fn cuts(&mut self, n: usize, one: u64) -> Vec<u64> {
            let mut cuts: Vec<u64> = (0..n - 1).map(|_| self.next() % (one + 1)).collect();
            cuts.sort_unstable();
            cuts.push(one);
            cuts
        }
    }

    /// The sign of `part` is `x`'s or `part` is 0.
    fn keeps_the_sign(x: i64, part: i64) -> bool {
        part == 0 || part.signum() == x.signum()
    }

    #[test]
    fn the_route_parts_of_a_packet_sum_to_it() {
        let mut random = SplitMix64(3);
        for n in 0..10_000 {
            let x = random.between(-(1 << 62), 1 << 62);
            let routes = 1 + (random.next() % 64) as usize;
            let prefixes = random.cuts(routes, PREFIX_ONE);
            let mut before = 0;
            let mut parts = Vec::with_capacity(routes);
            for &upto in &prefixes {
                parts.push(part(x, before, upto));
                before = upto;
            }
            assert_eq!(
                parts.iter().sum::<i64>(),
                x,
                "packet {n}: {x} over {prefixes:?}"
            );
            assert!(
                parts.iter().all(|&p| keeps_the_sign(x, p)),
                "packet {n}: {parts:?}"
            );
        }
        // The extremes: a packet of i64::MIN and i64::MAX on one route and on two.
        for x in [i64::MIN, i64::MAX, -1, 1, 0] {
            assert_eq!(part(x, 0, PREFIX_ONE), x);
            let half = PREFIX_ONE / 2;
            assert_eq!(part(x, 0, half) + part(x, half, PREFIX_ONE), x, "{x}");
        }
    }

    #[test]
    fn the_split_of_a_negative_packet_sums_to_it() {
        let x = -3;
        // A third's prefix, 2^63 / 3 = ...602.67 rounded to the nearest as the routes round:
        // 3 times it is just above 2^63, so the first part is one unit.
        let third = PREFIX_ONE.div_ceil(3);
        let prefixes = [third, PREFIX_ONE];
        let parts = [part(x, 0, prefixes[0]), part(x, prefixes[0], prefixes[1])];
        assert_eq!(parts, [-1, -2]);
        assert_eq!(parts.iter().sum::<i64>(), x);
        assert!(parts.iter().all(|&p| keeps_the_sign(x, p)));
        // The floor is of the magnitude: just below a third, the first part is 0, where a floor
        // of the signed product would take -1 (and round a packet's parts away from 0).
        let below = PREFIX_ONE / 3;
        assert_eq!([part(x, 0, below), part(x, below, PREFIX_ONE)], [0, -3]);
        assert_eq!([part(3, 0, below), part(3, below, PREFIX_ONE)], [0, 3]);
        // The time parts of a negative route part keep its sign too.
        let cuts = [FRACTION_ONE / 3, FRACTION_ONE / 2, FRACTION_ONE];
        let mut left = 0;
        let mut pieces = Vec::new();
        for &phi in &cuts {
            pieces.push(left_by(parts[1], phi) - left);
            left = left_by(parts[1], phi);
        }
        assert_eq!(pieces.iter().sum::<i64>(), parts[1]);
        assert!(pieces.iter().all(|&p| keeps_the_sign(x, p)), "{pieces:?}");
    }

    #[test]
    fn the_time_parts_of_a_packet_sum_to_it() {
        let mut random = SplitMix64(5);
        for n in 0..10_000 {
            let x = random.between(-(1 << 62), 1 << 62);
            let steps = 1 + (random.next() % 64) as usize;
            let cuts = random.cuts(steps, FRACTION_ONE);
            let mut left = 0;
            let mut pieces = Vec::with_capacity(steps);
            for &phi in &cuts {
                let now = left_by(x, phi);
                pieces.push(now - left);
                left = now;
            }
            assert_eq!(
                pieces.iter().sum::<i64>(),
                x,
                "packet {n}: {x} over {cuts:?}"
            );
            assert!(
                pieces.iter().all(|&p| keeps_the_sign(x, p)),
                "packet {n}: {pieces:?}"
            );
        }
        for x in [i64::MIN, i64::MAX] {
            assert_eq!(left_by(x, FRACTION_ONE), x);
            assert_eq!(left_by(x, 0), 0);
        }
    }

    #[test]
    fn fraction_is_one_exactly_past_the_packet() {
        assert_eq!(fraction(1.25, 0.0, 1.0, 0.25), FRACTION_ONE);
        assert_eq!(fraction(1.0, 0.0, 1.0, 0.25), 0);
        assert_eq!(fraction(1.125, 0.0, 1.0, 0.25), FRACTION_ONE / 2);
        // The delay moves the time seen at the outlet; the clamp holds on both sides.
        assert_eq!(fraction(1.5, 0.25, 1.0, 0.25), FRACTION_ONE);
        assert_eq!(fraction(1.25, 0.5, 1.0, 0.25), 0);
        assert_eq!(fraction(f64::NEG_INFINITY, 0.0, 1.0, 0.25), 0);
        assert_eq!(fraction(f64::INFINITY, 0.0, 1.0, 0.25), FRACTION_ONE);
        // A step whose end rounds: exactly 1 at `start + h` as the double computes it.
        let (start, h) = (0.1, 0.2);
        assert_eq!(fraction(start + h, 0.0, start, h), FRACTION_ONE);
        assert!(fraction(start + h - 1e-12, 0.0, start, h) < FRACTION_ONE);
        // It never decreases with the time.
        let mut random = SplitMix64(9);
        let mut last = 0;
        let mut t = 0.95;
        while t < 1.3 {
            let phi = fraction(t, 0.0, 1.0, 0.25);
            assert!(
                phi >= last && phi <= FRACTION_ONE,
                "{t}: {phi} after {last}"
            );
            last = phi;
            t += (random.next() % 1000) as f64 * 1e-7;
        }
        assert_eq!(last, FRACTION_ONE);
    }

    #[test]
    fn a_constant_concentration_comes_back_from_its_packets_within_a_rounding() {
        // Links of random flows at the concentration c each book rint(h 2^e q c) units into
        // one slot; the slot's value, at the scale 2^e units per mM um^3, is c within one
        // rounding to single.
        let mut random = SplitMix64(13);
        for n in 0..1000 {
            let e = 30 + (random.next() % 10) as i32;
            let scale = (e as f64).exp2();
            let h = 0.05 + (random.next() % 1000) as f64 * 1e-3;
            let c = (random.next() >> 11) as f64 / (1u64 << 53) as f64 * 10.0;
            let links = 1 + (random.next() % 16) as usize;
            let (mut sum, mut q_h) = (0i64, 0.0);
            for _ in 0..links {
                let q = 1.0 + (random.next() % 100_000) as f64 * 1e-2;
                sum += (h * q * c * scale).round_ties_even() as i64;
                q_h += q * h;
            }
            let value = value_of(sum, q_h, scale);
            let exact = c as f32;
            let ulp = f32::from_bits(exact.to_bits() + 1) - exact;
            assert!(
                (value - exact).abs() <= ulp,
                "case {n}: {value} for {c} ({links} links, e {e})"
            );
        }
        // No units, nothing carried; the order of the atomics cannot matter, the sum being an
        // integer.
        assert_eq!(value_of(0, 2.5, 1024.0), 0.0);
        assert_eq!(value_of(-1024, 1.0, 1024.0), -1.0);
        assert_eq!(value_of(3 << 20, 2.0, 1048576.0), 1.5);
    }
}
