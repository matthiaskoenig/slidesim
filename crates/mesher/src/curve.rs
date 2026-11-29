//! Centripetal Catmull-Rom curves through points of space, the nearest point of a curve to a
//! point and the closest points of two curves.
//!
//! The curve through `P_0, ..., P_m` has a segment from `P_i` to `P_(i+1)` for each `i < m`: the
//! cubic of the centripetal Catmull-Rom spline (alpha 0.5, the knot intervals `|P_(i+1) -
//! P_i|^(1/2)`) through `P_(i-1), ..., P_(i+2)`, the end points reflected (`P_-1 = 2 P_0 - P_1`,
//! `P_(m+1) = 2 P_m - P_(m-1)`), so the curve has no cusps nor self-intersections within a
//! segment and its tangent is continuous. A segment is held in Hermite form (its ends and its
//! tangents per unit of its parameter `t` in `[0, 1]`), which gives its ends bit for bit, and as
//! the coefficients of its cubic, which give its derivatives.
//!
//! The nearest point of a segment to `x` is a zero of the derivative of `|c(t) - x|^2`, a
//! polynomial of degree 5: its zeros in `[0, 1]` are isolated between the zeros of its
//! derivatives (recursively, down to a linear polynomial) and refined by Newton's method inside
//! each bracket (a step out of the bracket bisects it), so the nearest point is the best of the
//! zeros and the two ends: global on the segment, no sampling. Segments are skipped when the box
//! of their Bezier control points (which contains them) is farther than the best point so far.

use crate::MesherError;

type P3 = [f64; 3];

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: P3) -> f64 {
    dot(a, a).sqrt()
}

/// `sum_k w_k v_k`.
fn combine<const N: usize>(terms: [(f64, P3); N]) -> P3 {
    let mut out = [0.0; 3];
    for (w, v) in terms {
        for i in 0..3 {
            out[i] += w * v[i];
        }
    }
    out
}

/// The squared distance from `x` to the box `[lo, hi]` (0 inside).
pub(crate) fn box_distance2(b: &[P3; 2], x: P3) -> f64 {
    (0..3)
        .map(|i| (b[0][i] - x[i]).max(x[i] - b[1][i]).max(0.0).powi(2))
        .sum()
}

/// The squared distance between the boxes `a` and `b` (0 if they overlap).
fn boxes_distance2(a: &[P3; 2], b: &[P3; 2]) -> f64 {
    (0..3)
        .map(|i| (a[0][i] - b[1][i]).max(b[0][i] - a[1][i]).max(0.0).powi(2))
        .sum()
}

/// The box of `points`.
pub(crate) fn bounding_box(points: impl IntoIterator<Item = P3>) -> [P3; 2] {
    let mut b = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
    for p in points {
        for i in 0..3 {
            b[0][i] = b[0][i].min(p[i]);
            b[1][i] = b[1][i].max(p[i]);
        }
    }
    b
}

/// One cubic segment of a curve.
#[derive(Clone, Debug)]
struct Segment {
    /// The start and the end.
    ends: [P3; 2],
    /// The tangents at the ends, per unit of `t`.
    tangents: [P3; 2],
    /// The coefficients of the cubic, constant first: `c(t) = sum_k coefficients[k] t^k`.
    coefficients: [P3; 4],
    /// The box of the Bezier control points, which contains the segment.
    bounds: [P3; 2],
}

impl Segment {
    /// The segment from `q[1]` to `q[2]` of the centripetal Catmull-Rom spline through `q`.
    fn new(q: [P3; 4]) -> Segment {
        let interval = |a: P3, b: P3| norm(sub(b, a)).sqrt();
        let (d0, d1, d2) = (
            interval(q[0], q[1]),
            interval(q[1], q[2]),
            interval(q[2], q[3]),
        );
        // The tangents per unit of the knot parameter (Barry and Goldman's pyramid
        // differentiated at the ends), scaled to the segment's parameter.
        let start = combine([
            (d1 / d0, sub(q[1], q[0])),
            (-d1 / (d0 + d1), sub(q[2], q[0])),
            (1.0, sub(q[2], q[1])),
        ]);
        let end = combine([
            (1.0, sub(q[2], q[1])),
            (-d1 / (d1 + d2), sub(q[3], q[1])),
            (d1 / d2, sub(q[3], q[2])),
        ]);
        let (p, r) = (q[1], q[2]);
        let chord = sub(r, p);
        let coefficients = [
            p,
            start,
            combine([(3.0, chord), (-2.0, start), (-1.0, end)]),
            combine([(-2.0, chord), (1.0, start), (1.0, end)]),
        ];
        let bounds = bounding_box([
            p,
            combine([(1.0, p), (1.0 / 3.0, start)]),
            combine([(1.0, r), (-1.0 / 3.0, end)]),
            r,
        ]);
        Segment {
            ends: [p, r],
            tangents: [start, end],
            coefficients,
            bounds,
        }
    }

    /// The point at `t`, from the Hermite basis: exactly the ends at `t` 0 and 1.
    fn at(&self, t: f64) -> P3 {
        let s = 1.0 - t;
        combine([
            ((1.0 + 2.0 * t) * s * s, self.ends[0]),
            (t * s * s, self.tangents[0]),
            (t * t * (3.0 - 2.0 * t), self.ends[1]),
            (t * t * (t - 1.0), self.tangents[1]),
        ])
    }

    /// The first and the second derivative at `t`.
    fn derivatives(&self, t: f64) -> [P3; 2] {
        let [_, b, c, d] = self.coefficients;
        [
            combine([(1.0, b), (2.0 * t, c), (3.0 * t * t, d)]),
            combine([(2.0, c), (6.0 * t, d)]),
        ]
    }

    /// The parameters of the segment where `|c(t) - x|^2` has a zero derivative, in `[0, 1]`.
    fn stationary(&self, x: P3) -> Roots {
        let [a, b, c, d] = self.coefficients;
        let a = sub(a, x);
        // (c(t) - x) . c'(t) with c(t) - x = a + b t + c t^2 + d t^3.
        let g = [
            dot(a, b),
            2.0 * dot(a, c) + dot(b, b),
            3.0 * dot(a, d) + 3.0 * dot(b, c),
            4.0 * dot(b, d) + 2.0 * dot(c, c),
            5.0 * dot(c, d),
            3.0 * dot(d, d),
        ];
        roots(&g, 5)
    }
}

/// The zeros of a polynomial in `[0, 1]`, ascending (at most 6: one per monotone piece and
/// zeros on the breakpoints).
#[derive(Clone, Copy, Debug, Default)]
struct Roots {
    values: [f64; 6],
    count: usize,
}

impl Roots {
    fn push(&mut self, t: f64) {
        let fresh = self.count == 0 || self.values[self.count - 1] < t;
        if fresh && self.count < self.values.len() {
            self.values[self.count] = t;
            self.count += 1;
        }
    }

    fn as_slice(&self) -> &[f64] {
        &self.values[..self.count]
    }
}

/// `p(t)` by Horner's rule, `p` of degree `degree`, constant first.
fn eval(p: &[f64; 6], degree: usize, t: f64) -> f64 {
    p[..=degree].iter().rev().fold(0.0, |acc, &c| acc * t + c)
}

/// The zeros in `[0, 1]` of the polynomial `p` of degree at most `degree`: those of each
/// monotone piece between the zeros of its derivative, by Newton's method in the bracket.
fn roots(p: &[f64; 6], degree: usize) -> Roots {
    let mut out = Roots::default();
    let mut n = degree;
    while n > 0 && p[n] == 0.0 {
        n -= 1;
    }
    match n {
        0 => return out,
        1 => {
            let t = -p[0] / p[1];
            if (0.0..=1.0).contains(&t) {
                out.push(t);
            }
            return out;
        }
        _ => {}
    }
    let mut dp = [0.0; 6];
    for k in 1..=n {
        dp[k - 1] = k as f64 * p[k];
    }
    let critical = roots(&dp, n - 1);
    let mut breaks = [0.0; 8];
    breaks[1..=critical.count].copy_from_slice(critical.as_slice());
    breaks[critical.count + 1] = 1.0;
    let breaks = &breaks[..critical.count + 2];
    for w in breaks.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (fa, fb) = (eval(p, n, a), eval(p, n, b));
        if fa == 0.0 {
            out.push(a);
        } else if fb != 0.0 && (fa < 0.0) != (fb < 0.0) {
            out.push(bracketed(p, &dp, n, [a, b], fa));
        }
    }
    if eval(p, n, 1.0) == 0.0 {
        out.push(1.0);
    }
    out
}

/// The zero of `p` (degree `n`, derivative `dp`) in the bracket `[a, b]` on which `p` is
/// monotone and changes its sign, `fa = p(a)`: Newton's method, a step out of the bracket bisects.
fn bracketed(p: &[f64; 6], dp: &[f64; 6], n: usize, [mut a, mut b]: [f64; 2], fa: f64) -> f64 {
    let mut t = 0.5 * (a + b);
    for _ in 0..200 {
        let f = eval(p, n, t);
        if f == 0.0 {
            return t;
        }
        if (f < 0.0) == (fa < 0.0) {
            a = t;
        } else {
            b = t;
        }
        let mut next = t - f / eval(dp, n - 1, t);
        if !(next > a && next < b) {
            next = 0.5 * (a + b);
        }
        if next == t || !(a < next && next < b) {
            break;
        }
        t = next;
    }
    t
}

/// The nearest point of a curve to a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nearest {
    /// The nearest point, [`Curve::at`] of `segment` and `t`.
    pub point: P3,
    /// Its distance in um.
    pub distance: f64,
    pub segment: usize,
    /// The parameter of the segment, in `[0, 1]`.
    pub t: f64,
}

/// A centripetal Catmull-Rom curve through points of space (see the module).
#[derive(Clone, Debug)]
pub struct Curve {
    points: Vec<P3>,
    segments: Vec<Segment>,
    bounds: [P3; 2],
}

impl Curve {
    /// The curve through `points`. Errors ([`MesherError::InvalidCurve`]) for fewer than 2
    /// points, a point which is not finite or two consecutive points which are equal.
    pub fn new(points: Vec<P3>) -> Result<Curve, MesherError> {
        let invalid = |m: String| Err(MesherError::InvalidCurve(m));
        if points.len() < 2 {
            return invalid(format!("{} points, need 2 or more", points.len()));
        }
        if let Some(p) = points.iter().find(|p| !p.iter().all(|v| v.is_finite())) {
            return invalid(format!("the point {p:?} is not finite"));
        }
        if let Some(w) = points.windows(2).find(|w| w[0] == w[1]) {
            return invalid(format!("the consecutive points {:?} are equal", w[0]));
        }
        let m = points.len() - 1;
        let reflect = |p: P3, q: P3| combine([(2.0, p), (-1.0, q)]);
        let at = |i: isize| -> P3 {
            if i < 0 {
                reflect(points[0], points[1])
            } else if i as usize > m {
                reflect(points[m], points[m - 1])
            } else {
                points[i as usize]
            }
        };
        let segments: Vec<Segment> = (0..m as isize)
            .map(|i| Segment::new([at(i - 1), at(i), at(i + 1), at(i + 2)]))
            .collect();
        let bounds = bounding_box(segments.iter().flat_map(|s| s.bounds));
        Ok(Curve {
            points,
            segments,
            bounds,
        })
    }

    /// The points the curve runs through.
    pub fn points(&self) -> &[P3] {
        &self.points
    }

    /// The number of segments, one less than the points.
    pub fn segments(&self) -> usize {
        self.segments.len()
    }

    /// A box which contains the curve (of the Bezier control points of its segments).
    pub fn bounds(&self) -> [P3; 2] {
        self.bounds
    }

    /// The point of `segment` (below [`Curve::segments`]) at its parameter `t` in `[0, 1]`:
    /// the segment's start at 0 and its end at 1, bit for bit.
    pub fn at(&self, segment: usize, t: f64) -> P3 {
        self.segments[segment].at(t)
    }

    /// The nearest point of the curve to `x` (see the module); of two equally near points, the
    /// one of the first segment and the smallest parameter.
    pub fn nearest(&self, x: P3) -> Nearest {
        let mut best = Nearest {
            point: [f64::NAN; 3],
            distance: f64::INFINITY,
            segment: 0,
            t: 0.0,
        };
        let visit = |i: usize, s: &Segment, best: &mut Nearest| {
            if box_distance2(&s.bounds, x) > best.distance * best.distance {
                return;
            }
            let stationary = s.stationary(x);
            for &t in [0.0].iter().chain(stationary.as_slice()).chain(&[1.0]) {
                let point = s.at(t);
                let distance = norm(sub(point, x));
                let better = distance < best.distance
                    || (distance == best.distance && (i, t) < (best.segment, best.t));
                if better {
                    *best = Nearest {
                        point,
                        distance,
                        segment: i,
                        t,
                    };
                }
            }
        };
        // The segment of the nearest box first, so the others are mostly skipped.
        let first = (0..self.segments.len())
            .min_by(|&i, &j| {
                let d = |k: usize| box_distance2(&self.segments[k].bounds, x);
                d(i).total_cmp(&d(j))
            })
            .unwrap_or(0);
        visit(first, &self.segments[first], &mut best);
        for (i, s) in self.segments.iter().enumerate() {
            if i != first {
                visit(i, s, &mut best);
            }
        }
        best
    }
}

/// The closest points of two curves which a descent finds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Closest {
    pub distance: f64,
    /// The points on the first and the second curve.
    pub at: [P3; 2],
}

/// The closest points of `a` and `b` among their pairs of segments whose boxes are within
/// `within` of each other (`None` if no pair is): on each such pair, a projected Newton descent
/// of `|a(u) - b(v)|^2` on `[0, 1]^2` from the closest pair of the segments' ends (control
/// points), each step accepted only if it decreases the distance. A local minimum of each pair;
/// the smallest over the pairs.
pub(crate) fn closest(a: &Curve, b: &Curve, within: f64) -> Option<Closest> {
    let mut best: Option<Closest> = None;
    for sa in &a.segments {
        for sb in &b.segments {
            if boxes_distance2(&sa.bounds, &sb.bounds) > within * within {
                continue;
            }
            let found = descend(sa, sb);
            if best.is_none_or(|b| found.distance < b.distance) {
                best = Some(found);
            }
        }
    }
    best
}

/// The projected Newton descent of [`closest`] on one pair of segments.
fn descend(a: &Segment, b: &Segment) -> Closest {
    let gap = |w: [f64; 2]| dot(sub(a.at(w[0]), b.at(w[1])), sub(a.at(w[0]), b.at(w[1])));
    let corners = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let mut w = corners[0];
    let mut f = gap(w);
    for c in &corners[1..] {
        let fc = gap(*c);
        if fc < f {
            (w, f) = (*c, fc);
        }
    }
    for _ in 0..100 {
        let d = sub(a.at(w[0]), b.at(w[1]));
        let ([da, dda], [db, ddb]) = (a.derivatives(w[0]), b.derivatives(w[1]));
        // The gradient and the Hessian of |d|^2 / 2.
        let g = [dot(d, da), -dot(d, db)];
        let h = [
            [dot(da, da) + dot(d, dda), -dot(da, db)],
            [-dot(da, db), dot(db, db) - dot(d, ddb)],
        ];
        // A variable at a bound whose gradient points out of the box stays there.
        let free: [bool; 2] =
            std::array::from_fn(|i| !((w[i] <= 0.0 && g[i] > 0.0) || (w[i] >= 1.0 && g[i] < 0.0)));
        // Newton's step on the free variables where the Hessian is positive definite, the
        // gradient step scaled by the squared speed elsewhere.
        let det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
        let fallback = |i: usize| {
            let speed2 = if i == 0 { dot(da, da) } else { dot(db, db) };
            if h[i][i] > 0.0 {
                -g[i] / h[i][i]
            } else if speed2 > 0.0 {
                -g[i] / speed2
            } else {
                0.0
            }
        };
        let step = match free {
            [true, true] if h[0][0] > 0.0 && det > 0.0 => [
                (-g[0] * h[1][1] + g[1] * h[0][1]) / det,
                (-g[1] * h[0][0] + g[0] * h[1][0]) / det,
            ],
            [true, true] => [fallback(0), fallback(1)],
            [true, false] => [fallback(0), 0.0],
            [false, true] => [0.0, fallback(1)],
            [false, false] => break,
        };
        if !step.iter().all(|s| s.is_finite()) || step == [0.0, 0.0] {
            break;
        }
        let mut alpha = 1.0;
        let mut moved = false;
        for _ in 0..60 {
            let next = [0, 1].map(|i| (w[i] + alpha * step[i]).clamp(0.0, 1.0));
            let fn_ = gap(next);
            if fn_ < f {
                let tiny = (0..2).all(|i| (next[i] - w[i]).abs() <= 1e-15);
                (w, f) = (next, fn_);
                moved = !tiny;
                break;
            }
            alpha *= 0.5;
        }
        if !moved {
            break;
        }
    }
    Closest {
        distance: f.sqrt(),
        at: [a.at(w[0]), b.at(w[1])],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Random;

    /// A curve through the heights 0 to 600 every 150 um, wandering within 80 um of `(x, 0)`.
    fn wandering(random: &mut Random, x: f64) -> Curve {
        Curve::new(
            (0..5)
                .map(|k| {
                    let (dx, dy) = (random.uniform() - 0.5, random.uniform() - 0.5);
                    [x + 160.0 * dx, 160.0 * dy, 150.0 * k as f64]
                })
                .collect(),
        )
        .unwrap()
    }

    /// The closest points of two wandering curves are no farther apart than those of a dense
    /// sampling of one curve against the exact nearest points of the other.
    #[test]
    fn closest_beats_dense_sampling() {
        let mut random = Random(17);
        for case in 0..40 {
            let a = wandering(&mut random, 0.0);
            let b = wandering(&mut random, [120.0, 200.0][case % 2]);
            let c = closest(&a, &b, f64::INFINITY).unwrap();
            assert_eq!(c.distance, norm(sub(c.at[0], c.at[1])));
            let n = 2000;
            let sampled = (0..a.segments())
                .flat_map(|s| (0..=n).map(move |k| (s, k as f64 / n as f64)))
                .map(|(s, t)| b.nearest(a.at(s, t)).distance)
                .fold(f64::INFINITY, f64::min);
            assert!(
                c.distance <= sampled + 1e-9 && sampled - c.distance <= 1e-2,
                "case {case}: descent {} sampled {sampled}",
                c.distance
            );
        }
    }

    /// The zeros of polynomials with known zeros, double ones among them.
    #[test]
    fn roots_of_known_polynomials() {
        // (t - 0.2)(t - 0.5)(t - 0.9) and (t - 0.3)^2 (t - 2).
        let p = [-0.09, 0.73, -1.6, 1.0, 0.0, 0.0];
        let r = roots(&p, 5);
        assert_eq!(r.count, 3);
        for (got, want) in r.as_slice().iter().zip([0.2, 0.5, 0.9]) {
            assert!((got - want).abs() <= 1e-14, "{got} vs {want}");
        }
        let q = [-0.18, 1.29, -2.6, 1.0, 0.0, 0.0];
        assert!(
            roots(&q, 3)
                .as_slice()
                .iter()
                .all(|t| (t - 0.3).abs() <= 1e-7)
        );
    }
}
