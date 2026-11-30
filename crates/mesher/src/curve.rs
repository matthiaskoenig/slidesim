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
//!
//! The closest points of two curves and the smallest value of a 1-Lipschitz function along a
//! curve are global too, to within [`TOLERANCE_UM`]: branch and bound on pieces of the segments
//! (de Casteljau halves of their Bezier control polygons), the most promising piece first.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::MesherError;

/// The absolute tolerance in um of [`closest`] and [`Curve::lowest`]: the smallest distance or
/// value they find is at most this above the true one.
pub(crate) const TOLERANCE_UM: f64 = 1e-3;

/// The most pieces a branch and bound splits before it stops with the bounds it has.
const MAX_SPLITS: usize = 1 << 20;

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
    /// The Bezier control points, whose convex hull contains the segment.
    control: [P3; 4],
    /// Their box.
    bounds: [P3; 2],
    /// A bound of the speed `|c'(t)|`: the largest control point of the derivative (a quadratic
    /// Bezier curve whose convex hull contains it).
    speed: f64,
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
        let control = [
            p,
            combine([(1.0, p), (1.0 / 3.0, start)]),
            combine([(1.0, r), (-1.0 / 3.0, end)]),
            r,
        ];
        let speed = (0..3)
            .map(|i| 3.0 * norm(sub(control[i + 1], control[i])))
            .fold(0.0, f64::max);
        Segment {
            ends: [p, r],
            tangents: [start, end],
            coefficients,
            control,
            bounds: bounding_box(control),
            speed,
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

    /// The lowest value of `f`, a 1-Lipschitz function of space, along the curve, as far as it
    /// decides whether it goes below `below`: branch and bound on parameter ranges of the
    /// segments, the one of the smallest bound first (the value at its middle less the segment's
    /// speed bound times half its width), halved. It stops at the first point whose value is below
    /// `below`, when no open range can go below `below - TOLERANCE_UM`, or when the best value is
    /// within [`TOLERANCE_UM`] of the smallest bound.
    pub(crate) fn lowest(&self, f: impl Fn(P3) -> f64, below: f64) -> Lowest {
        let mut best = Lowest {
            value: f64::INFINITY,
            at: self.points[0],
            lower: f64::INFINITY,
        };
        let mut dropped = f64::INFINITY;
        let mut heap = BinaryHeap::new();
        let mut order = 0;
        let visit = |segment: usize, range: [f64; 2], best: &mut Lowest| {
            let s = &self.segments[segment];
            let at = s.at(0.5 * (range[0] + range[1]));
            let value = f(at);
            if value < best.value {
                (best.value, best.at) = (value, at);
            }
            (
                value - 0.5 * s.speed * (range[1] - range[0]),
                (segment, range),
            )
        };
        for i in 0..self.segments.len() {
            let (lower, item) = visit(i, [0.0, 1.0], &mut best);
            heap.push(Open { lower, order, item });
            order += 1;
        }
        let mut splits = 0;
        while let Some(open) = heap.pop() {
            let done = best.value < below
                || open.lower >= below - TOLERANCE_UM
                || best.value - open.lower <= TOLERANCE_UM
                || splits >= MAX_SPLITS;
            if done {
                dropped = dropped.min(open.lower);
                break;
            }
            splits += 1;
            let (segment, [lo, hi]) = open.item;
            let mid = 0.5 * (lo + hi);
            for range in [[lo, mid], [mid, hi]] {
                let (lower, item) = visit(segment, range, &mut best);
                if lower >= below - TOLERANCE_UM || best.value - lower <= TOLERANCE_UM {
                    dropped = dropped.min(lower);
                } else {
                    heap.push(Open { lower, order, item });
                    order += 1;
                }
            }
        }
        let open = heap.peek().map_or(f64::INFINITY, |o| o.lower);
        best.lower = dropped.min(open).min(best.value);
        best
    }
}

impl Curve {
    /// The smallest radius of curvature `|c'|^3 / |c' x c''|` along the curve, as far as it
    /// decides whether it goes below `below`: branch and bound on the Bezier pieces of the
    /// segments, the one of the smallest bound first ([`bend_bound`]), halved. It stops at the
    /// first point whose radius is below `below`, when no open piece can go below `below -
    /// TOLERANCE_UM`, or when the best radius is within [`TOLERANCE_UM`] of the smallest bound.
    /// A straight curve has an infinite radius everywhere.
    pub(crate) fn tightest(&self, below: f64) -> Lowest {
        let mut best = Lowest {
            value: f64::INFINITY,
            at: self.points[0],
            lower: f64::INFINITY,
        };
        let mut dropped = f64::INFINITY;
        let mut heap = BinaryHeap::new();
        let mut order = 0;
        let visit = |piece: Piece, best: &mut Lowest| {
            let s = &self.segments[piece.segment];
            let t = piece.middle();
            let [d1, d2] = s.derivatives(t);
            let radius = norm(d1).powi(3) / norm(cross(d1, d2));
            if radius < best.value {
                (best.value, best.at) = (radius, s.at(t));
            }
            (bend_bound(&piece), piece)
        };
        let mut open = |piece: Piece, best: &mut Lowest, heap: &mut BinaryHeap<_>| {
            let (lower, piece) = visit(piece, best);
            if lower >= below - TOLERANCE_UM || best.value - lower <= TOLERANCE_UM {
                dropped = dropped.min(lower);
            } else {
                heap.push(Open {
                    lower,
                    order,
                    item: piece,
                });
                order += 1;
            }
        };
        for (i, s) in self.segments.iter().enumerate() {
            open(Piece::whole(i, s), &mut best, &mut heap);
        }
        let mut splits = 0;
        while let Some(next) = heap.pop() {
            let done = best.value < below
                || next.lower >= below - TOLERANCE_UM
                || best.value - next.lower <= TOLERANCE_UM
                || splits >= MAX_SPLITS;
            if done {
                heap.push(next);
                break;
            }
            splits += 1;
            for half in next.item.split() {
                open(half, &mut best, &mut heap);
            }
        }
        let rest = heap.peek().map_or(f64::INFINITY, |o| o.lower);
        best.lower = dropped.min(rest).min(best.value);
        best
    }
}

fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The distance from the origin to the triangle `t` (Ericson's closest point on a triangle; an
/// edge or a vertex of a degenerate one).
fn origin_to_triangle([a, b, c]: [P3; 3]) -> f64 {
    let p = [0.0; 3];
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return norm(a);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return norm(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return norm(combine([(1.0, a), (v, ab)]));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return norm(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return norm(combine([(1.0, a), (w, ac)]));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return norm(combine([(1.0, b), (w, sub(c, b))]));
    }
    let denominator = va + vb + vc;
    if denominator.is_nan() || denominator <= 0.0 {
        // A degenerate triangle: the nearest of its edges.
        return [[a, b], [b, c], [c, a]]
            .map(|[u, v]| {
                let e = sub(v, u);
                let ee = dot(e, e);
                let s = if ee > 0.0 {
                    (-dot(u, e) / ee).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                norm(combine([(1.0, u), (s, e)]))
            })
            .into_iter()
            .fold(f64::INFINITY, f64::min);
    }
    let (v, w) = (vb / denominator, vc / denominator);
    norm(combine([(1.0, a), (v, ab), (w, ac)]))
}

/// A lower bound of the radius of curvature `|c'|^3 / |c' x c''|` on a piece, in the piece's own
/// parameter `u` (the radius does not depend on the parameter): `|c'|` is at least the distance of
/// the origin from the triangle of the control points of the derivative (a quadratic Bezier
/// curve), and `c' x c''` of a cubic `p + a u + b u^2 + c u^3` is the quadratic `2 a x b + 6 u a x
/// c + 6 u^2 b x c`, at most its largest Bezier control point. Both tend to the values at a point
/// as the piece shrinks, so the bound does too.
fn bend_bound(piece: &Piece) -> f64 {
    let [p0, p1, p2, p3] = piece.control;
    let derivative = [sub(p1, p0), sub(p2, p1), sub(p3, p2)].map(|d| d.map(|v| 3.0 * v));
    let a = derivative[0];
    let b = combine([(3.0, p2), (-6.0, p1), (3.0, p0)]);
    let c = combine([(1.0, p3), (-3.0, p2), (3.0, p1), (-1.0, p0)]);
    let (ab, ac, bc) = (cross(a, b), cross(a, c), cross(b, c));
    let q0 = ab.map(|v| 2.0 * v);
    let q1 = ac.map(|v| 6.0 * v);
    let q2 = bc.map(|v| 6.0 * v);
    let control = [
        q0,
        combine([(1.0, q0), (0.5, q1)]),
        combine([(1.0, q0), (1.0, q1), (1.0, q2)]),
    ];
    let bend = control.iter().map(|&q| norm(q)).fold(0.0, f64::max);
    if bend == 0.0 {
        return f64::INFINITY;
    }
    origin_to_triangle(derivative).powi(3) / bend
}

/// The lowest value of a function along a curve which [`Curve::lowest`] finds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lowest {
    /// The value at `at`.
    pub value: f64,
    pub at: P3,
    /// A lower bound of the function along the curve.
    pub lower: f64,
}

/// A piece of a segment: its range of the segment's parameter and its Bezier control points.
#[derive(Clone, Copy, Debug)]
struct Piece {
    segment: usize,
    range: [f64; 2],
    control: [P3; 4],
}

impl Piece {
    fn whole(segment: usize, s: &Segment) -> Piece {
        Piece {
            segment,
            range: [0.0, 1.0],
            control: s.control,
        }
    }

    /// The two halves (de Casteljau at the middle of the range).
    fn split(&self) -> [Piece; 2] {
        let half = |a: P3, b: P3| combine([(0.5, a), (0.5, b)]);
        let [p0, p1, p2, p3] = self.control;
        let (q0, q1, q2) = (half(p0, p1), half(p1, p2), half(p2, p3));
        let (r0, r1) = (half(q0, q1), half(q1, q2));
        let m = half(r0, r1);
        let [lo, hi] = self.range;
        let mid = self.middle();
        [
            Piece {
                segment: self.segment,
                range: [lo, mid],
                control: [p0, q0, r0, m],
            },
            Piece {
                segment: self.segment,
                range: [mid, hi],
                control: [m, r1, q2, p3],
            },
        ]
    }

    fn middle(&self) -> f64 {
        0.5 * (self.range[0] + self.range[1])
    }

    /// The diagonal of the box of the control points.
    fn size(&self) -> f64 {
        let [lo, hi] = bounding_box(self.control);
        norm(sub(hi, lo))
    }
}

/// A lower bound of the distance between two pieces: the larger of the distance of the boxes of
/// their control points and of their gap along the line through the centroids of the control
/// points (a separating axis); both bound the distance of the convex hulls, which contain the
/// pieces.
fn lower_bound(a: &Piece, b: &Piece) -> f64 {
    let boxes = boxes_distance2(&bounding_box(a.control), &bounding_box(b.control)).sqrt();
    let centroid = |p: &Piece| combine(p.control.map(|c| (0.25, c)));
    let n = sub(centroid(a), centroid(b));
    let length = norm(n);
    if length == 0.0 || length.is_nan() {
        return boxes;
    }
    let n = n.map(|v| v / length);
    let low = a
        .control
        .iter()
        .map(|c| dot(*c, n))
        .fold(f64::INFINITY, f64::min);
    let high = b
        .control
        .iter()
        .map(|c| dot(*c, n))
        .fold(f64::NEG_INFINITY, f64::max);
    boxes.max(low - high)
}

/// An open node of a branch and bound: its lower bound, the order it was made in (which breaks
/// ties, so the search is deterministic) and its pieces. The heap gives the smallest bound first.
struct Open<T> {
    lower: f64,
    order: usize,
    item: T,
}

impl<T> PartialEq for Open<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<T> Eq for Open<T> {}

impl<T> PartialOrd for Open<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Open<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (other.lower.total_cmp(&self.lower)).then(other.order.cmp(&self.order))
    }
}

/// The closest points of two curves.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Closest {
    /// The distance of the points `at`, at most [`TOLERANCE_UM`] above the smallest distance of
    /// the curves unless the search stopped at its limit of splits (then `lower` says so).
    pub distance: f64,
    /// A lower bound of the smallest distance of the curves.
    pub lower: f64,
    /// The points on the first and the second curve.
    pub at: [P3; 2],
}

/// The closest points of `a` and `b` if their smallest distance may be `within` or less (`None`
/// if it is larger, proven): branch and bound on the pairs of pieces of their segments, the pair
/// of the smallest [`lower_bound`] first, its larger piece halved; a pair is dropped when its
/// bound exceeds `within` or comes within [`TOLERANCE_UM`] of the best distance found (of the
/// points at the middles of the pieces, and of a projected Newton descent on each pair of
/// segments from the closest pair of their ends), and the best is refined by that descent.
pub(crate) fn closest(a: &Curve, b: &Curve, within: f64) -> Option<Closest> {
    let distance = |pa: (usize, f64), pb: (usize, f64)| {
        norm(sub(a.segments[pa.0].at(pa.1), b.segments[pb.0].at(pb.1)))
    };
    // The best distance and its segments and parameters; the smallest bound of a dropped pair.
    let mut best: Option<(f64, usize, f64, usize, f64)> = None;
    let mut dropped = f64::INFINITY;
    let mut heap = BinaryHeap::new();
    let mut order = 0;
    for (i, sa) in a.segments.iter().enumerate() {
        for (j, sb) in b.segments.iter().enumerate() {
            let (pa, pb) = (Piece::whole(i, sa), Piece::whole(j, sb));
            let lower = lower_bound(&pa, &pb);
            if lower > within {
                dropped = dropped.min(lower);
                continue;
            }
            let start = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
                .into_iter()
                .min_by(|x, y| {
                    distance((i, x[0]), (j, x[1])).total_cmp(&distance((i, y[0]), (j, y[1])))
                })
                .unwrap_or([0.0, 0.0]);
            let ([u, v], d) = descend(sa, sb, start);
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, i, u, j, v));
            }
            heap.push(Open {
                lower,
                order,
                item: (pa, pb),
            });
            order += 1;
        }
    }
    let mut splits = 0;
    while let Some(open) = heap.pop() {
        let best_distance = best.map_or(f64::INFINITY, |b| b.0);
        if open.lower > within || best_distance - open.lower <= TOLERANCE_UM || splits >= MAX_SPLITS
        {
            dropped = dropped.min(open.lower);
            break;
        }
        splits += 1;
        let (pa, pb) = open.item;
        let d = distance((pa.segment, pa.middle()), (pb.segment, pb.middle()));
        if d < best_distance {
            best = Some((d, pa.segment, pa.middle(), pb.segment, pb.middle()));
        }
        let best_distance = best.map_or(f64::INFINITY, |b| b.0);
        let children = if pa.size() >= pb.size() {
            pa.split().map(|h| (h, pb))
        } else {
            pb.split().map(|h| (pa, h))
        };
        for (ca, cb) in children {
            let lower = lower_bound(&ca, &cb);
            if lower > within || best_distance - lower <= TOLERANCE_UM {
                dropped = dropped.min(lower);
            } else {
                heap.push(Open {
                    lower,
                    order,
                    item: (ca, cb),
                });
                order += 1;
            }
        }
    }
    let (_, i, u, j, v) = best?;
    let ([u, v], d) = descend(&a.segments[i], &b.segments[j], [u, v]);
    let lower = dropped.min(d);
    if lower > within {
        return None;
    }
    Some(Closest {
        distance: d,
        lower,
        at: [a.segments[i].at(u), b.segments[j].at(v)],
    })
}

/// A projected Newton descent of `|a(u) - b(v)|^2` on `[0, 1]^2` from `start`, each step
/// accepted only if it decreases the distance: the parameters and the distance it ends at.
fn descend(a: &Segment, b: &Segment, start: [f64; 2]) -> ([f64; 2], f64) {
    let gap = |w: [f64; 2]| dot(sub(a.at(w[0]), b.at(w[1])), sub(a.at(w[0]), b.at(w[1])));
    let mut w = start;
    let mut f = gap(w);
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
    (w, f.sqrt())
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
                "case {case}: closest {} sampled {sampled}",
                c.distance
            );
        }
    }

    /// An axis through the heights 0 to 600 every `spacing` um, each control point displaced by
    /// a uniform point of the disc of radius 75 um around `(x, 0)` (R 300 at jitter 0.25).
    fn jittered(random: &mut Random, x: f64, spacing: f64) -> Curve {
        let m = (600.0 / spacing) as usize;
        Curve::new(
            (0..=m)
                .map(|k| {
                    let rho = 75.0 * random.uniform().sqrt();
                    let angle = std::f64::consts::TAU * random.uniform();
                    [
                        x + rho * angle.cos(),
                        rho * angle.sin(),
                        600.0 * k as f64 / m as f64,
                    ]
                })
                .collect(),
        )
        .unwrap()
    }

    /// The best of 64 samples per segment of `a`, each with its exact nearest point on `b`, then
    /// the local descent from it: an upper bound of the smallest distance, close to it.
    fn sampled_and_refined(a: &Curve, b: &Curve) -> f64 {
        let n = 64;
        let (mut best, mut start) = (f64::INFINITY, (0, 0.0, 0, 0.0));
        for s in 0..a.segments() {
            for k in 0..=n {
                let t = k as f64 / n as f64;
                let near = b.nearest(a.at(s, t));
                if near.distance < best {
                    (best, start) = (near.distance, (s, t, near.segment, near.t));
                }
            }
        }
        let (s, t, sb, tb) = start;
        descend(&a.segments[s], &b.segments[sb], [t, tb])
            .1
            .min(best)
    }

    /// 3000 seeded pairs of jittered axes (the geometry where the descent from the closest ends
    /// alone missed minima by up to 10 um): the branch and bound is never above the sampled and
    /// refined distance by more than the tolerance, and its lower bound never above it.
    #[test]
    fn closest_is_the_global_minimum() {
        let mut random = Random(23);
        let mut worst: f64 = 0.0;
        for (spacing, separation) in [
            (300.0, 150.0),
            (300.0, 300.0),
            (150.0, 150.0),
            (150.0, 300.0),
            (75.0, 150.0),
            (75.0, 300.0),
        ] {
            for case in 0..500 {
                let a = jittered(&mut random, 0.0, spacing);
                let b = jittered(&mut random, separation, spacing);
                let c = closest(&a, &b, f64::INFINITY).unwrap();
                assert_eq!(c.distance, norm(sub(c.at[0], c.at[1])));
                assert!(c.lower <= c.distance && c.distance - c.lower <= TOLERANCE_UM);
                let sampled = sampled_and_refined(&a, &b);
                worst = worst.max(c.distance - sampled);
                assert!(
                    c.distance <= sampled + TOLERANCE_UM && c.lower <= sampled + 1e-9,
                    "spacing {spacing} separation {separation} case {case}: closest {} (lower \
                     {}) sampled {sampled}",
                    c.distance,
                    c.lower
                );
            }
        }
        assert!(worst <= TOLERANCE_UM, "{worst}");
    }

    /// Pruned by `within`: `None` exactly when the smallest distance is larger.
    #[test]
    fn closest_within() {
        let mut random = Random(5);
        for _ in 0..200 {
            let a = jittered(&mut random, 0.0, 300.0);
            let b = jittered(&mut random, 200.0, 300.0);
            let full = closest(&a, &b, f64::INFINITY).unwrap();
            assert!(closest(&a, &b, full.lower - 1.0).is_none());
            let near = closest(&a, &b, full.distance + 1.0).unwrap();
            assert!((near.distance - full.distance).abs() <= TOLERANCE_UM);
        }
    }

    /// The distance to a point is 1-Lipschitz and its minimum along the curve is the nearest
    /// point's: [`Curve::lowest`] finds a value below a level above that minimum, and none below
    /// a level under it, with its lower bound at most the minimum.
    #[test]
    fn lowest_decides_against_the_nearest_point() {
        let mut random = Random(9);
        for case in 0..300 {
            let curve = jittered(&mut random, 0.0, [300.0, 75.0][case % 2]);
            let q = [
                400.0 * (random.uniform() - 0.5),
                400.0 * (random.uniform() - 0.5),
                700.0 * random.uniform() - 50.0,
            ];
            let m = curve.nearest(q).distance;
            let f = |x: P3| norm(sub(x, q));
            let above = curve.lowest(f, m + 0.01);
            assert!(
                above.value < m + 0.01 && above.lower <= m + 1e-9,
                "case {case}"
            );
            assert_eq!(above.value, f(above.at));
            let under = curve.lowest(f, m - 0.01);
            assert!(under.value >= m - 0.01, "case {case}");
            assert!(
                under.lower >= m - 0.01 - TOLERANCE_UM && under.lower <= m + 1e-9,
                "case {case}: {} vs {m}",
                under.lower
            );
        }
    }

    /// The radius of curvature, sampled densely (an upper bound of the smallest one).
    fn sampled_radius(curve: &Curve) -> f64 {
        let mut smallest = f64::INFINITY;
        for s in &curve.segments {
            for i in 0..=2000 {
                let [d1, d2] = s.derivatives(i as f64 / 2000.0);
                smallest = smallest.min(norm(d1).powi(3) / norm(cross(d1, d2)));
            }
        }
        smallest
    }

    #[test]
    fn tightest_is_the_smallest_radius_of_curvature() {
        // Three quarters of a circle of radius 50 through 13 points: the spline's smallest radius
        // is 24 um, in the end segments (the reflected end points pull them straight, so they
        // bend more near the next point), and the search finds it.
        let circle: Vec<P3> = (0..13)
            .map(|k| {
                let a = std::f64::consts::TAU * k as f64 / 16.0;
                [50.0 * a.cos(), 50.0 * a.sin(), 0.0]
            })
            .collect();
        let curve = Curve::new(circle).unwrap();
        let m = sampled_radius(&curve);
        assert!((20.0..=50.0).contains(&m), "{m}");
        let wide = curve.tightest(0.999 * m);
        assert!(
            wide.value >= 0.999 * m && wide.lower >= 0.999 * m - TOLERANCE_UM,
            "{wide:?}"
        );
        assert!(curve.tightest(m + 0.01).value < m + 0.01);
        // A straight line never bends.
        let line = Curve::new(vec![[0.0; 3], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]).unwrap();
        let straight = line.tightest(1e9);
        assert_eq!(
            (straight.value, straight.lower),
            (f64::INFINITY, f64::INFINITY)
        );
        // Jittered axes: decided against dense sampling on both sides of their smallest radius.
        let mut random = Random(13);
        for case in 0..300 {
            let curve = jittered(&mut random, 0.0, [300.0, 75.0, 30.0][case % 3]);
            let m = sampled_radius(&curve);
            // Relative margins: at radii of thousands of um the cross product of nearly parallel
            // derivatives carries rounding errors of 1e-5 relative.
            let above = curve.tightest(1.001 * m);
            assert!(above.value < 1.001 * m, "case {case}: {above:?} vs {m}");
            assert!(above.lower <= above.value, "case {case}");
            let target = 0.999 * m;
            let under = curve.tightest(target);
            assert!(
                under.value >= target
                    && under.lower >= target - TOLERANCE_UM
                    && under.lower <= m + 1e-9,
                "case {case}: {under:?} vs {m}"
            );
        }
    }

    #[test]
    fn origin_to_triangle_is_the_distance() {
        let t = [[1.0, -1.0, 2.0], [1.0, 1.0, 2.0], [-3.0, 0.0, 2.0]];
        assert!((origin_to_triangle(t) - 2.0).abs() <= 1e-12);
        let t = [[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]];
        assert!((origin_to_triangle(t) - 2f64.sqrt()).abs() <= 1e-12);
        let t = [[1.0, -1.0, 3.0], [1.0, 1.0, 3.0], [1.0, 1.0, 3.0]];
        assert!((origin_to_triangle(t) - 10f64.sqrt()).abs() <= 1e-12);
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
