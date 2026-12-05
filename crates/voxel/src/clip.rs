//! A vessel segment clipped against the voxels of a grid: the pieces of its centerline, one per
//! voxel it crosses, in order along it.

use crate::Grid;

/// The shortest piece of a segment that stays a vessel node of its own, as a share of the voxel
/// size. A shorter piece (a sliver where the centerline cuts the corner of a voxel) merges into a
/// neighbouring piece of the same segment, so slivers neither hold a node with a tiny volume nor
/// drive the time step of the transport.
pub const MIN_PIECE_OVER_VOXEL: f64 = 0.25;

/// The part of a segment's centerline inside one voxel.
///
/// The segment runs from `a` to `b`; the piece spans the points `a + t (b - a)` for `t` from `t0`
/// to `t1`, so its length is `(t1 - t0) |b - a|`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Piece {
    /// The voxel, by its linear index ([`Grid::index`]).
    pub voxel: u32,
    /// Where the piece starts along the segment, from 0 at `a` to 1 at `b`.
    pub t0: f64,
    /// Where the piece ends along the segment, from 0 at `a` to 1 at `b`.
    pub t1: f64,
}

/// The pieces of the segment from `a_um` to `b_um` inside the grid's box, one per voxel its
/// centerline crosses, in order from `a` to `b`.
///
/// The traversal is that of Amanatides and Woo: from the voxel where the segment enters the box, it
/// steps into the neighbour across whichever face the centerline reaches first. The part of the
/// segment outside the box is dropped, and so is a part along one of the box's upper faces, which
/// belong to no voxel (as for [`Grid::voxel_of`]). Consecutive pieces are contiguous (the `t1` of
/// one is the `t0` of the next), the first starts at 0 when `a` is in the box or on its faces, and
/// the last ends at 1 when `b` is. A crossing through an edge or a corner of a voxel, where the
/// centerline leaves along two or three axes at once, yields no piece of length zero. A segment of
/// length zero inside the box is one piece from 0 to 1.
///
/// # Panics
///
/// If the grid has more voxels than a `u32` indexes; [`crate::VesselGraph::rasterize`] refuses
/// such a grid first.
pub fn clip_segment(grid: &Grid, a_um: [f64; 3], b_um: [f64; 3]) -> Vec<Piece> {
    let voxel =
        |ijk: [usize; 3]| u32::try_from(grid.index(ijk)).expect("a grid of at most 2^32 voxels");
    let d: [f64; 3] = std::array::from_fn(|axis| b_um[axis] - a_um[axis]);
    if d == [0.0; 3] {
        return (grid.voxel_of(a_um).into_iter())
            .map(|ijk| Piece {
                voxel: voxel(ijk),
                t0: 0.0,
                t1: 1.0,
            })
            .collect();
    }
    let Some((t_in, t_out)) = span_in_box(grid, a_um, b_um, d) else {
        return Vec::new();
    };

    // The voxel the span starts in: that of `a` when it is inside, else that of the point where
    // the segment enters, held into the box against the rounding of the entry point.
    let mut ijk: [usize; 3] = grid.voxel_of(a_um).unwrap_or_else(|| {
        std::array::from_fn(|axis| {
            let p = a_um[axis] + t_in * d[axis];
            let i = ((p - grid.min_um[axis]) / grid.voxel_um).floor();
            i.clamp(0.0, (grid.dims[axis] - 1) as f64) as usize
        })
    });

    let mut pieces: Vec<Piece> = Vec::new();
    let mut t = t_in;
    loop {
        // Where the centerline leaves the current voxel, and across the face of which axis.
        let (mut t_next, mut across) = (f64::INFINITY, 0);
        for axis in 0..3 {
            if d[axis] == 0.0 {
                continue;
            }
            let face = if d[axis] > 0.0 {
                ijk[axis] + 1
            } else {
                ijk[axis]
            };
            let t_face = (grid.min_um[axis] + face as f64 * grid.voxel_um - a_um[axis]) / d[axis];
            if t_face < t_next {
                (t_next, across) = (t_face, axis);
            }
        }
        let t_end = t_next.min(t_out);
        if t_end > t {
            pieces.push(Piece {
                voxel: voxel(ijk),
                t0: t,
                t1: t_end,
            });
            t = t_end;
        }
        if t_next >= t_out {
            break;
        }
        if d[across] > 0.0 {
            ijk[across] += 1;
            if ijk[across] == grid.dims[across] {
                break;
            }
        } else {
            if ijk[across] == 0 {
                break;
            }
            ijk[across] -= 1;
        }
    }
    // A step out of the box a rounding error before `t_out` (an end inside the box within an ulp
    // of its upper face) leaves no gap: the last piece ends where the span does.
    if let Some(last) = pieces.last_mut() {
        last.t1 = t_out;
    }
    pieces
}

/// Whether the segment from `a_um` to `b_um` has a part in the grid's box: whether
/// [`clip_segment`] gives it a piece, without clipping it.
pub fn meets_box(grid: &Grid, a_um: [f64; 3], b_um: [f64; 3]) -> bool {
    let d: [f64; 3] = std::array::from_fn(|axis| b_um[axis] - a_um[axis]);
    if d == [0.0; 3] {
        return grid.voxel_of(a_um).is_some();
    }
    span_in_box(grid, a_um, b_um, d).is_some()
}

/// The part of the segment `a + t d`, `t` in `[0, 1]`, inside the grid's box, as `(t_in, t_out)`;
/// `None` when it has no length there. An end in the box or on its faces is the end of the span
/// exactly, so that the segments meeting at a node there agree on it to the bit.
fn span_in_box(grid: &Grid, a_um: [f64; 3], b_um: [f64; 3], d: [f64; 3]) -> Option<(f64, f64)> {
    let (lower, upper) = (grid.min_um, grid.upper_um());
    let (mut t_in, mut t_out) = (0.0f64, 1.0f64);
    for axis in 0..3 {
        let (lower, upper) = (lower[axis], upper[axis]);
        if d[axis] == 0.0 {
            // Parallel to the faces of this axis: inside between them, the upper one excluded.
            if !(lower <= a_um[axis] && a_um[axis] < upper) {
                return None;
            }
            continue;
        }
        let (t_lower, t_upper) = (
            (lower - a_um[axis]) / d[axis],
            (upper - a_um[axis]) / d[axis],
        );
        t_in = t_in.max(t_lower.min(t_upper));
        t_out = t_out.min(t_lower.max(t_upper));
    }
    if grid.in_closed_box(a_um) {
        t_in = 0.0;
    }
    if grid.in_closed_box(b_um) {
        t_out = 1.0;
    }
    (t_in < t_out).then_some((t_in, t_out))
}
