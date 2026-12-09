//! The implicit wells of the trees mode ([`voxel::Wells`]): a voxel finds the links of the balls
//! that cover it with the bits of the conductances its balls give their links, the balls of the
//! test overlap and are cut by the box and by the lumen, and each ball's conductances sum to its
//! conductance however it is cut.

use std::collections::HashMap;

use voxel::PerfusionProblem;
use voxel::testing::{self, BallTerm};
use voxel::wells::{ball_sum, segments};

mod common;

use common::balls::overlapping_wells;
use common::spread_values;
use common::transport::{on_one_thread, set_10};

/// Asserts that every voxel of `problem` finds through the balls that cover it exactly the links
/// of the wells' balls, with their bits and in the order of the wells, and that each well's
/// conductances sum to its conductance. Returns the voxels with links of several wells.
fn assert_voxels_find_the_links(problem: &PerfusionProblem, what: &str) -> usize {
    let wells = &problem.wells;
    let tissue = &problem.fractions;
    let mut by_ball: HashMap<(usize, usize), u64> = HashMap::new();
    for (w, well) in wells.wells().iter().enumerate() {
        let (voxels, g) = wells.links(w, tissue);
        assert!(!voxels.is_empty(), "{what}: well {w} has no link");
        assert!(voxels.windows(2).all(|p| p[0] < p[1]), "{what}: well {w}");
        let sum: f64 = g.iter().sum();
        assert_eq!(
            sum.to_bits(),
            well.total.to_bits(),
            "{what}: well {w}'s total"
        );
        assert!(
            (sum - well.conductance).abs() <= 1e-12 * well.conductance,
            "{what}: well {w} couples {sum} of {}",
            well.conductance
        );
        for (&v, &g) in voxels.iter().zip(&g) {
            by_ball.insert((w, v as usize), g.to_bits());
        }
    }
    let mut found = 0;
    let mut shared = 0;
    for (v, &t) in tissue.tissue_values().iter().enumerate() {
        let mut of_voxel = Vec::new();
        wells.for_each_covering(v, t, |w, g| of_voxel.push((w, g.to_bits())));
        assert!(
            of_voxel.windows(2).all(|p| p[0].0 < p[1].0),
            "{what}: voxel {v}'s wells out of order"
        );
        for &(w, g) in &of_voxel {
            assert_eq!(
                by_ball.get(&(w, v)),
                Some(&g),
                "{what}: well {w}, voxel {v}"
            );
        }
        found += of_voxel.len();
        shared += usize::from(of_voxel.len() > 1);
    }
    assert_eq!(found, by_ball.len(), "{what}: links the voxels find");
    assert_eq!(
        on_one_thread(|| wells.links_total(tissue)),
        by_ball.len() as u64,
        "{what}: the links counted"
    );
    shared
}

#[test]
fn a_voxel_finds_the_links_of_the_overlapping_and_cut_balls_with_their_bits() {
    let problem = overlapping_wells();
    let shared = assert_voxels_find_the_links(&problem, "overlapping balls");
    assert!(shared > 100, "{shared} voxels in two balls");

    // The venous ball reaches past the face y = 2000: its box ends at the box's last voxel, and
    // its conductances still sum to its conductance (asserted above).
    let grid = &problem.grid;
    let venous = &problem.wells.wells()[2];
    let terminal = &problem.graph.terminals[venous.terminal as usize];
    let top = grid.min_um[1] + grid.dims[1] as f64 * grid.voxel_um;
    assert!(terminal.at_um[1] + problem.wells.ball_um() > top);
    assert_eq!(venous.origin[1] + venous.size[1], grid.dims[1] as u32);
    // The arterial balls hold voxels the lumen cuts: some of their links' voxels are partly
    // tissue, and the lumen voxels within them have no link.
    let tissue = &problem.fractions;
    let (voxels, _) = problem.wells.links(0, tissue);
    assert!(voxels.iter().any(|&v| tissue.tissue(v as usize) < 1.0));
    let ball = &problem.wells.wells()[0];
    let in_box = |v: usize| {
        let ijk = grid.ijk(v);
        (0..3).all(|a| {
            (ball.origin[a] as usize..(ball.origin[a] + ball.size[a]) as usize).contains(&ijk[a])
        })
    };
    let lumen: Vec<u64> = (0..grid.len())
        .filter(|&v| tissue.tissue(v) == 0.0 && in_box(v))
        .map(|v| v as u64)
        .collect();
    assert!(!lumen.is_empty(), "no voxel wholly lumen in the ball's box");
    assert!(lumen.iter().all(|v| voxels.binary_search(v).is_err()));
}

#[test]
fn a_voxel_finds_the_links_of_the_balls_of_set_10_with_their_bits() {
    // Set 10's balls of 4000 um at 400 um: 10 voxels in radius, cut by the box and by one
    // another many times over.
    let (spec, perfusion, _, raw) = set_10("trees", 400.0);
    let problem = on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap();
    let shared = assert_voxels_find_the_links(&problem, "set 10 at 400 um");
    let sizes = problem.wells.sizes();
    let links = on_one_thread(|| problem.wells.links_total(&problem.fractions));
    assert_eq!(
        sizes.links, links,
        "the links counted as the balls are made"
    );
    eprintln!(
        "set 10 trees at 400 um: {} wells, {links} links, {shared} voxels in several balls, {} \
         rows, {} sample counts, {} bins of {} wells",
        sizes.wells, sizes.rows, sizes.samples, sizes.bins, sizes.binned
    );
    assert!(shared > 0, "no ball overlaps");
}

#[test]
fn a_ball_row_splits_at_multiples_of_16_of_the_grid() {
    let split = |origin_x: usize, len: usize| segments(origin_x, len).collect::<Vec<_>>();
    assert_eq!(split(13, 40), [0..3, 3..19, 19..35, 35..40]);
    // A row from a multiple of 16, one within a segment, one across a single multiple, none.
    assert_eq!(split(16, 32), [0..16, 16..32]);
    assert_eq!(split(17, 5), vec![0..5]);
    assert_eq!(split(15, 2), [0..1, 1..2]);
    assert_eq!(split(0, 1), vec![0..1]);
    assert!(split(7, 0).is_empty());
}

/// The sums of the segments of each row of a part of a box of `size` voxels whose first voxel
/// lies at `origin` of the grid, with the term `terms[x + size[0] (y + size[1] z)]` at the box's
/// voxel (x, y, z): the part the voxels from `from` to `to` (exclusive, box-relative) along each
/// axis. As a card holding the part sums them: each row of the part split by `segments` from
/// the part's own first voxel of the grid, each segment's terms left to right from `-0.0`. The
/// sums by the box's row (`y + size[1] z`), each with the grid's x of its segment's first voxel.
fn part_segment_sums(
    terms: &[f64],
    origin: [usize; 3],
    size: [usize; 3],
    (from, to): ([usize; 3], [usize; 3]),
) -> Vec<(usize, Vec<(usize, f64)>)> {
    let mut rows = Vec::new();
    for z in from[2]..to[2] {
        for y in from[1]..to[1] {
            let row = y + size[1] * z;
            let first = origin[0] + from[0];
            let sums = segments(first, to[0] - from[0])
                .map(|range| {
                    let sum = (range.clone())
                        .map(|x| terms[from[0] + x + size[0] * row])
                        .fold(-0.0, |sum, t| sum + t);
                    (first + range.start, sum)
                })
                .collect();
            rows.push((row, sums));
        }
    }
    rows
}

#[test]
fn a_ball_sum_does_not_depend_on_where_its_box_is_cut() {
    // A box of 40 x 7 x 5 voxels at x 13 of the grid (its rows split at x 16, 32 and 48) and at
    // y 12 and z 14, so a cut at 16 along y or z falls inside it. Each part of a cut sums the
    // segments of its rows as a card holding it would, and the rows gathered from every part's
    // segment sums (by the grid's x of each segment) are those of the whole, bit for bit, so
    // the ball's sum is too.
    let origin = [13, 12, 14];
    let size = [40, 7, 5];
    let terms = spread_values(size.iter().product(), 7);
    let whole = part_segment_sums(&terms, origin, size, ([0; 3], size));
    let whole_rows: Vec<Vec<f64>> = (whole.iter())
        .map(|(_, sums)| sums.iter().map(|&(_, s)| s).collect())
        .collect();
    assert!(
        whole_rows.iter().all(|row| row.len() == 4),
        "4 segments a row"
    );
    let expected = ball_sum(&whole_rows);
    // The ball's sum is not the serial sum of its terms (the shape matters).
    let serial = terms.iter().fold(-0.0, |sum, t| sum + t);
    assert_ne!(
        expected.to_bits(),
        serial.to_bits(),
        "the terms do not tell the shapes apart"
    );

    // The cuts, as the grid's voxels along an axis where a part starts.
    let cuts: [(usize, &[usize]); 6] = [
        (0, &[16]),
        (0, &[32]),
        (0, &[48]),
        (0, &[16, 32, 48]),
        (1, &[16]),
        (2, &[16]),
    ];
    for (axis, at) in cuts {
        let mut bounds = vec![0];
        bounds.extend(at.iter().map(|&c| c - origin[axis]));
        bounds.push(size[axis]);
        let mut gathered: Vec<Vec<(usize, f64)>> = vec![Vec::new(); size[1] * size[2]];
        for part in bounds.windows(2) {
            let (mut from, mut to) = ([0; 3], size);
            (from[axis], to[axis]) = (part[0], part[1]);
            for (row, sums) in part_segment_sums(&terms, origin, size, (from, to)) {
                gathered[row].extend(sums);
            }
        }
        let rows: Vec<Vec<f64>> = (gathered.iter_mut())
            .map(|sums| {
                sums.sort_by_key(|&(x, _)| x);
                sums.iter().map(|&(_, s)| s).collect()
            })
            .collect();
        let what = format!("cut along axis {axis} at {at:?}");
        let bits = |rows: &[Vec<f64>]| -> Vec<Vec<u64>> {
            (rows.iter())
                .map(|row| row.iter().map(|s| s.to_bits()).collect())
                .collect()
        };
        assert_eq!(bits(&rows), bits(&whole_rows), "{what}: the segments' sums");
        assert_eq!(
            ball_sum(&rows).to_bits(),
            expected.to_bits(),
            "{what}: the ball's sum"
        );
    }
}

#[test]
fn the_wells_sums_are_ball_sums_of_their_segments_sums() {
    // Set 10's balls at 400 um, with values of either sign over 16 decades at the voxels and the
    // nodes: each well's flow in, magnitude and flow out, as the perfusion's solve on the CPU
    // takes them, is the ball sum of its rows' segments' sums, and some rows hold several.
    let (spec, perfusion, _, raw) = set_10("trees", 400.0);
    let problem = on_one_thread(|| PerfusionProblem::assemble(&spec, &perfusion, &raw)).unwrap();
    let x_t = spread_values(problem.grid.len(), 3);
    let x_n = spread_values(problem.graph.nodes.len(), 5);
    for term in [BallTerm::Flow, BallTerm::Magnitude, BallTerm::Terminal] {
        let parts = on_one_thread(|| testing::ball_parts(&problem, (&x_t, &x_n), term, None));
        let parts = parts.unwrap();
        let mut several = 0;
        for (w, rows) in parts.segments.iter().enumerate() {
            let rows: Vec<Vec<f64>> = (rows.iter())
                .map(|row| row.iter().copied().filter(|s| !s.is_nan()).collect())
                .collect();
            several += rows.iter().filter(|row| row.len() > 1).count();
            assert_eq!(
                parts.sums[w].to_bits(),
                ball_sum(&rows).to_bits(),
                "{term:?}: well {w}"
            );
        }
        assert!(several > 0, "{term:?}: no row of several segments");
    }
}
