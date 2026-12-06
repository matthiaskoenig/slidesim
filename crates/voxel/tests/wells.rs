//! The implicit wells of the trees mode ([`voxel::Wells`]): a voxel finds the links of the balls
//! that cover it with the bits of the conductances its balls give their links, the balls of the
//! test overlap and are cut by the box and by the lumen, and each ball's conductances sum to its
//! conductance however it is cut.

use std::collections::HashMap;

use voxel::PerfusionProblem;

mod common;

use common::balls::overlapping_wells;
use common::transport::{on_one_thread, set_10};

/// Asserts that every voxel of `problem` finds through the balls that cover it exactly the links
/// of the wells' balls, with their bits and in the order of the wells, and that each well's
/// conductances sum to its conductance. Returns the voxels with links of several wells.
fn assert_voxels_find_the_links(problem: &PerfusionProblem, what: &str) -> usize {
    let wells = &problem.wells;
    let tissue = &problem.fractions.tissue;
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
    for (v, &t) in tissue.iter().enumerate() {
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
    let tissue = &problem.fractions.tissue;
    let (voxels, _) = problem.wells.links(0, tissue);
    assert!(voxels.iter().any(|&v| tissue[v as usize] < 1.0));
    let ball = &problem.wells.wells()[0];
    let in_box = |v: usize| {
        let ijk = grid.ijk(v);
        (0..3).all(|a| {
            (ball.origin[a] as usize..(ball.origin[a] + ball.size[a]) as usize).contains(&ijk[a])
        })
    };
    let lumen: Vec<u32> = (0..grid.len())
        .filter(|&v| tissue[v] == 0.0 && in_box(v))
        .map(|v| v as u32)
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
    let links = on_one_thread(|| problem.wells.links_total(&problem.fractions.tissue));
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
