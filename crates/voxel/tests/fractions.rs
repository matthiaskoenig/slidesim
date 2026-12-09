//! The lumen and tissue volume fractions of the voxels: the share of each voxel the vessels'
//! capsules fill, sampled on a stratified grid of points per voxel.

use std::f64::consts::PI;

use rayon::ThreadPoolBuilder;
use vessels::Capsule;
use voxel::fractions::{
    SAMPLES, SAMPLES_PER_AXIS, lumen_of, lumen_samples, lumen_shares, tissue_of,
};
use voxel::{Fractions, Grid, VoxelError};

/// `f` on a rayon pool of `threads` threads, so that a test takes the CPUs it states.
fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(f)
}

/// The lumen fraction of each voxel on one thread.
fn lumen(grid: &Grid, capsules: &[Capsule]) -> Vec<f32> {
    let samples = on_threads(1, || lumen_samples(grid, capsules));
    samples.into_iter().map(lumen_of).collect()
}

/// The lumen volume of the voxels in um^3.
fn lumen_volume_um3(grid: &Grid, lumen: &[f32]) -> f64 {
    lumen.iter().map(|&f| f64::from(f)).sum::<f64>() * grid.voxel_volume_um3()
}

/// The reference: every sample of every voxel tested against every capsule, the voxel's share
/// of samples inside any of them. Sample `(a, b, c)` of voxel `(i, j, k)` is at
/// `min_um + (i + (a + 1/2) / n) voxel_um` along x and alike along y and z.
fn sampled_everywhere(grid: &Grid, capsules: &[Capsule]) -> Vec<f32> {
    let n = SAMPLES_PER_AXIS;
    (0..grid.len())
        .map(|index| {
            let ijk = grid.ijk(index);
            let mut inside = 0;
            for c in 0..n {
                for b in 0..n {
                    for a in 0..n {
                        let x: [f64; 3] = std::array::from_fn(|axis| {
                            let s = [a, b, c][axis];
                            grid.min_um[axis]
                                + (ijk[axis] as f64 + (s as f64 + 0.5) / n as f64) * grid.voxel_um
                        });
                        inside += usize::from(capsules.iter().any(|cap| cap.distance(x) <= 0.0));
                    }
                }
            }
            (inside as f64 / (n * n * n) as f64) as f32
        })
        .collect()
}

/// A mix of capsules over a box of 12 x 10 x 8 voxels of 50 um from `[-100, 0, 50]` um: one
/// along each axis, a slanted one, one crossing a box face, one wholly outside, a ball (both
/// ends at one point) and two crossing each other, of radii from below a voxel to several.
fn mixed() -> (Grid, Vec<Capsule>) {
    let grid = Grid::new([[-100.0, 0.0, 50.0], [500.0, 500.0, 450.0]], 50.0).unwrap();
    let capsule = |a, b, r| Capsule { a, b, r };
    let capsules = vec![
        capsule([-50.0, 250.0, 250.0], [450.0, 250.0, 250.0], 80.0),
        capsule([200.0, 20.0, 300.0], [200.0, 480.0, 300.0], 30.0),
        capsule([300.0, 100.0, 60.0], [300.0, 100.0, 440.0], 12.0),
        capsule([-90.0, 10.0, 70.0], [480.0, 470.0, 420.0], 45.0),
        capsule([400.0, 400.0, 400.0], [700.0, 600.0, 500.0], 70.0),
        capsule([900.0, 900.0, 900.0], [1200.0, 900.0, 900.0], 100.0),
        capsule([0.0, 400.0, 150.0], [0.0, 400.0, 150.0], 90.0),
        capsule([100.0, 300.0, 100.0], [350.0, 450.0, 200.0], 40.0),
        capsule([100.0, 450.0, 200.0], [350.0, 300.0, 100.0], 40.0),
    ];
    (grid, capsules)
}

/// The relative error of the lumen volume against the volume of a capsule along x of radius
/// 300 um and length 2000 um, on 30 x 10 x 10 voxels of 100 um, its axis at y = 500 + `dy` um,
/// z = 500 + `dz` um, all of it inside the box.
fn cylinder_volume_error(dy: f64, dz: f64) -> f64 {
    let grid = Grid::new([[0.0; 3], [3000.0, 1000.0, 1000.0]], 100.0).unwrap();
    let (r, length) = (300.0, 2000.0);
    let capsule = Capsule {
        a: [500.0, 500.0 + dy, 500.0 + dz],
        b: [500.0 + length, 500.0 + dy, 500.0 + dz],
        r,
    };
    let exact = PI * r * r * length + 4.0 / 3.0 * PI * r.powi(3);
    let volume = lumen_volume_um3(&grid, &lumen(&grid, &[capsule]));
    (volume - exact) / exact
}

#[test]
fn a_cylinder_along_x_has_its_volume() {
    // The capsule's axis on voxel faces, y = z = 500 um, where the samples lie symmetric about
    // it: the 1 % holds for this alignment (0.88 % measured), a shifted axis is up to 3 % off
    // (the next test).
    let error = cylinder_volume_error(0.0, 0.0);
    assert!(
        error.abs() < 0.01,
        "the lumen is {error:e} off the capsule's volume"
    );
}

#[test]
fn a_cylinder_has_its_volume_on_average_over_its_offsets_in_a_voxel() {
    // The axis shifted along y and z by steps of 15.625 um, 5/32 of a voxel, over just more than
    // one voxel: eight shifts against the samples, which repeat every 25 um, an eighth of their
    // spacing apart. The samples meet the circle of the cross-section differently at each, each
    // a few percent off at most (2.1 % measured), the mean within 1 % (0.37 %).
    let offsets: Vec<f64> = (0..8).map(|m| m as f64 * 15.625).collect();
    let mut errors = Vec::new();
    for &dy in &offsets {
        for &dz in &offsets {
            let error = cylinder_volume_error(dy, dz);
            assert!(
                error.abs() < 0.03,
                "axis shifted by [{dy}, {dz}] um: {error:e} off"
            );
            errors.push(error.abs());
        }
    }
    let mean = errors.iter().sum::<f64>() / errors.len() as f64;
    assert!(mean < 0.01, "mean error {mean:e}");
}

#[test]
fn overlapping_capsules_are_counted_once() {
    let (grid, capsules) = mixed();
    let one = lumen(&grid, &capsules[..1]);
    let twice = lumen(&grid, &[capsules[0], capsules[0]]);
    assert_eq!(one, twice, "a capsule given twice fills its voxels once");
    assert!(one.iter().any(|&f| f > 0.0));

    // Two capsules crossing each other fill less than their two volumes apart.
    let crossing = &capsules[7..9];
    let apart: f64 = (crossing.iter())
        .map(|c| lumen_volume_um3(&grid, &lumen(&grid, std::slice::from_ref(c))))
        .sum();
    let together = lumen_volume_um3(&grid, &lumen(&grid, crossing));
    assert!(
        together < 0.95 * apart,
        "{together} um^3 together, {apart} um^3 apart"
    );
}

#[test]
fn fractions_are_between_zero_and_one() {
    let (grid, capsules) = mixed();
    let fractions = on_threads(1, || Fractions::new(&grid, &capsules, &[], true));
    assert_eq!(fractions.len(), grid.len());
    let (lumen, tissue) = (fractions.lumen_values(), fractions.tissue_values());
    for (&lumen, &tissue) in lumen.iter().zip(&tissue) {
        assert!((0.0..=1.0).contains(&lumen), "lumen fraction {lumen}");
        assert_eq!(tissue, 1.0 - lumen, "the tissue is the rest of the voxel");
    }
    assert!(
        lumen.contains(&1.0),
        "a voxel deep in a capsule is all lumen"
    );
    assert!(
        lumen.contains(&0.0),
        "a voxel far from every capsule has none"
    );
    assert!(lumen.iter().any(|&f| 0.0 < f && f < 1.0));
}

#[test]
fn uncarved_lumen_leaves_every_voxel_tissue() {
    let (grid, capsules) = mixed();
    let fractions = on_threads(1, || Fractions::new(&grid, &capsules, &[], false));
    assert_eq!(fractions.lumen_samples(), vec![0; grid.len()]);
    assert_eq!(fractions.tissue_values(), vec![1.0; grid.len()]);
}

#[test]
fn lumen_fraction_equals_sampling_every_voxel_against_every_capsule() {
    // Only the voxels in a capsule's box are sampled, and those far inside or outside it are
    // decided from their centre: neither changes a single fraction against testing every sample
    // of the box against every capsule, the capsules crossing a box face and outside it too.
    let (grid, capsules) = mixed();
    assert_eq!(
        lumen(&grid, &capsules),
        sampled_everywhere(&grid, &capsules)
    );
}

#[test]
fn capsules_outside_the_box_fill_nothing() {
    let (grid, capsules) = mixed();
    assert_eq!(lumen(&grid, &capsules[5..6]), vec![0.0; grid.len()]);
    assert_eq!(lumen(&grid, &[]), vec![0.0; grid.len()]);
}

#[test]
fn lumen_fraction_is_bitwise_alike_on_two_and_seven_threads() {
    // The capsules of `mixed` on 30 layers of voxels of 20 um, more layers than either pool has
    // threads, so that the layers are split differently on the two.
    let (_, capsules) = mixed();
    let grid = Grid::new([[-100.0, 0.0, 0.0], [500.0, 500.0, 600.0]], 20.0).unwrap();
    assert_eq!(grid.dims[2], 30);
    let two = on_threads(2, || lumen_samples(&grid, &capsules));
    let seven = on_threads(7, || lumen_samples(&grid, &capsules));
    assert!(two.iter().any(|&m| m > 0));
    assert_eq!(two, seven);
}

#[test]
fn lumen_shares_are_the_fractions_above_0_on_any_number_of_threads() {
    // The capsules of `mixed` on the layers of 20 um: the shares are the voxels with samples in
    // the lumen, ascending, with their samples, on two and on seven threads.
    let (_, capsules) = mixed();
    let grid = Grid::new([[-100.0, 0.0, 0.0], [500.0, 500.0, 600.0]], 20.0).unwrap();
    let dense = lumen_samples(&grid, &capsules);
    let expected: Vec<(u64, u8)> = (dense.iter().enumerate())
        .filter(|&(_, &m)| m > 0)
        .map(|(v, &m)| (v as u64, m))
        .collect();
    assert!(expected.len() > 100, "{}", expected.len());
    for threads in [2, 7] {
        let shares = on_threads(threads, || lumen_shares(&grid, &capsules));
        assert_eq!(shares, expected, "{threads} threads");
    }
    // B's share of each voxel of the fractions with those capsules as B's, none uncarved.
    let carved = on_threads(1, || Fractions::new(&grid, &capsules, &capsules, true));
    assert_eq!(carved.bile_lumen_samples(), expected);
    let (v, samples) = expected[expected.len() / 2];
    assert_eq!(carved.bile_lumen_of(v), lumen_of(samples));
    assert_eq!(carved.bile_lumen_of(grid.len() as u64), 0.0);
    let uncarved = on_threads(1, || Fractions::new(&grid, &capsules, &capsules, false));
    assert!(uncarved.bile_lumen_samples().is_empty());
}

#[test]
fn a_clone_of_the_fractions_shares_their_samples() {
    // The fractions of `mixed` with B's lumen: a clone shares the samples of the lumen and of B's
    // lumen (the run's problem, observation and plans hold clones), copying neither.
    let (grid, capsules) = mixed();
    let fractions = on_threads(1, || Fractions::new(&grid, &capsules, &capsules, true));
    assert!(!fractions.bile_lumen_samples().is_empty());
    let clone = fractions.clone();
    assert!(clone.shares_samples_with(&fractions));
    assert!(std::ptr::eq(
        clone.lumen_samples().as_ptr(),
        fractions.lumen_samples().as_ptr()
    ));
    assert!(std::ptr::eq(
        clone.bile_lumen_samples().as_ptr(),
        fractions.bile_lumen_samples().as_ptr()
    ));
}

#[test]
fn a_voxels_fractions_are_its_samples_in_the_lumen() {
    // Each of the 65 counts of a voxel's 64 samples in the lumen: the lumen fraction `m / 64` and
    // the tissue `1 - m / 64`, the rest of the voxel, exact multiples of 1/64.
    assert_eq!(SAMPLES, 64);
    for m in 0..=64u8 {
        assert_eq!(lumen_of(m), f32::from(m) / 64.0);
        assert_eq!(tissue_of(m), 1.0 - lumen_of(m));
        assert_eq!(f64::from(tissue_of(m)), f64::from(64 - m) / 64.0, "{m}");
    }
    let mut fractions = Fractions::from_lumen_samples(vec![0, 16, 64]).unwrap();
    assert_eq!(fractions.tissue_values(), [1.0, 0.75, 0.0]);
    voxel::testing::set_lumen_samples(&mut fractions, 0, 63);
    assert_eq!(fractions.tissue(0), 1.0 / 64.0);
    // More samples than a voxel has are refused, naming the voxel.
    let error = Fractions::from_lumen_samples(vec![0, 0, 65]).unwrap_err();
    assert!(
        matches!(&error, VoxelError::Contract(_)) && error.to_string().contains("voxel 2"),
        "{error}"
    );
}

#[test]
#[should_panic(expected = "65 of 64 samples")]
fn a_voxel_of_more_samples_than_it_has_is_refused() {
    let mut fractions = Fractions::from_lumen_samples(vec![0]).unwrap();
    voxel::testing::set_lumen_samples(&mut fractions, 0, 65);
}
