//! Prints what the reader makes of a vessel set, to check it against the real files.
//!
//! Run as `cargo run -p vessels --example dump -- <vessel set directory> [radius cutoff in um]`.

use std::path::PathBuf;

use vessels::{RawTree, TreeId, VOLUME_UNIT_MM3, VesselTrees, Vessels, radius_um};

fn main() {
    let Some(dir) = std::env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: dump <vessel set directory> [radius cutoff in um] [bead radius in um]");
        std::process::exit(2);
    };
    let cutoff_um: f64 = std::env::args()
        .nth(2)
        .map_or(0.0, |text| text.parse().expect("a radius cutoff in um"));
    let bead_um: f64 = std::env::args()
        .nth(3)
        .map_or(0.0, |text| text.parse().expect("a bead radius in um"));
    let set = match VesselTrees::load(&dir) {
        Ok(set) => set,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };

    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    let mut note = |point: [f64; 3]| {
        for k in 0..3 {
            low[k] = low[k].min(point[k]);
            high[k] = high[k].max(point[k]);
        }
    };

    for RawTree {
        id,
        is_inflow,
        root,
        segments,
    } in &set.trees
    {
        let volume_mm3: f64 = segments.iter().map(|s| s.volume_l).sum::<f64>() * VOLUME_UNIT_MM3;
        let radii = segments.iter().filter(|s| s.radius_mm.is_some()).count();
        println!(
            "{} inflow={is_inflow} root={root:?} segments={} with radius_mm={radii} \
             volume={volume_mm3:.1} mm^3",
            id.letter(),
            segments.len(),
        );
        for segment in segments {
            note(segment.a);
            note(segment.b);
        }
    }
    for terminal in &set.terminals {
        note(terminal.at);
    }
    // The sets that state a radius let the derivation be checked against the generator's own.
    let mut worst: f64 = 0.0;
    let mut stated_radii = 0usize;
    for RawTree { segments, .. } in &set.trees {
        for segment in segments {
            let Some(stated) = segment.radius_mm else {
                continue;
            };
            let length_mm = {
                let d = [
                    segment.b[0] - segment.a[0],
                    segment.b[1] - segment.a[1],
                    segment.b[2] - segment.a[2],
                ];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            };
            let derived = radius_um(segment.volume_l, length_mm) / 1000.0;
            worst = worst.max((derived - stated).abs() / stated);
            stated_radii += 1;
        }
    }
    println!("terminals={}", set.terminals.len());
    if stated_radii > 0 {
        println!(
            "radius_mm against the volume, over {stated_radii} segments: \
             worst relative difference {worst:.3e}"
        );
    } else {
        println!("no radius_mm column: every radius comes from the volume and the length");
    }

    let vessels = Vessels::new(&set, cutoff_um, Some(bead_um)).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(1);
    });
    for tree in TreeId::ALL {
        let mine: Vec<usize> = (0..vessels.terminals().len())
            .filter(|&i| vessels.terminals()[i].tree == tree)
            .collect();
        if mine.is_empty() {
            continue;
        }
        let swallowed = mine.iter().filter(|&&i| vessels.is_swallowed(i)).count();
        let coincident = mine.iter().filter(|&&i| vessels.is_coincident(i)).count();
        let unmeshed = (mine.iter())
            .filter(|&&i| vessels.terminals()[i].unmeshed_branch)
            .count();
        println!(
            "{} terminals={} swallowed={swallowed} coincident={coincident} \
             on an unmeshed branch={unmeshed}",
            tree.letter(),
            mine.len()
        );
    }

    // The pressures and the flows the graphs state: what a study imposes at the terminals, and
    // the only place to see whether a regenerated set still states them.
    for tree in TreeId::ALL {
        let mine: Vec<&vessels::Terminal> = (vessels.terminals().iter())
            .filter(|terminal| terminal.tree == tree)
            .collect();
        if mine.is_empty() {
            continue;
        }
        let range = |values: Vec<f64>| match values.is_empty() {
            true => "none".to_string(),
            false => {
                let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                format!(
                    "{} of {}, {lo:.4} to {hi:.4}, mean {mean:.4}",
                    values.len(),
                    mine.len()
                )
            }
        };
        println!(
            "{} terminal pressure in mmHg: {}; flow in L/min: {}",
            tree.letter(),
            range(
                (mine.iter())
                    .filter_map(|terminal| terminal.pressure_pa)
                    .map(|pa| pa / vessels::PA_PER_MMHG)
                    .collect()
            ),
            range(
                (mine.iter())
                    .filter_map(|terminal| terminal.flow_um3_per_s)
                    .map(|q| q / vessels::UM3_PER_S_PER_L_PER_MIN)
                    .collect()
            ),
        );
    }

    let (thinnest, thickest) = vessels
        .walls()
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), c| {
            (lo.min(c.r), hi.max(c.r))
        });
    println!("kept radii: thinnest {thinnest:.1} um, thickest {thickest:.1} um");

    let naive: f64 = vessels.walls().iter().map(|c| c.volume_um3()).sum();
    let union = vessels.union_volume_um3();
    println!(
        "cutoff={cutoff_um} um bead={bead_um} um: walls={} dropped={} union={:.0} mm^3 \
         (naive sum {:.0} mm^3, \
         {:.1} % above)",
        vessels.walls().len(),
        vessels.dropped_below_cutoff(),
        union / 1e9,
        naive / 1e9,
        100.0 * (naive / union - 1.0),
    );
    println!(
        "box x[{:.3},{:.3}] y[{:.3},{:.3}] z[{:.3},{:.3}]",
        low[0], high[0], low[1], high[1], low[2], high[2]
    );

    // With a point in um, the capsules whose surfaces are nearest to it: what a mesher error
    // naming a place is actually standing on.
    let probe: Vec<f64> = std::env::args()
        .skip(3)
        .take(3)
        .filter_map(|a| a.parse().ok())
        .collect();
    if let [x, y, z] = probe[..] {
        let point = [x, y, z];
        let mut near: Vec<(f64, usize)> = (vessels.walls().iter().enumerate())
            .map(|(i, c)| (c.distance(point), i))
            .collect();
        near.sort_by(|a, b| a.0.abs().total_cmp(&b.0.abs()));
        println!(
            "at {point:?} um, the signed distance is {:.3}",
            vessels.distance(point)
        );
        for &(d, i) in near.iter().take(6) {
            let c = vessels.walls()[i];
            println!(
                "  capsule {i} of tree {}: r={:.1} um, surface {:.3} um away",
                vessels.tree_of(i).letter(),
                c.r,
                d
            );
        }
    }
}
