//! Prints what the reader makes of a vessel set, to check it against the real files.
//!
//! Run as `cargo run -p vessels --example dump -- <vessel set directory>`.

use std::path::PathBuf;

use vessels::{VOLUME_UNIT_MM3, VesselTrees};

fn main() {
    let Some(dir) = std::env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: dump <vessel set directory>");
        std::process::exit(2);
    };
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

    for (id, is_inflow, segments) in &set.trees {
        let volume_mm3: f64 = segments.iter().map(|s| s.volume_l).sum::<f64>() * VOLUME_UNIT_MM3;
        let radii = segments.iter().filter(|s| s.radius_mm.is_some()).count();
        println!(
            "{} inflow={is_inflow} segments={} with radius_mm={radii} volume={volume_mm3:.1} mm^3",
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
    println!("terminals={}", set.terminals.len());
    println!(
        "box x[{:.3},{:.3}] y[{:.3},{:.3}] z[{:.3},{:.3}]",
        low[0], high[0], low[1], high[1], low[2], high[2]
    );
}
