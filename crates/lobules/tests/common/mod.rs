//! What the test binaries of the lobules share: the spec of 3D lobules and seeded points.

#![allow(dead_code)]

pub use lobules::testing::{dist3, spec3};

/// `n` points of the box `[lo, hi]`, uniform from SplitMix64 of `seed`.
pub fn points_in(box_: [[f64; 3]; 2], n: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut state = seed;
    let mut uniform = move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let [lo, hi] = box_;
    (0..n)
        .map(|_| std::array::from_fn(|i| lo[i] + (hi[i] - lo[i]) * uniform()))
        .collect()
}
