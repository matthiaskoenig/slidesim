//! SplitMix64, the generator of the jitter of the volume sampler.
//!
//! The same generator as `mesher`'s, kept separate so the two draw unrelated streams: the
//! mesher's jitter and this crate's volume samples are independent, and neither moves when the
//! other's seed changes.

/// SplitMix64 from the state it holds.
pub(crate) struct Random(pub(crate) u64);

impl Random {
    /// The next 64 bits.
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// The next uniform number of `[0, 1)`: the upper 53 bits of the next 64.
    pub(crate) fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}
