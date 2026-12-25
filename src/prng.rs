//! Deterministic, cross-platform pseudo-random number generators.
//!
//! Implements `SplitMix64` (Steele, Lea & Flood 2014) for seed expansion and
//! `Xoshiro256StarStar` (Blackman & Vigna 2018) for high-quality, reproducible
//! bootstrap resampling across platforms and languages.

/// 64-bit SplitMix64 generator used to expand a single 64-bit seed into the
/// 256-bit state of [`Xoshiro256StarStar`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new `SplitMix64` generator initialized with `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next pseudo-random `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Deterministic `xoshiro256**` PRNG (256-bit state, period $2^{256} - 1$).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    /// Seeds a new `Xoshiro256StarStar` from a single `u64` via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        Self { s }
    }

    /// Constructs directly from an explicit 256-bit state.
    /// Panics if all four state words are zero.
    pub fn from_state(s: [u64; 4]) -> Self {
        assert!(
            s != [0, 0, 0, 0],
            "Xoshiro256StarStar state must not be all zeros"
        );
        Self { s }
    }

    /// Returns the internal 256-bit state words.
    #[inline]
    pub const fn state(&self) -> [u64; 4] {
        self.s
    }

    /// Generates the next uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform IEEE-754 double in `[0.0, 1.0)` using the top 53 bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates an unbiased uniform integer in `0..bound` via exact rejection sampling.
    ///
    /// Panics if `bound == 0`.
    #[inline]
    pub fn gen_index(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "gen_index bound must be positive");
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % b) as usize;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_known_vector() {
        let mut sm = SplitMix64::new(0);
        assert_eq!(sm.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(sm.next_u64(), 0x6e78_9e6a_a1b9_65f4);
    }

    #[test]
    fn xoshiro_determinism_and_range() {
        let mut a = Xoshiro256StarStar::from_seed(42);
        let mut b = Xoshiro256StarStar::from_seed(42);
        for _ in 0..10_000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }

        let mut c = Xoshiro256StarStar::from_seed(12345);
        for _ in 0..10_000 {
            let u = c.next_f64();
            assert!((0.0..1.0).contains(&u));
            let idx = c.gen_index(17);
            assert!(idx < 17);
        }
    }
}
