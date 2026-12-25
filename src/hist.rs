//! A latency histogram that merges exactly: repetitions of a level are added
//! up, never averaged. Buckets grow by 1%, so a percentile read back is within
//! 0.5% of the sample it stands for.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const GROWTH: f64 = 1.01;
/// Everything at or below this (ms) shares bucket 0.
const FLOOR_MS: f64 = 0.01;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Hist {
    /// Bucket to count; bucket `i > 0` covers `FLOOR × GROWTH^(i-1)` to `FLOOR × GROWTH^i`.
    buckets: BTreeMap<u32, u64>,
    count: u64,
    sum: f64,
    min: f64,
    max: f64,
}

impl Hist {
    /// Add one sample, in milliseconds. Not a number or negative is ignored.
    pub fn record(&mut self, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let bucket = if ms <= FLOOR_MS {
            0
        } else {
            ((ms / FLOOR_MS).ln() / GROWTH.ln()).ceil() as u32
        };
        *self.buckets.entry(bucket).or_default() += 1;
        self.min = if self.count == 0 {
            ms
        } else {
            self.min.min(ms)
        };
        self.max = self.max.max(ms);
        self.count += 1;
        self.sum += ms;
    }

    pub fn merge(&mut self, other: &Hist) {
        if other.count == 0 {
            return;
        }
        for (b, n) in &other.buckets {
            *self.buckets.entry(*b).or_default() += n;
        }
        self.min = if self.count == 0 {
            other.min
        } else {
            self.min.min(other.min)
        };
        self.max = self.max.max(other.max);
        self.count += other.count;
        self.sum += other.sum;
    }

    pub fn count(&self) -> u64 {
        self.count
    }
    pub fn min(&self) -> f64 {
        self.min
    }
    pub fn max(&self) -> f64 {
        self.max
    }
    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / self.count as f64)
    }

    /// The value `q` (0 to 1) of the samples are at or under; `None` without samples.
    pub fn percentile(&self, q: f64) -> Option<f64> {
        if self.count == 0 {
            return None;
        }
        let rank = ((q.clamp(0.0, 1.0) * self.count as f64).ceil() as u64).max(1);
        let mut seen = 0;
        for (b, n) in &self.buckets {
            seen += n;
            if seen >= rank {
                let middle = if *b == 0 {
                    FLOOR_MS
                } else {
                    FLOOR_MS * GROWTH.powf(*b as f64 - 0.5)
                };
                return Some(middle.clamp(self.min, self.max));
            }
        }
        Some(self.max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_are_within_half_a_percent_and_merge_exactly() {
        let samples: Vec<f64> = (1..=5000).map(|i| i as f64 * 0.7).collect();
        let (mut all, mut a, mut b) = (Hist::default(), Hist::default(), Hist::default());
        for (i, s) in samples.iter().enumerate() {
            all.record(*s);
            if i % 3 == 0 {
                a.record(*s)
            } else {
                b.record(*s)
            }
        }
        for q in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0] {
            let exact = samples[((q * 5000.0f64).ceil() as usize).max(1) - 1];
            let got = all.percentile(q).unwrap();
            assert!(
                (got - exact).abs() / exact < 0.0051,
                "p{q}: {got} for {exact}"
            );
        }
        a.merge(&b);
        assert_eq!(
            (a.count(), a.percentile(0.99)),
            (all.count(), all.percentile(0.99))
        );
        assert_eq!((a.min(), a.max()), (all.min(), all.max()));
    }

    #[test]
    fn no_samples_is_no_number() {
        let mut h = Hist::default();
        assert_eq!((h.percentile(0.5), h.mean()), (None, None));
        h.record(f64::NAN);
        h.record(-1.0);
        assert_eq!(h.count(), 0);
        h.record(0.0);
        assert_eq!(h.percentile(0.99), Some(0.0));
        let mut empty = Hist::default();
        empty.merge(&h);
        assert_eq!(empty, h);
    }
}
