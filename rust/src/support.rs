//! The values a series can take (see `synforecast.Support`).

use crate::rng::SfRng;

/// Relative distance from a grid value that counts as rounding error.
const TOLERANCE: f64 = 16.0 * f64::EPSILON;

/// Bounds, infinite where there is none, and the grid step, if any.
#[derive(Clone, Copy, Debug)]
pub struct Support {
    pub low: f64,
    pub high: f64,
    pub step: Option<f64>,
}

/// Every value.
pub const REAL: Support = Support {
    low: f64::NEG_INFINITY,
    high: f64::INFINITY,
    step: None,
};

/// A grid: decimal ones have a whole number of values per unit, which is exact
/// to divide by.
#[derive(Clone, Copy)]
struct Grid {
    step: f64,
    per_unit: Option<f64>,
}

impl Grid {
    fn new(step: f64) -> Self {
        let inverse = 1.0 / step;
        let whole = inverse.round_ties_even();
        let per_unit =
            (whole != 0.0 && (inverse - whole).abs() < TOLERANCE * whole).then_some(whole);
        Self { step, per_unit }
    }

    fn cells(&self, x: f64) -> f64 {
        self.per_unit.map_or(x / self.step, |n| x * n)
    }

    fn value(&self, cells: f64) -> f64 {
        self.per_unit.map_or(cells * self.step, |n| cells / n)
    }
}

impl Support {
    /// Whether series with this support are linked and coupled in logs.
    pub fn in_logs(&self) -> bool {
        self.low >= 0.0 && self.high == f64::INFINITY
    }

    /// Move every value to the nearest one of the support; NaN stays.
    pub fn project(&self, x: &mut [f64]) {
        if self.low > f64::NEG_INFINITY {
            x.iter_mut()
                .filter(|v| **v < self.low)
                .for_each(|v| *v = self.low);
        }
        if self.high < f64::INFINITY {
            x.iter_mut()
                .filter(|v| **v > self.high)
                .for_each(|v| *v = self.high);
        }
        if let Some(step) = self.step {
            let grid = Grid::new(step);
            for v in x.iter_mut() {
                *v = grid.value(grid.cells(*v).round_ties_even());
            }
        }
    }

    /// Move every value to one of the two grid values around it, at random and
    /// so that its expectation stays. Values on the grid do not move.
    pub fn round_randomly(&self, x: &mut [f64], rng: &mut SfRng) {
        let Some(step) = self.step else {
            return self.project(x);
        };
        let grid = Grid::new(step);
        for v in x.iter_mut() {
            let cells = grid.cells(v.max(self.low).min(self.high));
            let (below, nearest) = (cells.floor(), cells.round_ties_even());
            let up = rng.uniform01() < cells - below;
            let near = (cells - nearest).abs() <= TOLERANCE * cells.abs().max(1.0);
            *v = grid.value(if near {
                nearest
            } else {
                below + f64::from(u8::from(up))
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_reaches_the_nearest_value() {
        let cents = Support {
            low: 0.0,
            high: 1.0,
            step: Some(0.01),
        };
        let mut x = [-0.3, 0.123, 0.29, 7.0, f64::NAN];
        cents.project(&mut x);
        assert_eq!(x[..4], [0.0, 0.12, 0.29, 1.0]);
        assert!(x[4].is_nan());
        let mut free = [-1e7, 0.3];
        REAL.project(&mut free);
        assert_eq!(free, [-1e7, 0.3]);
    }

    #[test]
    fn random_rounding_keeps_the_expectation() {
        let whole = Support {
            low: 0.0,
            high: f64::INFINITY,
            step: Some(1.0),
        };
        let mut x = vec![2.3; 20_000];
        whole.round_randomly(&mut x, &mut SfRng::new(1));
        assert!(x.iter().all(|v| *v == 2.0 || *v == 3.0));
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        assert!((mean - 2.3).abs() < 0.02);
        let mut on_grid = [0.0, 4.0, -2.0];
        whole.round_randomly(&mut on_grid, &mut SfRng::new(1));
        assert_eq!(on_grid, [0.0, 4.0, 0.0]);
    }
}
