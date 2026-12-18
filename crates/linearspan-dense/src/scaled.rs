//! Shared exponent arithmetic for extreme-range projections and linear solves.
use std::sync::Mutex;

use crate::{ilog2_floor_pos, reuse::resize, scale_by_pow2_exp};
use linearspan_core::{Error, ExactAccumulator, Result, two_prod};

// In the exceptional path a nonzero value is mantissa * 2^exp, 1 <= |mantissa| < 2.
// In particular neither weighted norms nor projection coefficients have to fit in f64.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Scaled {
    pub(crate) mant: f64,
    pub(crate) exp: i64,
}

impl Scaled {
    pub(crate) const ZERO: Self = Self { mant: 0.0, exp: 0 };

    pub(crate) fn new(value: f64, exp: i64) -> Self {
        if value == 0.0 {
            return Self::ZERO;
        }
        let shift = ilog2_floor_pos(value);
        Self {
            mant: scale_by_pow2_exp(value, -shift),
            exp: exp + i64::from(shift),
        }
    }

    // The i64 exponent can span an entire substitution chain. A finite
    // matrix with n rows needs n² * 8 bytes, so even 2n products and
    // divisions per chain cannot exhaust the exponent.
    pub(crate) fn restore(self, shift: i32) -> f64 {
        let e = self.exp + i64::from(shift);
        scale_by_pow2_exp(self.mant, e.clamp(-1076, 1024) as i32)
    }

    pub(crate) fn sqrt(self) -> Self {
        let odd = self.exp.rem_euclid(2);
        Self::new(
            scale_by_pow2_exp(self.mant, odd as i32).sqrt(),
            self.exp.div_euclid(2),
        )
    }

    pub(crate) fn div(self, b: Self) -> Self {
        Self::new(self.mant / b.mant, self.exp - b.exp)
    }
}

impl From<f64> for Scaled {
    fn from(x: f64) -> Self {
        Self::new(x, 0)
    }
}

// Each exact three-factor term has at most 159 significant bits. A window
// with top exponent 832 and width 1408 leaves the least bit at -732 or above,
// and even a 64-bit slice sum below 2^900. After cancellation an omitted
// tail can matter only if |sum| < 2^-448 (all omitted terms sum to < 2^-509).
// In that case move the exact remainder into the next window, including
// every bit lost by rounding the partial sum.
pub(crate) fn sum_products(
    terms: impl Iterator<Item = [Scaled; 3]> + Clone,
    mut expansion: Option<&mut Expansion>,
) -> Scaled {
    let terms = terms.filter_map(|[w, x, y]| {
        if w.mant == 0.0 || x.mant == 0.0 || y.mant == 0.0 {
            None
        } else {
            Some((w.exp + x.exp + y.exp, w.mant, x.mant, y.mant))
        }
    });
    let Some(mut top) = terms.clone().map(|p| p.0).max() else {
        return Scaled::ZERO;
    };
    let mut sum = ExactAccumulator::new();
    let mut estimate = None;
    loop {
        let mut omitted = None;
        for (e, w, x, y) in terms.clone() {
            if e > top {
                continue;
            }
            if e <= top - 1408 {
                omitted = Some(omitted.map_or(e, |prev: i64| prev.max(e)));
                continue;
            }
            let (xy, xy_err) = two_prod(x, y);
            let w_scaled = scale_by_pow2_exp(w, (e - top + 832) as i32);
            for part in [xy, xy_err] {
                let (hi, lo) = two_prod(part, w_scaled);
                sum.add(hi);
                sum.add(lo);
            }
        }
        let mut total = sum.finalize();
        if omitted.is_none() || total.abs() >= crate::pow2_f64(-448) {
            let answer = *estimate.get_or_insert_with(|| Scaled::new(total, top - 832));
            let Some(out) = expansion.as_deref_mut() else {
                return answer;
            };
            while total != 0.0 {
                if let Some(next) = out.parts.get_mut(out.len) {
                    *next = Scaled::new(total, top - 832);
                }
                out.len += 1;
                sum.add(-total);
                total = sum.finalize();
            }
            if omitted.is_none() {
                return answer;
            }
            top -= 1408;
            continue;
        }
        if total == 0.0
            && let Some(next) = omitted
        {
            top = next;
            continue;
        }
        let mut carry = ExactAccumulator::new();
        while total != 0.0 {
            carry.add(scale_by_pow2_exp(total, 1408));
            sum.add(-total);
            total = sum.finalize();
        }
        sum = carry;
        top -= 1408;
    }
}

// Retain the exact dot products as sums of binary64 terms. Four rounded
// operands can cancel by thousands of bits even with an exactly rounded
// coefficient. Each 1408-bit window yields at most 32 nonoverlapping terms,
// so 160 terms cover the entire 6292-bit span of three binary64 operands.
pub(crate) struct Expansion {
    parts: [Scaled; 160],
    len: usize,
}

impl Expansion {
    pub(crate) fn sum(terms: impl Iterator<Item = [Scaled; 3]> + Clone) -> Result<(Self, Scaled)> {
        let mut exact = Self {
            parts: [Scaled::ZERO; 160],
            len: 0,
        };
        let result = sum_products(terms, Some(&mut exact));
        if exact.len > exact.parts.len() {
            return Err(Error::NumericalInstability {
                detail: "exact projection exhausted its expansion storage".to_owned(),
            });
        }
        Ok((exact, result))
    }

    pub(crate) fn parts(&self) -> &[Scaled] {
        &self.parts[..self.len]
    }
}

const LOCAL: usize = 128;

// Scratch contents belong to the previous caller. Never print or clone them.
pub(crate) struct ScaledScratch {
    rows: usize,
    values: Mutex<Vec<Scaled>>,
}

impl ScaledScratch {
    pub(crate) fn for_rows(rows: usize) -> Result<Option<Self>> {
        if rows <= LOCAL {
            return Ok(None);
        }
        let mut values = Vec::new();
        resize(&mut values, rows, Scaled::ZERO)?;
        Ok(Some(Self {
            rows,
            values: Mutex::new(values),
        }))
    }
}

impl Clone for ScaledScratch {
    fn clone(&self) -> Self {
        Self {
            rows: self.rows,
            values: Mutex::new(vec![Scaled::ZERO; self.rows]),
        }
    }
}

impl std::fmt::Debug for ScaledScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScaledScratch")
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

pub(crate) fn with_scaled<T>(
    n: usize,
    scratch: Option<&ScaledScratch>,
    run: impl FnOnce(&mut [Scaled]) -> Result<T>,
) -> Result<T> {
    if let Some(buf) = scratch {
        let mut guard = buf.values.lock().map_err(|_| Error::NumericalInstability {
            detail: "scaled vector scratch lock poisoned".to_owned(),
        })?;
        run(guard.as_mut_slice())
    } else {
        let mut local = [Scaled::ZERO; LOCAL];
        run(&mut local[..n])
    }
}
